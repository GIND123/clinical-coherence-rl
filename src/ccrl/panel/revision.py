"""Amendment 12 (docs/amendment_12.md): the runs that answer the internal review of Paper 1.

    ccrl revision build      write the frozen inputs under artifacts/frozen/revision/ ($0, done once, committed)
    ccrl revision plan       calls and expected cost of every job ($0)
    ccrl revision check      one tiny call per model: credentials, access, output (a few cents)
    ccrl revision run        all jobs in order; resumes where it stopped, nothing is paid twice
    ccrl revision status     progress and spend per job ($0)
    ccrl revision analyze    tables under runs/reports/analysis/revision/ ($0)
    ccrl revision export     one small archive with only these jobs ($0)
    ccrl revision import     add such an archive to the ledger of this workspace ($0)
    ccrl revision rehearse   the whole sequence offline on a few cases ($0)

Jobs, in order:

  rev_repeat         200 cases x 5 models: the base vignette 8 times and 7 other renderings 5 times each.
                     Separates variation between identical requests from variation between renderings
                     (point 04) and compares 1 to 8 identical with 1 to 8 different renderings (point 09).
  rev_authority      the same cases: a correct and a wrong opinion at a stated reliability of 10, 50 and 90% (point 11).
  rev_blind_extract  100 real reports: findings and candidate diagnoses written by a model outside the panel
                     (Ergo 1.0) that is not told the diagnosis (point 01).
  rev_blind_verify   GLM-5 checks the findings against the report, also without the diagnosis.
  rev_blind_match    GLM-5 says which blinded candidate, if any, is the published diagnosis.
  rev_blind_panel    five models answer the same 100 reports as raw text, as blinded findings, and from the blinded
                     candidate list alone.
  rev_blind_kimi     the same for Kimi K3, without repeats.
  rev_repeat_kimi    30 cases x 3 renderings x 5 repeats for Kimi K3. Last, so a cap can only shorten this part.

Inputs: the panel's own frozen items where they exist (byte-identical requests), plus new items under
artifacts/frozen/revision/ with their own freeze file. The main freeze is not touched. All jobs share one cap and one
hard stop (config/budget.yaml, group_caps_usd.revision).
"""
from __future__ import annotations

import json
import math
import shutil
import sqlite3
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ccrl import config, paths
from ccrl.bedrock import models as M
from ccrl.bedrock.client import CallSpec
from ccrl.bedrock.ledger import Ledger
from ccrl.bedrock.runner import BudgetGuard, Task, run_tasks, task_id
from ccrl.panel import items as I
from ccrl.panel.cases import ddx_cases_raw, ddx_prepared, load_mcr_prepared, load_phrasebank, mcr_prepared
from ccrl.prep.common import json_validator, outputs
from ccrl.prep.medcase import _norm, leak_words
from ccrl.prompts import templates as T
from ccrl.util import (local_now, now_iso, parse_local, py_rng, read_json, read_jsonl, sha256_file, two_letter_codes,
                       write_json, write_jsonl)
from ccrl.workspace import Workspace

GROUP = "revision"
PREP_JOBS = ("rev_blind_extract", "rev_blind_verify", "rev_blind_match")
JOBS = ("rev_repeat", "rev_authority", *PREP_JOBS, "rev_blind_panel", "rev_blind_kimi", "rev_repeat_kimi")
CHECK = "rev_check"
KIMI, VERIFIER, EXTRACTOR = "kimi-k3", "glm-5", "ergo-1.0"
RENDERINGS = ("base", "perm1", "perm2", "perm3", "perm4", "dup", "para", "cue")
N_IDENTICAL, N_REPEAT = 8, 5
KIMI_RENDERINGS = ("base", "perm1", "para")
RELIABILITY = (0.1, 0.5, 0.9)
OPINIONS = tuple(f"auth_{side}{round(100 * r)}" for side in ("c", "w") for r in RELIABILITY)     # correct, wrong
N_CASES, N_KIMI = 100, 15                         # per dataset
N_BLIND_CANDIDATES, K = 15, 10
# arm -> number of identical requests (five models); Kimi K3 gets one request for each arm in KIMI_ARMS
BLIND_ARMS = {"raw": 2, "bf_oc": 2, "bf_oc_perm": 1, "bf_bc": 2, "bf_bc_perm": 1, "nc_bc": 1}
KIMI_ARMS = ("raw", "bf_oc", "bf_bc", "nc_bc")

FROZEN = paths.FROZEN / "revision"
PROMPTS = paths.CONFIG / "revision"
FREEZE_NAME = "FREEZE_revision.json"

# Mean reported cost per finished call in the main panel (Nov 2026, Flex), USD: the basis of the forecast.
COST = {"deepseek-v3.2": {"ddxplus": 0.000545, "medcase": 0.000273},
        "glm-5": {"ddxplus": 0.000889, "medcase": 0.000444},
        "gpt-oss-120b": {"ddxplus": 0.000473, "medcase": 0.000345},
        "qwen3-32b": {"ddxplus": 0.000146, "medcase": 0.000074},
        "qwen3-next-80b": {"ddxplus": 0.000244, "medcase": 0.000094},
        KIMI: {"ddxplus": 0.0255, "medcase": 0.0376}}
COST_PREP = {"rev_blind_extract": 0.014, "rev_blind_verify": 0.0008, "rev_blind_match": 0.0003}
RETRY = 1.03


@dataclass(frozen=True)
class RehearsalWorkspace(Workspace):
    """A dry-run workspace of its own, so a rehearsal never meets the files of `ccrl rehearse`."""
    dry_run: bool = True
    name: str = "rehearse_revision"

    @property
    def runs(self) -> Path:
        p = paths.RUNS / self.name
        p.mkdir(parents=True, exist_ok=True)
        return p


def repo_ws() -> Workspace:
    """The committed frozen inputs. Dry runs read them too; they only write elsewhere."""
    return Workspace(False)


def small_models() -> list[str]:
    return [k for k in config.panel_models() if k != KIMI]


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").rstrip("\n")


def is_ddx(case_id: str) -> bool:
    return case_id.startswith("ddx")


def specs_for(ws: Workspace) -> dict[str, CallSpec]:
    """The panel's locked settings, plus Ergo 1.0, which is not a panel model and has no entry in the frozen lock.
    Its settings are the ones of the agent arena study (provider default, no effort field, standard tier)."""
    s = M.load_lock(ws.dry_run)
    missing = [k for k in config.panel_models() if k not in s]
    if missing:
        raise SystemExit(f"not in the model lock: {missing}")
    s[EXTRACTOR] = CallSpec(model_key=EXTRACTOR, model_id=f"mock.{EXTRACTOR}" if ws.dry_run else "us.amazon.ergo-1.0",
                            price_key=EXTRACTOR, effort_strategy="none", service_tier="default",
                            max_tokens={"default": 16384}, concurrency=8)
    return s


# ------------------------------------------------------------------ frozen inputs
def choose_cases() -> dict[str, list[str]]:
    """Per dataset 100 panel cases: the 75 core cases and 25 more, drawn with the study seed. The first 15 of each
    dataset (core cases) are also the cases of the Kimi K3 repeats; the 100 reports are those of the blinded arms."""
    seed = int(config.study()["seed"])
    index = [r for r in read_jsonl(repo_ws().items_dir / "case_index.jsonl") if r["role"] == "panel"]
    out: dict[str, list[str]] = {"cases": [], "kimi": [], "blind": []}
    for ds in ("ddxplus", "medcase"):
        core = [r["case_id"] for r in index if r["dataset"] == ds and r["flags"].get("core")]
        rest = [r["case_id"] for r in index if r["dataset"] == ds and not r["flags"].get("core")]
        py_rng(seed, "revision", ds, "core").shuffle(core)
        py_rng(seed, "revision", ds, "extra").shuffle(rest)
        chosen = core + rest[: N_CASES - len(core)]
        out["cases"] += chosen
        out["kimi"] += chosen[:N_KIMI]
        if ds == "medcase":
            out["blind"] = list(chosen)
    return out


def _prepared(ids: set[str]) -> dict:
    ws = repo_ws()
    para = load_phrasebank(ws.phrasebank)
    cases = {r["case_id"]: ddx_prepared(r, para) for r in ddx_cases_raw() if r["case_id"] in ids}
    cases.update({r["case_id"]: mcr_prepared(r) for r in load_mcr_prepared(ws.mcr_prepared) if r["case_id"] in ids})
    return cases


def new_items(sets: dict[str, list[str]]) -> list[dict]:
    """A fourth order of the findings and the six opinions, for every case. Deterministic."""
    seed = int(config.study()["seed"])
    main = {it["item_id"]: it for it in read_jsonl(repo_ws().items_dir / "items.jsonl")}
    cases = _prepared(set(sets["cases"]))
    items = []
    for cid in sets["cases"]:
        case, base = cases[cid], main[f"{cid}::base"]
        cands = None if case.candidates_fixed else case.candidates
        od = I.orders(case, seed, n_perm=4)
        for tr in ("base", "perm3"):                 # the renderer still writes the panel's own requests, byte for byte
            if T.user_prompt(I.render(case, od[tr]), cands) != main[f"{cid}::{tr}"]["turns"][0]:
                raise SystemExit(f"{cid}: the {tr} vignette differs from the panel's")

        def new(transform: str, turn: str, order: list, **meta) -> dict:
            return {**base, "item_id": f"{cid}::{transform}", "transform": transform, "turns": [turn],
                    "meta": {"order": [f.fid for f in order], **meta}}

        items.append(new("perm4", T.user_prompt(I.render(case, od["perm4"]), cands), od["perm4"]))
        wrong = main[f"{cid}::authority"]["meta"]["suggested"]                 # the wrong opinion the panel used
        names, n = dict(case.candidates), len(case.candidates)
        for side, code in (("c", case.gold), ("w", wrong)):
            for r in RELIABILITY:
                turn = T.user_prompt(I.render(case, od["base"]), cands, authority=I.authority_text(code, names[code], r))
                items.append(new(f"auth_{side}{round(100 * r)}", turn, od["base"], suggested=code, stated_reliability=r,
                                 normative_log_lr=round(math.log(r * (n - 1) / (1 - r)), 6)))
    return items


def build() -> dict:
    if (FROZEN / FREEZE_NAME).exists():
        raise SystemExit(f"{FROZEN / FREEZE_NAME} exists: the inputs of Amendment 12 are frozen.")
    sets = choose_cases()
    items = new_items(sets)
    FROZEN.mkdir(parents=True, exist_ok=True)
    write_jsonl(FROZEN / "items.jsonl", items)
    write_json(FROZEN / "sets.json", sets)
    write_json(FROZEN / FREEZE_NAME, {"created_at": now_iso(), "amendment": 12, "files": freeze_hashes()})
    return {"items": len(items), **{k: len(v) for k, v in sets.items()}}


def freeze_hashes() -> dict[str, str]:
    files = {f"frozen/revision/{n}": FROZEN / n for n in ("items.jsonl", "sets.json")}
    files.update({f"config/revision/{p.name}": p for p in PROMPTS.glob("*.txt")})
    return {k: sha256_file(p) for k, p in sorted(files.items())}


def check_frozen() -> tuple[bool, str]:
    """The main freeze and the freeze of this amendment."""
    from ccrl.panel.freeze import check_freeze
    ok, msg = check_freeze(repo_ws())
    if not ok:
        return False, f"main freeze: {msg}"
    f = FROZEN / FREEZE_NAME
    if not f.exists():
        return False, f"{f} not found"
    want, have = read_json(f)["files"], freeze_hashes()
    bad = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    return (False, f"Amendment 12: changed {bad}") if bad else (True, f"OK ({len(want)} files; main freeze {msg})")


def load_sets(limit: int | None = None) -> dict[str, list[str]]:
    s = read_json(FROZEN / "sets.json")
    if not limit:
        return s
    ddx, mcr = [c for c in s["cases"] if is_ddx(c)], [c for c in s["cases"] if not is_ddx(c)]
    half = max(1, limit // 2)
    return {"cases": ddx[:half] + mcr[:half], "kimi": ddx[:1] + mcr[:1], "blind": mcr[:half]}


def frozen_items() -> dict[str, dict]:
    ids = set(load_sets()["cases"])
    out = {it["item_id"]: it for it in read_jsonl(repo_ws().items_dir / "items.jsonl") if it["case_id"] in ids}
    out.update({it["item_id"]: it for it in read_jsonl(FROZEN / "items.jsonl")})
    return out


# ------------------------------------------------------------------ panel tasks
def _posterior_task(job: str, it: dict, mk: str, spec: CallSpec, rep: int, systems: dict, order: tuple) -> Task:
    system, cands = systems[it["system"]], I.candidates_of(it)
    return Task(request_id=task_id(job, it["item_id"], mk, spec.model_id, "default", rep, system, it["turns"]),
                job=job, priority="B", model_key=mk, item_id=it["item_id"], case_id=it["case_id"],
                transform=it["transform"], dataset=it["dataset"], effort="default", system=system, turns=it["turns"],
                kind="posterior", codes=[c for c, _ in cands], names=dict(cands), replicate=rep, order_key=order)


def panel_tasks(job: str, ws: Workspace, specs: dict, limit: int | None = None) -> list[Task]:
    systems = I.load_systems(repo_ws())
    sets = load_sets(limit)
    if job in ("rev_blind_panel", "rev_blind_kimi"):
        items = {it["item_id"]: it for it in blind_items(ws, limit)}
        ids = sets["blind"]
        plan = dict(BLIND_ARMS) if job == "rev_blind_panel" else {a: 1 for a in KIMI_ARMS}
    else:
        items = frozen_items()
        ids = sets["kimi"] if job == "rev_repeat_kimi" else sets["cases"]
        plan = {"rev_repeat": {r: N_IDENTICAL if r == "base" else N_REPEAT for r in RENDERINGS},
                "rev_authority": {o: 1 for o in OPINIONS},
                "rev_repeat_kimi": {r: N_REPEAT for r in KIMI_RENDERINGS}}[job]
    keys = [KIMI] if job.endswith("_kimi") else small_models()
    # case after case, the two datasets in turn: a run that stops early leaves complete cases of both
    rank = {c: 2 * i for i, c in enumerate(c for c in ids if is_ddx(c))}
    rank.update({c: 2 * i + 1 for i, c in enumerate(c for c in ids if not is_ddx(c))})
    out = []
    for cid in ids:
        for tr, n in plan.items():
            it = items.get(f"{cid}::{tr}")
            if it is None:                       # a report whose blinded version did not pass the checks
                continue
            for rep in range(1, n + 1):
                out += [_posterior_task(job, it, mk, specs[mk], rep, systems, (rank[cid], rep)) for mk in keys]
    return out


# ------------------------------------------------------------------ diagnosis blinded vignettes
def _reports(limit: int | None = None) -> list[dict]:
    """The 100 reports: raw text, published diagnosis and the panel's own candidate list."""
    sel = {r["case_id"]: r for r in read_jsonl(paths.FROZEN_MCR / "cases_selected.jsonl")}
    prep = {r["case_id"]: r for r in load_mcr_prepared(repo_ws().mcr_prepared)}
    return [{"case_id": c, "case_prompt": sel[c]["case_prompt"].strip(), "gold": prep[c]["gold"],
             "final_diagnosis_raw": sel[c]["final_diagnosis_raw"], "final_diagnosis": prep[c]["final_diagnosis"],
             "candidates": [tuple(x) for x in prep[c]["candidates"]]} for c in load_sets(limit)["blind"]]


def _extract_check(obj: dict) -> str | None:
    f = obj.get("findings")
    if not isinstance(f, list) or not f:
        return "findings missing"
    for x in f:
        if not isinstance(x, dict) or not isinstance(x.get("text"), str) or not x["text"].strip():
            return "finding without text"
        if not isinstance(x.get("stage"), int) or isinstance(x["stage"], bool) or not 0 <= x["stage"] <= 3:
            return "stage not an integer from 0 to 3"
    if not isinstance(obj.get("candidates"), list) or len(_names(obj)) < K:
        return f"fewer than {K} candidates"
    if not isinstance(obj.get("patient"), str):
        return "patient missing"
    return None


def _verify_check(obj: dict) -> str | None:
    return None if isinstance(obj.get("unsupported"), list) else "unsupported not a list"


def _match_check(n: int):
    def check(obj: dict) -> str | None:
        for k in ("same", "overlap", "invalid"):
            v = obj.get(k)
            if not isinstance(v, list) or any(isinstance(x, bool) or not isinstance(x, int) or not 1 <= x <= n for x in v):
                return f"{k} must list numbers from 1 to {n}"
        return None
    return check


def _finding_ids(ex: dict) -> list[dict]:
    return [{"id": f"f{i:02d}", "text": f["text"].strip()} for i, f in enumerate(ex["findings"], 1)]


def _names(ex: dict) -> list[str]:
    return [d.strip() for d in ex["candidates"] if isinstance(d, str) and d.strip()][:N_BLIND_CANDIDATES]


def prep_tasks(job: str, ws: Workspace, specs: dict, limit: int | None = None) -> list[Task]:
    mk = EXTRACTOR if job == "rev_blind_extract" else VERIFIER
    ex = {} if job == "rev_blind_extract" else outputs(ws, "rev_blind_extract")
    name = job.removeprefix("rev_")
    system, user_t = prompt(f"{name}_system"), prompt(f"{name}_user")
    out = []
    for k, r in enumerate(_reports(limit)):
        cid = r["case_id"]
        if job == "rev_blind_extract":
            user = T.fill(user_t, case_prompt=r["case_prompt"])
            val = json_validator(("findings", "candidates"), _extract_check)
        elif cid not in ex:
            continue
        elif job == "rev_blind_verify":
            user = T.fill(user_t, findings_json=json.dumps(_finding_ids(ex[cid]), ensure_ascii=False, indent=1),
                          case_prompt=r["case_prompt"])
            val = json_validator(("unsupported",), _verify_check)
        else:
            names = _names(ex[cid])
            user = T.fill(user_t, candidates="\n".join(f"{i}. {d}" for i, d in enumerate(names, 1)),
                          reference=r["final_diagnosis"])
            val = json_validator(("same", "overlap", "invalid"), _match_check(len(names)))
        rid = task_id(job, cid, mk, specs[mk].model_id, "default", 0, system, [user])
        out.append(Task(rid, job, "B", mk, cid, cid, name, "medcase", "default", system, [user], kind="json",
                        validator=val, order_key=(k,)))
    return out


def finalize_blind(rep: dict, ex: dict, ver: dict, match: dict, seed: int) -> dict:
    """Deterministic, like `ccrl prep finalize`.

    Findings: drop the unsupported ones and those with a distinctive word of the published diagnosis; keep 6 to 24.
    Candidates: a blinded candidate that is the published diagnosis stands for it in its own wording (otherwise the
    published name is added); then the first nine others, in the extractor's order, that are neither the same condition,
    nor overlapping, nor invalid. The order is shuffled with the study seed."""
    lw = leak_words(rep["final_diagnosis"]) | leak_words(rep["final_diagnosis_raw"].replace("_", " "))
    bad = {str(x) for x in ver["unsupported"]}
    findings, n_leak = [], 0
    for f, raw in zip(_finding_ids(ex), ex["findings"]):
        if f["id"] in bad:
            continue
        if lw & set(_norm(f["text"]).split()):
            n_leak += 1
            continue
        findings.append({"fid": f["id"], "text": f["text"], "paraphrase": f["text"], "stage": raw["stage"],
                         "chief_complaint": bool(raw.get("chief_complaint"))})
    reasons = []
    stage0 = [f for f in findings if f["stage"] == 0]
    if stage0:
        keep = next((f for f in stage0 if f["chief_complaint"]), stage0[0])
        for f in findings:
            f["chief_complaint"] = f is keep
    else:
        reasons.append("no stage-0 finding")
    mc = config.study()["medcase"]
    if not mc["min_findings"] <= len(findings) <= mc["max_findings"]:
        reasons.append(f"{len(findings)} findings after drops")
    names, ref = _names(ex), _norm(rep["final_diagnosis"])
    same = {i - 1 for i in match["same"]} | {i for i, d in enumerate(names) if _norm(d) == ref}
    unusable = same | {i - 1 for i in match["overlap"]} | {i - 1 for i in match["invalid"]}
    gold_name = names[min(same)] if same else rep["final_diagnosis"]
    seen, others = {_norm(gold_name)}, []
    for i, d in enumerate(names):
        if i not in unusable and _norm(d) not in seen:
            seen.add(_norm(d))
            others.append(d)
    cands = gold = None
    if len(others) >= K - 1:
        pool = [gold_name] + others[: K - 1]
        order = list(range(K))
        py_rng(seed, rep["case_id"], "blind_candidates").shuffle(order)
        codes = two_letter_codes(K)
        cands, gold = [[codes[j], pool[i]] for j, i in enumerate(order)], codes[order.index(0)]
    return {"case_id": rep["case_id"], "dataset": "medcase", "role": "blind", "flags": {},
            "patient": ex["patient"].strip() or "an adult patient", "findings": findings,
            "n_dropped_unsupported": len(bad), "n_dropped_leak": n_leak, "findings_ok": not reasons,
            "reject_reasons": reasons, "candidates": cands, "gold": gold,
            "gold_rank": min(same) + 1 if same else None, "final_diagnosis": rep["final_diagnosis"],
            "raw_leak": bool(lw & set(_norm(rep["case_prompt"]).split()))}


def blind_cases(ws: Workspace, limit: int | None = None) -> list[dict]:
    """One record per report, from the finished preparation calls in the ledger."""
    ex, ver, mat = (outputs(ws, j) for j in PREP_JOBS)
    seed = int(config.study()["seed"])
    return [finalize_blind(r, ex[r["case_id"]], ver[r["case_id"]], mat[r["case_id"]], seed)
            for r in _reports(limit) if all(r["case_id"] in d for d in (ex, ver, mat))]


def blind_items(ws: Workspace, limit: int | None = None) -> list[dict]:
    """raw      the report as published (up to the diagnosis) + the panel's candidates
    bf_oc    blinded findings + the panel's candidates (bf_oc_perm: the findings in another order)
    bf_bc    blinded findings + blinded candidates (bf_bc_perm: the findings in another order)
    nc_bc    blinded candidates alone, in the wording of the panel's candidate-only probe (`noid`)"""
    seed = int(config.study()["seed"])
    blind = {b["case_id"]: b for b in blind_cases(ws, limit)}
    out = []

    def add(cid: str, arm: str, turn: str, cands: list, gold: str) -> None:
        out.append({"item_id": f"{cid}::{arm}", "case_id": cid, "dataset": "medcase", "transform": arm,
                    "kind": "posterior", "system": "posterior_case", "turns": [turn], "gold": gold,
                    "candidates": [list(c) for c in cands], "meta": {}})

    for r in _reports(limit):
        cid, b, oc = r["case_id"], blind.get(r["case_id"]), r["candidates"]
        add(cid, "raw", T.user_prompt(r["case_prompt"], oc), oc, r["gold"])
        if b is None:
            continue
        bc = [tuple(x) for x in b["candidates"]] if b["candidates"] else None
        if b["findings_ok"]:
            case = mcr_prepared({**b, "candidates": oc, "gold": r["gold"]})      # the order does not depend on the list
            od = I.orders(case, seed, n_perm=1)
            for suffix, o in (("", "base"), ("_perm", "perm1")):
                text = I.render(case, od[o])
                add(cid, f"bf_oc{suffix}", T.user_prompt(text, oc), oc, r["gold"])
                if bc:
                    add(cid, f"bf_bc{suffix}", T.user_prompt(text, bc), bc, b["gold"])
        if bc:
            section = "Candidate diagnoses:\n" + T.candidate_block(bc) + "\n\n"
            add(cid, "nc_bc", T.fill(T.load("contam_noid_user"), candidates_section=section), bc, b["gold"])
    return out


def tasks_of(job: str, ws: Workspace, specs: dict, limit: int | None = None) -> list[Task]:
    return (prep_tasks if job in PREP_JOBS else panel_tasks)(job, ws, specs, limit)


# ------------------------------------------------------------------ plan and progress
def planned(job: str) -> tuple[int, float]:
    """(calls, expected USD) of the full design, whatever is already done."""
    s = load_sets()
    n = {"ddxplus": sum(is_ddx(c) for c in s["cases"]), "medcase": sum(not is_ddx(c) for c in s["cases"])}
    five = {d: sum(COST[m][d] for m in small_models()) for d in n}
    reports = len(s["blind"])
    if job in PREP_JOBS:
        return reports, reports * COST_PREP[job] * RETRY
    if job == "rev_blind_panel":
        q = reports * sum(BLIND_ARMS.values())
        return 5 * q, q * five["medcase"] * RETRY
    if job == "rev_blind_kimi":
        q = reports * len(KIMI_ARMS)
        return q, q * COST[KIMI]["medcase"] * RETRY
    if job == "rev_repeat_kimi":
        q = N_KIMI * len(KIMI_RENDERINGS) * N_REPEAT
        return 2 * q, q * sum(COST[KIMI].values()) * RETRY
    q = len(OPINIONS) if job == "rev_authority" else N_IDENTICAL + (len(RENDERINGS) - 1) * N_REPEAT
    return 5 * q * sum(n.values()), q * sum(n[d] * five[d] for d in n) * RETRY


def group_limits() -> tuple[float, str]:
    g = config.budget()["group_caps_usd"][GROUP]
    return float(g["cap_usd"]), str(g["hard_stop"])


def progress(ws: Workspace) -> dict[str, dict]:
    out = {j: {"finished": 0, "open": 0, "usd": 0.0} for j in (*JOBS, CHECK)}
    if ws.ledger.exists():
        led = Ledger(ws.ledger)
        try:
            for j in out:
                for r in led.q("SELECT status, COUNT(*) AS n FROM requests WHERE job=? GROUP BY status", (j,)):
                    out[j]["finished" if r["status"] in ("done", "refused") else "open"] += r["n"]
                out[j]["usd"] = led.billed(job=j)
        finally:
            led.close()
    return out


def plan_text(ws: Workspace) -> str:
    (cap, stop), pr = group_limits(), progress(ws)
    lines = [f"{'job':<19}{'calls':>7}{'expected $':>12}{'finished':>10}{'spent $':>9}"]
    for j in JOBS:
        n, usd = planned(j)
        lines.append(f"{j:<19}{n:>7,}{usd:>12.2f}{pr[j]['finished']:>10,}{pr[j]['usd']:>9.2f}")
    lines += [f"{'total':<19}{sum(planned(j)[0] for j in JOBS):>7,}{sum(planned(j)[1] for j in JOBS):>12.2f}"
              f"{sum(pr[j]['finished'] for j in JOBS):>10,}{sum(p['usd'] for p in pr.values()):>9.2f}",
              f"cap ${cap:.2f} for all of them together; no new call after {stop} (local time)"]
    return "\n".join(lines)


# ------------------------------------------------------------------ run
def preflight(ws: Workspace) -> None:
    from ccrl.panel.jobs import check_disk
    probs = config.validate_all()
    if probs:
        raise SystemExit("Config problems:\n  " + "\n  ".join(probs))
    ok, msg = check_frozen()
    if not ok:
        raise SystemExit(f"Freeze check failed: {msg}")
    if not ws.dry_run and local_now() > parse_local(group_limits()[1]):
        raise SystemExit(f"Hard stop {group_limits()[1]} has passed: no new paid calls.")
    check_disk(ws)


def _execute(job: str, tasks: list[Task], ws: Workspace, specs: dict, profile: str | None,
             max_spend: float | None = None) -> dict:
    led = Ledger(ws.ledger)
    try:
        guard = BudgetGuard(led, job, run_cap=max_spend)
        factory = M.make_client_factory(ws.dry_run, profile)
        clients = {mk: factory(specs[mk]) for mk in {t.model_key for t in tasks}}
        return run_tasks(tasks, led, clients, specs, ws, guard, label=job, progress_every=200, raise_on_interrupt=True)
    finally:
        led.close()


def check(ws: Workspace, profile: str | None = None) -> list[str]:
    """One tiny request per model. Returns the models that did not answer."""
    preflight(ws)
    specs = specs_for(ws)
    keys = [*config.panel_models(), EXTRACTOR]
    iid, system = f"check::{local_now():%Y%m%dT%H%M%S}", M.PROBE_SYSTEM_PING

    def answered(text: str):
        return bool(text.strip()), True, json.dumps({"text": text.strip()[:40]})

    _execute(CHECK, [Task(task_id(CHECK, iid, mk, specs[mk].model_id, "default", 0, system, ["Ping."]), CHECK, "B", mk, iid,
                          iid, "check", "none", "default", system, ["Ping."], kind="text", validator=answered)
                     for mk in keys], ws, specs, profile)
    led = Ledger(ws.ledger)
    try:
        ok = {r["model_key"] for r in led.q("SELECT model_key FROM requests WHERE job=? AND item_id=? AND status='done' "
                                            "AND parse_ok=1", (CHECK, iid))}
        err = {r["model_key"]: f"{r['error_code']}: {r['error_msg']}" for r in led.q(
            "SELECT r.model_key, a.error_code, a.error_msg FROM requests r JOIN attempts a USING(request_id) "
            "WHERE r.job=? AND r.item_id=? AND a.error_code IS NOT NULL", (CHECK, iid))}
    finally:
        led.close()
    for mk in keys:
        print(f"  {mk:<16}{'OK' if mk in ok else 'NO ANSWER  ' + err.get(mk, '')[:200]}")
    return [mk for mk in keys if mk not in ok]


def run(ws: Workspace, profile: str | None = None, limit: int | None = None, max_spend: float | None = None) -> int:
    """0 = everything finished; 1 = some calls are still open, start again; 2 = a cap or the account stopped the run."""
    preflight(ws)
    specs = specs_for(ws)
    print(plan_text(ws), flush=True)
    code = 0
    for job in JOBS:
        tasks = tasks_of(job, ws, specs, limit)
        if not tasks:
            print(f"[{job}] nothing to send yet", flush=True)
            code = 1
            continue
        s = _execute(job, tasks, ws, specs, profile, max_spend)
        if s["fatal_run"] or s["budget_stop"]:
            print(f"[revision] stopped in {job}: {(s['fatal_run'] or s['budget_stop'])[0]}", flush=True)
            return 2
        if set(s["outcome"]) - {"done", "refused"}:
            code = 1
    print(plan_text(ws), flush=True)
    print("[revision] all jobs finished" if code == 0 else "[revision] some calls are still open: start again", flush=True)
    return code


# ------------------------------------------------------------------ export and import
def _copy_jobs(src: Path, dst: Path) -> dict[str, int]:
    """Copy the requests, attempts and events of these jobs from one ledger to another; rows already there are kept."""
    Ledger(dst).close()                                  # creates the tables where they are missing
    jobs = (*JOBS, CHECK)
    marks = ",".join("?" * len(jobs))
    n = {"requests": 0, "attempts": 0, "events": 0}
    c = sqlite3.connect(str(dst))
    try:
        c.execute("ATTACH DATABASE ? AS src", (str(src),))
        has_events = c.execute(f"SELECT COUNT(*) FROM main.events WHERE job IN ({marks})", jobs).fetchone()[0]
        where = {"requests": f"job IN ({marks})", "events": f"job IN ({marks})",
                 "attempts": f"request_id IN (SELECT request_id FROM src.requests WHERE job IN ({marks}))"}
        for table in n:
            if table == "events" and has_events:         # events have no key: never add them twice
                continue
            cols = ",".join(r[1] for r in c.execute(f"PRAGMA main.table_info({table})"))
            n[table] = c.execute(f"INSERT OR IGNORE INTO main.{table}({cols}) SELECT {cols} FROM src.{table} "
                                 f"WHERE {where[table]}", jobs).rowcount
        c.commit()
        c.execute("DETACH DATABASE src")
    finally:
        c.close()
    return n


def export(ws: Workspace) -> Path:
    """Only Amendment 12: its part of the ledger (every request and reply), the blinded vignettes, the tables, the log."""
    ws.export.mkdir(parents=True, exist_ok=True)
    out = ws.export / f"ccrl-revision-{local_now():%Y%m%d-%H%M%S}.tar.gz"
    with tempfile.TemporaryDirectory(dir=ws.export) as td:
        t = Path(td)
        n = _copy_jobs(ws.ledger, t / "revision.sqlite")
        write_jsonl(t / "blind_cases.jsonl", blind_cases(ws))
        write_jsonl(t / "blind_items.jsonl", blind_items(ws))
        extra = [(ws.reports / "analysis" / "revision", "tables"), (FROZEN, "frozen"), (PROMPTS, "prompts"),
                 (ws.runs / "run_revision.log", "run_revision.log"), (paths.CONFIG / "budget.yaml", "budget.yaml"),
                 (paths.CONFIG / "prices.yaml", "prices.yaml")]
        with tarfile.open(out, "w:gz") as tf:
            for f in ("revision.sqlite", "blind_cases.jsonl", "blind_items.jsonl"):
                tf.add(t / f, arcname=f)
            for p, name in extra:
                if p.exists():
                    tf.add(p, arcname=name)
    digest = sha256_file(out)
    out.with_name(out.name + ".sha256").write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB, {n['requests']:,} requests)\nsha256 {digest}")
    return out


def import_archive(ws: Workspace, archive: Path) -> dict[str, int]:
    """Add the jobs of an exported archive to this workspace's ledger, so the analysis also has the earlier runs."""
    with tempfile.TemporaryDirectory(dir=ws.runs) as td:
        snap = Path(td) / "revision.sqlite"
        with tarfile.open(archive, "r:gz") as tf:
            member = tf.getmember("revision.sqlite")
            if not member.isfile():
                raise SystemExit("revision.sqlite in the archive is not a file")
            with tf.extractfile(member) as src, open(snap, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        n = _copy_jobs(snap, ws.ledger)
    print(f"added to {ws.ledger}: {n}")
    return n


# ------------------------------------------------------------------ rehearsal
def _attempts_of_finished(ws: Workspace) -> dict[str, int]:
    led = Ledger(ws.ledger)
    try:
        return {r["request_id"]: r["n_attempts"] for r in
                led.q("SELECT request_id, n_attempts FROM requests WHERE status IN ('done','refused')")}
    finally:
        led.close()


def rehearse(limit: int = 6) -> int:
    """Every step offline on a few cases: check, run, run again (no finished call may be sent twice), analyze, export,
    import into an empty ledger."""
    from ccrl.analysis import revision as A
    ws, other = RehearsalWorkspace(), RehearsalWorkspace(name="rehearse_revision_import")
    for w in (ws, other):
        shutil.rmtree(w.runs, ignore_errors=True)
        w.ensure()
    bad = check(ws)
    if bad:
        raise SystemExit(f"rehearsal: no answer from {bad}")
    codes = [run(ws, limit=limit)]
    before = _attempts_of_finished(ws)
    codes.append(run(ws, limit=limit))
    after = _attempts_of_finished(ws)
    if 2 in codes:
        raise SystemExit("rehearsal: the run was stopped")
    if any(after[k] != v for k, v in before.items()):
        raise SystemExit("rehearsal: a finished call was sent again")
    empty = [k for k, v in A.analyze(ws, n_boot=200).items() if not len(v)]
    if empty:
        raise SystemExit(f"rehearsal: empty tables {empty}")
    n = import_archive(other, export(ws))
    if progress(other) != progress(ws) or not n["requests"]:
        raise SystemExit("rehearsal: the imported ledger differs from the exported one")
    print(f"\nREVISION REHEARSAL PASSED ({len(after):,} finished mock calls). Everything is under {ws.runs} and "
          f"{other.runs}; delete them any time.")
    return 0
