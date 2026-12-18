"""Amendment 12: frozen inputs, shared cap, clean stop, the estimators, and the whole sequence on the mock."""
import itertools
import signal

import numpy as np
import pandas as pd
import pytest

from ccrl import config
from ccrl.analysis import revision as A
from ccrl.bedrock import models as M
from ccrl.bedrock.ledger import Ledger
from ccrl.bedrock.runner import BudgetGuard, run_tasks
from ccrl.panel import revision as V
from ccrl.util import canonical_json, read_json, read_jsonl


# ------------------------------------------------------------------ inputs
def test_frozen_inputs_rebuild_identically():
    ok, msg = V.check_frozen()
    assert ok, msg
    sets = read_json(V.FROZEN / "sets.json")
    assert V.choose_cases() == sets
    assert [len(sets[k]) for k in ("cases", "kimi", "blind")] == [200, 30, 100] and len(set(sets["cases"])) == 200
    committed = read_jsonl(V.FROZEN / "items.jsonl")
    assert canonical_json(V.new_items(sets)) == canonical_json(committed)


def test_new_requests_extend_the_panel_requests():
    items = V.frozen_items()
    main = {it["item_id"]: it for it in read_jsonl(V.repo_ws().items_dir / "items.jsonl")}
    same_order = 0
    for cid in V.load_sets()["cases"]:
        # a wrong opinion at 50% is the panel's own authority request, byte for byte
        assert items[f"{cid}::auth_w50"]["turns"] == main[f"{cid}::authority"]["turns"]
        assert items[f"{cid}::auth_c50"]["meta"]["suggested"] == items[f"{cid}::base"]["gold"]
        assert len({items[f"{cid}::{o}"]["turns"][0] for o in V.OPINIONS}) == 6
        same_order += len({items[f"{cid}::{r}"]["turns"][0] for r in V.RENDERINGS}) < len(V.RENDERINGS)
    assert same_order == 0                              # eight different texts for every case
    neutral = items[f"{V.load_sets()['blind'][0]}::auth_w10"]["meta"]["normative_log_lr"]
    assert neutral == 0                                 # 10% right among ten candidates carries no information


def test_plan_fits_the_cap():
    cap, stop = V.group_limits()
    assert sum(V.planned(j)[1] for j in V.JOBS) < 0.95 * cap and cap == 56 and stop.startswith("2026-12-30")
    assert set(config.budget()["group_caps_usd"]["revision"]["jobs"]) == {*V.JOBS, V.CHECK}
    specs = V.specs_for(V.RehearsalWorkspace())
    for job in ("rev_repeat", "rev_authority", "rev_blind_extract", "rev_repeat_kimi"):
        tasks = V.tasks_of(job, V.RehearsalWorkspace(), specs)
        assert len(tasks) == V.planned(job)[0] == len({t.request_id for t in tasks})


def test_extraction_never_shows_the_diagnosis():
    specs = V.specs_for(V.RehearsalWorkspace())
    tasks = V.prep_tasks("rev_blind_extract", V.RehearsalWorkspace(), specs)
    reports = {r["case_id"]: r for r in V._reports()}
    assert len(tasks) == 100 and {t.model_key for t in tasks} == {"ergo-1.0"} and "ergo-1.0" not in config.panel_models()
    for t in tasks:
        rest = (t.system + t.turns[0]).replace(reports[t.case_id]["case_prompt"], "")
        assert reports[t.case_id]["final_diagnosis"].lower() not in rest.lower()


# ------------------------------------------------------------------ spending and stopping
def _mock_run(tmp_path, tasks, guard_kw=None, **kw):
    ws = V.RehearsalWorkspace(name="t").ensure()
    led = Ledger(ws.ledger)
    specs = V.specs_for(ws)
    factory = M.make_client_factory(True)
    guard = BudgetGuard(led, tasks[0].job, **(guard_kw or {}))
    out = run_tasks(tasks, led, {k: factory(specs[k]) for k in {t.model_key for t in tasks}}, specs, ws, guard, "t",
                    quiet=True, **kw)
    return out, led, guard


def test_running_totals_equal_the_ledger(tmp_runs, tmp_path):
    ws = V.RehearsalWorkspace(name="t").ensure()
    tasks = V.panel_tasks("rev_authority", ws, V.specs_for(ws), limit=20)
    out, led, guard = _mock_run(tmp_path, tasks)
    assert out["ran"] == len(tasks) == 20 * 6 * 5
    kept = guard.total, guard.job_total, guard.group_total
    guard.refresh()
    assert np.allclose(kept, (guard.total, guard.job_total, guard.group_total), atol=1e-9)
    assert guard.group_total < guard.job_total              # the group counts the Flex discount, the guard does not
    led.close()


def test_group_cap_and_group_hard_stop(tmp_runs, tmp_path, monkeypatch):
    ws = V.RehearsalWorkspace(name="t").ensure()
    tasks = V.panel_tasks("rev_authority", ws, V.specs_for(ws), limit=4)
    real = config.budget()
    for change, why in (({"cap_usd": 0.25}, "cap $0.25 of the group"), ({"hard_stop": "2026-01-01T00:00:00"}, "hard stop")):
        group = {**real["group_caps_usd"]["revision"], **change}
        monkeypatch.setattr(config, "budget", lambda g=group: {**real, "group_caps_usd": {"revision": g}})
        out, led, guard = _mock_run(tmp_path, tasks)
        assert out["budget_stop"] and why in out["budget_stop"][0]
        assert led.billed(job=tuple(group["jobs"])) <= group["cap_usd"]
        led.close()
    monkeypatch.setattr(config, "budget", lambda: real)
    assert BudgetGuard(Ledger(tmp_path / "x.sqlite"), "panel_main").group is None        # other jobs are not affected


def test_one_interrupt_stops_everything_and_nothing_is_paid_twice(tmp_runs, tmp_path):
    ws = V.RehearsalWorkspace(name="t").ensure()
    tasks = V.panel_tasks("rev_authority", ws, V.specs_for(ws), limit=10)
    calls = itertools.count()
    real = tasks[0].__class__.validate

    def once(self, text):
        if next(calls) == 30:
            signal.raise_signal(signal.SIGINT)
        return real(self, text)

    tasks[0].__class__.validate = once
    try:
        with pytest.raises(KeyboardInterrupt):
            _mock_run(tmp_path, tasks, raise_on_interrupt=True)
    finally:
        tasks[0].__class__.validate = real
    led = Ledger(ws.ledger)
    n = {r["request_id"]: r["n_attempts"] for r in led.q("SELECT request_id, n_attempts FROM requests WHERE status='done'")}
    assert 0 < len(n) < len(tasks) and led.q("SELECT COUNT(*) AS n FROM attempts WHERE status='inflight'")[0]["n"] == 0
    led.close()
    out, led, _ = _mock_run(tmp_path, tasks)
    assert out["ran"] == len(tasks) - len(n)
    assert all(led.request(k)["n_attempts"] == v for k, v in n.items())
    led.close()


# ------------------------------------------------------------------ blinded vignettes
def _blind(**change):
    rep = {"case_id": "mcr-x", "final_diagnosis": "Gallbladder volvulus", "final_diagnosis_raw": "GallbladderVolvulus",
           "case_prompt": "text"}
    ex = {"patient": "a man", "findings": [{"text": f"Finding number {i}.", "stage": i % 3, "chief_complaint": i == 3}
                                           for i in range(9)], "candidates": [f"Disease {i}" for i in range(15)]}
    args = {"rep": rep, "ex": ex, "ver": {"unsupported": []}, "match": {"same": [], "overlap": [], "invalid": []}}
    args.update(change)
    return args


def test_blinded_candidates():
    a = _blind()
    b = V.finalize_blind(**a, seed=1)
    assert b["findings_ok"] and len(b["candidates"]) == 10 and b["gold_rank"] is None
    assert dict(b["candidates"])[b["gold"]] == "Gallbladder volvulus"                    # not listed: added
    assert {n for _, n in b["candidates"]} == {"Gallbladder volvulus", *(f"Disease {i}" for i in range(9))}
    b = V.finalize_blind(**_blind(match={"same": [4, 6], "overlap": [1], "invalid": [2]}), seed=1)
    assert b["gold_rank"] == 4 and dict(b["candidates"])[b["gold"]] == "Disease 3"        # listed: keeps its own wording
    assert {n for _, n in b["candidates"]}.isdisjoint({"Disease 0", "Disease 1", "Disease 5", "Gallbladder volvulus"})
    b = V.finalize_blind(**_blind(match={"same": [], "overlap": [1, 2, 3, 4], "invalid": [5, 6, 7]}), seed=1)
    assert b["candidates"] is None and b["findings_ok"]                                   # eight others are too few


def test_blinded_findings():
    a = _blind(ver={"unsupported": ["f02"]})
    a["ex"]["findings"][4]["text"] = "Imaging suggested a volvulus."
    b = V.finalize_blind(**a, seed=1)
    assert {f["fid"] for f in b["findings"]} == {f"f{i:02d}" for i in (1, 3, 4, 6, 7, 8, 9)} and b["n_dropped_leak"] == 1
    assert [f["fid"] for f in b["findings"] if f["chief_complaint"]] == ["f04"]
    a["ver"]["unsupported"] = ["f02", "f03", "f06"]
    assert not V.finalize_blind(**a, seed=1)["findings_ok"]                              # five are too few


# ------------------------------------------------------------------ estimators
def _answers(rng, centre, spread, n, rendering, case, model="m", gold=0):
    p = rng.dirichlet(np.asarray(centre) * spread, n)
    return [{"job": "rev_repeat", "model_key": model, "case_id": case, "dataset": "ddxplus", "transform": rendering,
             "replicate": i + 1, "ok": True, "p": q, "top": int(q.argmax()), "gold": gold, "usd": 1.0, "tin": 10, "tout": 5,
             "ms": 100.0 * (i + 1)} for i, q in enumerate(p)]


def test_shift_and_spread_are_unbiased():
    rng = np.random.default_rng(0)
    rows = []
    for c in range(300):
        rows += _answers(rng, [.5, .3, .2], 10, 8, "base", f"c{c}") + _answers(rng, [.5, .3, .2], 10, 5, "perm1", f"c{c}")
        rows += _answers(rng, [.3, .5, .2], 10, 5, "para", f"c{c}") + _answers(rng, [.5, .3, .2], 3, 5, "cue", f"c{c}")
    total, per = A.variation(pd.DataFrame(rows), "rev_repeat", ("base", "perm1", "para", "cue"))
    m = per.groupby("rendering")[[c for c in per if "_" in c and c not in ("model_key", "case_id")]].mean()
    for k in ("js", "flip", "sq"):
        assert np.allclose(m[f"delta_{k}"], m[f"shift_{k}"] + m[f"spread_{k}"])
        assert abs(m.loc["perm1", f"shift_{k}"]) < 0.012 and abs(m.loc["perm1", f"spread_{k}"]) < 0.012
    assert abs(m.loc["para", "shift_sq"] - 0.08) < 0.01                        # (0.2, -0.2, 0) squared, no bias from noise
    # more scatter, same mean: the paper's excess is positive although the mean answer is unchanged
    assert m.loc["cue", "delta_sq"] > 0.05 and abs(m.loc["cue", "shift_sq"]) < 0.01 and m.loc["cue", "spread_sq"] > 0.05
    assert len(total) == 300 and (total["between_sq"].mean() > total["within_sq"].mean())


def test_ensemble_scores():
    one = np.array([[.6, .4, 0.], [.1, .9, 0.], [.2, .2, .6]])
    s = A._score(one, 0)
    assert s["vote"]["top1"] == pytest.approx(1 / 3) and s["mean"]["top1"] == 0          # three way tie; mean favours the second
    assert s["mean"]["brier"] == pytest.approx(((one.mean(0) - [1, 0, 0]) ** 2).sum())
    g = np.random.default_rng(0)
    assert [len(A._subsets("identical", n, g)) for n in A.SIZES] == [8, 28, 56, 56, 1]
    assert all(len({r for r, _ in s}) == 8 for s in A._subsets("different", 8, g))
    rng = np.random.default_rng(1)
    rows = []
    for c in range(40):
        for r in V.RENDERINGS:
            rows += _answers(rng, [.4, .35, .25], 4, 8 if r == "base" else 5, r, f"c{c}")
    d = pd.DataFrame(rows)
    d.loc[d.index[0], ["ok", "p", "top"]] = [False, None, -1]                             # one invalid answer
    E = A.ensembles(d)
    x = E[(E["how"] == "mean") & (E["case_id"] != "c0")].groupby(["kind", "size"])[["top1", "calls", "usd", "s_at_once"]].mean()
    assert x.loc[("identical", "8"), "calls"] == 8 and x.loc[("identical", "8"), "s_at_once"] == pytest.approx(0.8)
    assert x.loc[("identical", "8"), "top1"] > x.loc[("identical", "1"), "top1"]
    assert 2 <= x.loc[("identical", "adaptive"), "calls"] <= 8
    assert E[(E["case_id"] == "c0") & (E["kind"] == "identical") & (E["size"] == "1")]["failed"].iloc[0] == pytest.approx(1 / 8)


def test_opinions_against_an_ideal_reader():
    q = np.array([.5, .3, .1, .1])
    base = [{"job": "rev_repeat", "model_key": "m", "case_id": "c", "dataset": "medcase", "transform": "base", "replicate": i,
             "ok": True, "p": q, "top": 0, "gold": 0, "K": 4, "suggested": -1, "r": None} for i in range(1, 9)]
    lr = 0.5 * 3 / 0.5
    post = q * [1, lr, 1, 1] / (q * [1, lr, 1, 1]).sum()
    row = {"job": "rev_authority", "model_key": "m", "case_id": "c", "dataset": "medcase", "transform": "auth_w50",
           "replicate": 1, "ok": True, "p": post, "top": int(post.argmax()), "gold": 0, "K": 4, "suggested": 1, "r": 0.5}
    a = A.authority(pd.DataFrame(base + [row])).iloc[0]
    assert a["p_minus_bayes"] == pytest.approx(0) and a["log_odds_shift"] == pytest.approx(a["normative"]) == pytest.approx(np.log(3))
    assert a["adopt"] == 1 and a["adopt_alone"] == 0 and a["acc_bayes"] == 0 and a["side"] == "wrong"


# ------------------------------------------------------------------ the whole sequence
def test_rehearsal(tmp_runs, capsys):
    assert V.rehearse(limit=6) == 0
    text = capsys.readouterr().out
    assert "REVISION REHEARSAL PASSED" in text
    t = A.folder(V.RehearsalWorkspace())
    v = pd.read_csv(t / "variance.csv")
    assert set(v["job"]) == {"rev_repeat", "rev_repeat_kimi"} and set(v["metric"]) == set(A.METRICS)
    p = pd.read_csv(t / "predictions.csv")
    assert list(p["id"]) == ["R1", "R2", "R3", "R4", "E1", "E2", "E3", "E4", "E5", "A1", "A2", "A3", "B1", "B2", "B3", "B4",
                             "B5", "B6", "K1"]


def test_predictions_with_empty_tables():
    """A partial run leaves some tables empty: every prediction is then untestable, not an error (16 Dec 2026)."""
    import pandas as pd
    from ccrl.analysis import revision as A
    T = {k: pd.DataFrame() for k in ("variance", "excess", "ensembles", "ensemble_contrasts", "authority",
                                      "authority_mix", "blind_prep", "blinded", "blinded_contrasts", "validity")}
    P = A.predictions(T)
    assert len(P) == 19 and P["holds"].isna().all()


def test_parse_huge_integer_is_not_a_number():
    """A reply with an integer too large for a float stopped the run of 16 Dec 2026; it is now an invalid answer."""
    from ccrl.prompts.parse import parse_posterior
    r = parse_posterior('{"p": {"AA": ' + "9" * 400 + ', "AB": 0}}', ["AA", "AB"])
    assert not r.ok and "non-numeric" in r.error

