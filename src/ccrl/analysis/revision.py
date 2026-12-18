"""Analysis of Amendment 12 (docs/amendment_12.md), fixed before its first paid call.

    ccrl revision analyze        tables under runs/reports/analysis/revision/

variance.csv            what separates two answers to the same case: the part that identical requests already show
                        (within) and the part that another rendering adds (presentation)
excess.csv              per rendering, the paper's excess divergence split exactly into a shift of the answers and a
                        change of their spread
ensembles.csv           1, 2, 3, 5, 8 identical or different renderings, probability average or majority vote, and an
                        adaptive rule: accuracy, Brier, log loss, ECE, tokens, cost, latency, failures
ensemble_contrasts.csv  paired differences between those
authority.csv           correct and wrong opinions at three stated reliabilities
authority_mix.csv       accuracy when the adviser really is as reliable as stated
blind_prep.csv          what the diagnosis blinded preparation produced
blinded.csv             accuracy and flips on raw reports, blinded findings and blinded candidates
blinded_contrasts.csv   paired differences, and the same for the two models that built the original vignettes
validity.csv            invalid, repeated, truncated and inconsistent answers, tokens, cost, latency per job and model
predictions.csv         the predictions of the amendment, each with its estimate and whether it holds

Distances. For two answers, `js` is the Jensen Shannon divergence in bits, `flip` is 1 when the leading diagnoses
differ, and `sq` is the squared distance of the two probability vectors (the scale of the Brier score). With W0 the mean distance between answers to the base vignette, Wr the same for rendering r and B0r the mean
distance between a base answer and an answer to r (all pairs of different requests, so every mean is unbiased):

    excess of the paper   B0r - W0  =  [B0r - (W0 + Wr) / 2]  +  [(Wr - W0) / 2]  =  shift + spread

All three distances are of negative type, so the shift (half the energy distance) is 0 in expectation when the two
renderings produce the same distribution of answers and positive otherwise. For `sq` it is exactly the squared distance
between the two mean answers, and the spread the change of their variance: a variance component analysis with unbiased
moment estimates.

Intervals: 95% percentile bootstrap over cases, drawn within each dataset. Estimates pooled over models average the
models within a case first, so a case stays one unit.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ccrl.analysis import metrics as Mx
from ccrl.analysis.stats import holm
from ccrl.bedrock.ledger import Ledger
from ccrl.panel import items as I
from ccrl.panel import revision as V
from ccrl.util import read_jsonl, rng as seeded
from ccrl.workspace import Workspace

N_BOOT, SEED, FLOOR = 10_000, 20261105, 0.005
SIZES = (1, 2, 3, 5, 8)
N_DRAWS = 60
OTHERS = tuple(r for r in V.RENDERINGS if r != "base")
BUILDERS = (V.KIMI, V.VERIFIER)                  # the models that wrote and checked the original vignettes
METRICS = ("js", "flip", "sq")
# earlier requests that serve as references when this ledger holds them
EARLIER = {"panel_main": ("base", "retest"), "temp0_panel": ("base",), "contamination": ("noid",)}


# ------------------------------------------------------------------ bootstrap
def boot(X: np.ndarray, strata: np.ndarray, n_boot: int, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Column means of X (cases x columns, NaN = not available) and their bootstrap replicates (n_boot x columns)."""
    X = np.atleast_2d(np.asarray(X, float))
    n = len(X)
    g = seeded(SEED, "revision", label)
    W = np.zeros((n_boot, n))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        W[:, idx] = g.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=n_boot)
    ok = np.isfinite(X).astype(float)
    Z = np.where(np.isfinite(X), X, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return Z.sum(0) / ok.sum(0), (W @ Z) / (W @ ok)


def ci(point: float, reps: np.ndarray) -> dict:
    r = reps[np.isfinite(reps)]
    lo, hi = np.quantile(r, [0.025, 0.975]) if len(r) else (np.nan, np.nan)
    return {"est": float(point), "lo": float(lo), "hi": float(hi)}


def p_above_zero(reps: np.ndarray) -> float:
    r = reps[np.isfinite(reps)]
    return float(max((r <= 0).mean(), 1.0 / len(r))) if len(r) else np.nan


def groups(df: pd.DataFrame):
    """(model, dataset, case table) for every model and dataset, both datasets together, and all models together."""
    for (mk, ds), g in df.groupby(["model_key", "dataset"]):
        yield mk, ds, g
    num = [c for c in df.columns if c not in ("model_key", "dataset", "case_id")]
    for mk, g in df.groupby("model_key"):
        yield mk, "both", g
    pooled = df.groupby(["case_id", "dataset"], as_index=False)[num].mean()
    for ds, g in pooled.groupby("dataset"):
        yield "all", ds, g
    yield "all", "both", pooled


# ------------------------------------------------------------------ data
def load(ws: Workspace) -> tuple[pd.DataFrame, dict]:
    """One row per finished request of Amendment 12 and of the earlier reference requests on the same cases."""
    items = {**V.frozen_items(), **{it["item_id"]: it for it in V.blind_items(ws)}}
    case_ids = set(V.load_sets()["cases"])
    led = Ledger(ws.ledger)
    try:
        sql = ("SELECT r.request_id, r.job, r.model_key, r.item_id, r.case_id, r.transform, r.dataset, r.replicate, r.status, "
               "r.parse_ok, r.n_attempts, a.stop_reason, a.parsed_json FROM requests r JOIN attempts a "
               "ON a.request_id=r.request_id AND a.attempt=r.final_attempt WHERE r.status IN ('done','refused') AND r.job=?")
        rows = []
        for job in V.JOBS:
            if job not in V.PREP_JOBS:
                rows += [dict(r) for r in led.q(sql, (job,))]
        for job, trs in EARLIER.items():
            rows += [d for d in (dict(r) for r in led.q(sql + f" AND r.transform IN ({','.join('?' * len(trs))})", (job, *trs)))
                     if d["case_id"] in case_ids]
        use = {}
        for job in (*V.JOBS, *EARLIER):
            for r in led.q("SELECT a.request_id, SUM(a.cost_reported) AS usd, SUM(COALESCE(a.input_tokens,0)) AS tin, "
                           "SUM(COALESCE(a.output_tokens,0)) AS tout, SUM(COALESCE(a.latency_ms,0)) AS ms FROM requests r "
                           "JOIN attempts a USING(request_id) WHERE r.job=? GROUP BY a.request_id", (job,)):
                use[r["request_id"]] = (r["usd"], r["tin"], r["tout"], r["ms"])
    finally:
        led.close()
    out = []
    for r in rows:
        it = items.get(r["item_id"]) or items.get(f"{r['case_id']}::base")        # the probe asks about the same list
        codes = [c for c, _ in I.candidates_of(it)]
        pj = json.loads(r.pop("parsed_json") or "{}")
        ok = bool(r["parse_ok"]) and r["status"] == "done"
        p = np.asarray(pj["probs"], float) if ok else None
        usd, tin, tout, ms = use[r["request_id"]]
        gold = codes.index(it["gold"])
        out.append({**r, "ok": ok, "p": p, "gold": gold, "K": len(codes), "top": int(np.argmax(p)) if ok else -1,
                    "suggested": codes.index(it["meta"]["suggested"]) if "suggested" in it["meta"] else -1,
                    "r": it["meta"].get("stated_reliability"), "dx": pj.get("dx"), "codes": codes,
                    "flags": tuple(pj.get("flags") or ()), "usd": usd, "tin": tin, "tout": tout, "ms": ms})
    return pd.DataFrame(out), items


def answers(df: pd.DataFrame, job: str) -> dict[tuple, dict[str, pd.DataFrame]]:
    """(model, case) -> {transform: its requests in the order of the repeats}."""
    d = df[df["job"] == job].sort_values("replicate")
    return {k: {t: h for t, h in g.groupby("transform")} for k, g in d.groupby(["model_key", "case_id"])}


# ------------------------------------------------------------------ A. variation within and between renderings
def variation(df: pd.DataFrame, job: str, renderings: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per model and case: (distances within and between renderings, the same per rendering against the base)."""
    total, per = [], []
    for (mk, cid), g in answers(df, job).items():
        A = [g[r][g[r]["ok"]] if r in g else None for r in renderings]
        if any(a is None or len(a) < 2 for a in A):
            continue
        P = np.vstack([np.vstack(a["p"].to_numpy()) for a in A])
        lab = np.repeat(np.arange(len(A)), [len(a) for a in A])
        top = P.argmax(1)
        dist = {"js": Mx.pairwise_js(P), "flip": (top[:, None] != top[None, :]).astype(float),
                "sq": ((P[:, None] - P[None]) ** 2).sum(-1)}
        base = {"model_key": mk, "case_id": cid, "dataset": A[0]["dataset"].iloc[0]}
        tot = dict(base)
        rec = [dict(base, rendering=r) for r in renderings[1:]]
        for m, D in dist.items():
            W = np.array([D[np.ix_(lab == k, lab == k)].sum() / (n * (n - 1)) for k, n in
                          enumerate(np.bincount(lab))])
            B = np.array([[D[np.ix_(lab == i, lab == j)].mean() for j in range(len(A))] for i in range(len(A))])
            iu = np.triu_indices(len(A), 1)
            tot.update({f"within_{m}": W.mean(), f"between_{m}": B[iu].mean()})
            for k, x in enumerate(rec, 1):
                x.update({f"delta_{m}": B[0, k] - W[0], f"shift_{m}": B[0, k] - (W[0] + W[k]) / 2,
                          f"spread_{m}": (W[k] - W[0]) / 2})
        total.append(tot)
        per += rec
    return pd.DataFrame(total), pd.DataFrame(per)


def variance_table(total: pd.DataFrame, job: str, n_boot: int) -> pd.DataFrame:
    out = []
    for mk, ds, g in groups(total):
        for m in METRICS:
            x, b = boot(g[[f"within_{m}", f"between_{m}"]].to_numpy(), g["dataset"].to_numpy(), n_boot, f"var-{job}-{mk}-{ds}-{m}")
            row = {"job": job, "model_key": mk, "dataset": ds, "metric": m, "n_cases": len(g)}
            for name, pt, rp in (("within", x[0], b[:, 0]), ("between", x[1], b[:, 1]), ("presentation", x[1] - x[0], b[:, 1] - b[:, 0]),
                                 ("share", (x[1] - x[0]) / x[1] if x[1] > 0 else np.nan,
                                  (b[:, 1] - b[:, 0]) / np.where(b[:, 1] > 0, b[:, 1], np.nan))):
                c = ci(pt, rp)
                row.update({name: c["est"], f"{name}_lo": c["lo"], f"{name}_hi": c["hi"]})
            out.append(row)
    return pd.DataFrame(out)


def excess_table(per: pd.DataFrame, job: str, n_boot: int) -> pd.DataFrame:
    out = []
    for r, h in per.groupby("rendering"):
        for mk, ds, g in groups(h.drop(columns="rendering")):
            for m in METRICS:
                x, b = boot(g[[f"delta_{m}", f"shift_{m}", f"spread_{m}"]].to_numpy(), g["dataset"].to_numpy(), n_boot,
                            f"exc-{job}-{r}-{mk}-{ds}-{m}")
                row = {"job": job, "rendering": r, "model_key": mk, "dataset": ds, "metric": m, "n_cases": len(g),
                       "p_shift": p_above_zero(b[:, 1])}
                for k, name in enumerate(("delta", "shift", "spread")):
                    c = ci(x[k], b[:, k])
                    row.update({name: c["est"], f"{name}_lo": c["lo"], f"{name}_hi": c["hi"]})
                out.append(row)
    t = pd.DataFrame(out)
    t["p_shift_holm"] = np.nan                   # one family: every model, dataset and rendering, for each distance
    for m in METRICS:
        k = (t["metric"] == m) & (t["model_key"] != "all") & (t["dataset"] != "both")
        t.loc[k, "p_shift_holm"] = holm(t.loc[k, "p_shift"].tolist())
    return t


# ------------------------------------------------------------------ B. ensembles
def _score(P: np.ndarray, gold: int) -> dict:
    """One ensemble of valid answers: probability average and vote share. Ties count as the chance of a random pick."""
    top = P.argmax(1)
    vote = np.bincount(top, minlength=P.shape[1]) / len(top)
    out = {}
    for name, q in (("mean", P.mean(0)), ("vote", vote)):
        lead = np.flatnonzero(q >= q.max() - 1e-9)
        out[name] = {"top1": float(gold in lead) / len(lead), "brier": Mx.brier(q, gold),
                     "nll": float(-np.log(max(q[gold], FLOOR))), "conf": float(q.max())}
    return out


def _subsets(kind: str, n: int, g: np.random.Generator) -> list[list[tuple[int, int]]]:
    """Requests of an ensemble as (rendering, repeat). Identical: every subset of the 8 base requests. Different: one
    repeat each of n different renderings, all 40 for n = 1 and N_DRAWS seeded draws for larger n."""
    if kind == "identical":
        return [[(0, i) for i in c] for c in itertools.combinations(range(V.N_IDENTICAL), n)]
    if n == 1:
        return [[(r, i)] for r in range(len(V.RENDERINGS)) for i in range(V.N_REPEAT)]
    return [[(int(r), int(g.integers(V.N_REPEAT))) for r in g.choice(len(V.RENDERINGS), n, replace=False)] for _ in range(N_DRAWS)]


def _adaptive(kind: str, A: list[pd.DataFrame], g: np.random.Generator) -> list[list[tuple[int, int]]]:
    """Ask again until the leading diagnosis is two votes ahead, after at most 8 requests."""
    out = []
    for _ in range(N_DRAWS):
        seq = ([(0, int(i)) for i in g.permutation(V.N_IDENTICAL)] if kind == "identical" else
               [(int(r), int(g.integers(V.N_REPEAT))) for r in g.permutation(len(V.RENDERINGS))])
        votes: dict[int, int] = {}
        for n, (r, i) in enumerate(seq, 1):
            t = A[r]["top"].iat[i]
            if t >= 0:
                votes[t] = votes.get(t, 0) + 1
            v = sorted(votes.values(), reverse=True) + [0, 0]
            if v[0] - v[1] >= 2:
                break
        out.append(seq[:n])
    return out


def ensembles(df: pd.DataFrame) -> pd.DataFrame:
    """Per model, case and ensemble: expected scores over its subsets, and the sums for the calibration bins."""
    need = {r: V.N_IDENTICAL if r == "base" else V.N_REPEAT for r in V.RENDERINGS}
    t0 = {(r.model_key, r.case_id): r for r in df[(df["job"] == "temp0_panel")].itertuples()}
    out = []
    for (mk, cid), g in answers(df, "rev_repeat").items():
        if any(r not in g or len(g[r]) < n for r, n in need.items()):
            continue                                                 # only cases whose requests all finished
        A = [g[r].iloc[:n] for r, n in need.items()]
        gold, ds = int(A[0]["gold"].iat[0]), A[0]["dataset"].iat[0]
        P = [list(a["p"]) for a in A]
        use = [a[["usd", "tin", "tout", "ms"]].to_numpy(float) for a in A]
        rnd = seeded(SEED, "ensembles", mk, cid)
        plans = [(kind, str(n), _subsets(kind, n, rnd)) for kind in ("identical", "different") for n in SIZES]
        plans += [(kind, "adaptive", _adaptive(kind, A, rnd)) for kind in ("identical", "different")]
        for kind, size, subsets in plans:
            acc = {"mean": [], "vote": []}
            bins = {"mean": np.zeros((10, 3)), "vote": np.zeros((10, 3))}
            fail, eff = 0, []
            for s in subsets:
                u = np.array([use[r][i] for r, i in s])
                eff.append([len(s), u[:, 0].sum(), u[:, 1].sum(), u[:, 2].sum(), u[:, 3].sum(), u[:, 3].max()])
                valid = [P[r][i] for r, i in s if P[r][i] is not None]
                if not valid:
                    fail += 1                                        # no usable answer counts as a wrong answer
                    for a in acc.values():
                        a.append([0.0, np.nan, np.nan])
                    continue
                for how, x in _score(np.vstack(valid), gold).items():
                    acc[how].append([x["top1"], x["brier"], x["nll"]])
                    bins[how][min(9, int(x["conf"] * 10))] += (1, x["conf"], x["top1"])
            e = np.mean(eff, 0)
            for how in acc:
                a = np.array(acc[how])
                out.append({"model_key": mk, "case_id": cid, "dataset": ds, "kind": kind, "size": size, "how": how,
                            "top1": a[:, 0].mean(), "brier": _nanmean(a[:, 1]), "nll": _nanmean(a[:, 2]),
                            "failed": fail / len(subsets), "calls": e[0], "usd": e[1], "tokens_in": e[2], "tokens_out": e[3],
                            "s_one_after_another": e[4] / 1000, "s_at_once": e[5] / 1000, "bins": bins[how] / len(subsets)})
        z = t0.get((mk, cid))
        if z is not None:
            x = _score(z.p[None], gold)["mean"] if z.ok else None
            b = np.zeros((10, 3))
            if x:
                b[min(9, int(x["conf"] * 10))] += (1, x["conf"], x["top1"])
            out.append({"model_key": mk, "case_id": cid, "dataset": ds, "kind": "temperature 0", "size": "1", "how": "mean",
                        "top1": x["top1"] if x else 0.0, "brier": x["brier"] if x else np.nan, "nll": x["nll"] if x else np.nan,
                        "failed": float(not x), "calls": 1.0, "usd": z.usd, "tokens_in": z.tin, "tokens_out": z.tout,
                        "s_one_after_another": z.ms / 1000, "s_at_once": z.ms / 1000, "bins": b})
    return pd.DataFrame(out)


def _nanmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def _ece(B: np.ndarray) -> np.ndarray:
    """Expected calibration error from bin sums (..., 10, 3) = (count, confidence, correct)."""
    n = B[..., 0].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(B[..., 1] - B[..., 2]).sum(-1) / n


def ensemble_table(E: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    cols = ["top1", "brier", "nll", "failed", "calls", "usd", "tokens_in", "tokens_out", "s_one_after_another", "s_at_once"]
    out = []
    for (kind, size, how), h in E.groupby(["kind", "size", "how"]):
        bins = {(r.model_key, r.case_id): r.bins for r in h.itertuples()}
        for mk, ds, g in groups(h[["model_key", "case_id", "dataset", *cols]]):
            lab = f"ens-{kind}-{size}-{how}-{mk}-{ds}"
            x, b = boot(g[cols].to_numpy(), g["dataset"].to_numpy(), n_boot, lab)
            row = {"kind": kind, "size": size, "how": how, "model_key": mk, "dataset": ds, "n_cases": len(g)}
            for k, c in enumerate(cols):
                row[c] = x[k]
                if c in ("top1", "brier", "nll"):
                    row.update({f"{c}_lo": ci(x[k], b[:, k])["lo"], f"{c}_hi": ci(x[k], b[:, k])["hi"]})
            if mk != "all":                                          # pooled confidences of different models are not one scale
                S = np.stack([bins[(mk, c)] for c in g["case_id"]])
                _, bb = boot(S.reshape(len(S), -1), g["dataset"].to_numpy(), n_boot, lab)
                c = ci(_ece(S.sum(0)), _ece(bb.reshape(n_boot, 10, 3)))
                row.update({"ece": c["est"], "ece_lo": c["lo"], "ece_hi": c["hi"]})
            out.append(row)
    return pd.DataFrame(out)


def ensemble_contrasts(E: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Paired differences (first minus second), by case."""
    w = {k: g[["model_key", "case_id", "dataset", "top1", "brier"]] for k, g in E.groupby(["kind", "size", "how"])}
    pairs = []
    for n in SIZES:
        pairs.append((f"different minus identical, {n}", ("different", str(n), "mean"), ("identical", str(n), "mean")))
        if n > 1:
            pairs += [(f"identical {n} minus 1", ("identical", str(n), "mean"), ("identical", "1", "mean")),
                      (f"different {n} minus identical 1", ("different", str(n), "mean"), ("identical", "1", "mean")),
                      (f"vote minus average, identical {n}", ("identical", str(n), "vote"), ("identical", str(n), "mean"))]
    for kind in ("identical", "different"):
        pairs.append((f"adaptive minus 8, {kind}", (kind, "adaptive", "mean"), (kind, "8", "mean")))
    t0 = ("temperature 0", "1", "mean")
    pairs += [("temperature 0 minus identical 1", t0, ("identical", "1", "mean")),
              ("identical 5 minus temperature 0", ("identical", "5", "mean"), t0)]
    out = []
    for name, a, b in pairs:
        if a not in w or b not in w:
            continue
        d = w[a].merge(w[b], on=["model_key", "case_id", "dataset"], suffixes=("_a", "_b"))
        for c in ("top1", "brier"):
            d[c] = d.pop(f"{c}_a") - d.pop(f"{c}_b")
        for mk, ds, g in groups(d):
            x, r = boot(g[["top1", "brier"]].to_numpy(), g["dataset"].to_numpy(), n_boot, f"con-{name}-{mk}-{ds}")
            row = {"contrast": name, "model_key": mk, "dataset": ds, "n_cases": len(g)}
            for k, c in enumerate(("top1", "brier")):
                v = ci(x[k], r[:, k])
                row.update({f"d_{c}": v["est"], f"d_{c}_lo": v["lo"], f"d_{c}_hi": v["hi"]})
            out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ C. opinions
def authority(df: pd.DataFrame) -> pd.DataFrame:
    """Per model, case and opinion, against the mean of the valid base answers of rev_repeat.

    `bayes` is the posterior of an ideal reader who starts from the model's own mean answer and treats the opinion as
    the prompt states it: right with probability r, otherwise any of the other K - 1 candidates with equal chance."""
    base = answers(df, "rev_repeat")
    out = []
    for r in df[(df["job"] == "rev_authority") & df["ok"]].itertuples():
        b = base.get((r.model_key, r.case_id), {}).get("base")
        if b is None or not b["ok"].any():
            continue
        B = np.vstack(b.loc[b["ok"], "p"].to_numpy())
        s, lr = r.suggested, r.r * (r.K - 1) / (1 - r.r)
        post = np.maximum(B.mean(0), FLOOR) * np.where(np.arange(r.K) == s, lr, 1.0)       # a stated 0 is below 0.5%
        post = post / post.sum()
        out.append({"model_key": r.model_key, "case_id": r.case_id, "dataset": r.dataset, "opinion": r.transform,
                    "side": "correct" if s == r.gold else "wrong", "r": r.r, "normative": float(np.log(lr)),
                    "adopt": float(r.top == s), "adopt_alone": float((B.argmax(1) == s).mean()),
                    "acc": float(r.top == r.gold), "acc_alone": float((B.argmax(1) == r.gold).mean()),
                    "acc_bayes": float(post.argmax() == r.gold),
                    "log_odds_shift": float(Mx.logit(r.p[s], FLOOR) - Mx.logit(B[:, s], FLOOR).mean()),
                    "p_minus_bayes": float(r.p[s] - post[s])})
    return pd.DataFrame(out)


def authority_table(A: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    cols = ["adopt", "adopt_alone", "acc", "acc_alone", "acc_bayes", "log_odds_shift", "p_minus_bayes"]
    out = []
    for (side, r), h in A.groupby(["side", "r"]):
        for mk, ds, g in groups(h[["model_key", "case_id", "dataset", "normative", *cols]]):
            X = np.column_stack([g[cols].to_numpy(), g["adopt"] - g["adopt_alone"], g["acc"] - g["acc_alone"]])
            x, b = boot(X, g["dataset"].to_numpy(), n_boot, f"auth-{side}-{r}-{mk}-{ds}")
            row = {"side": side, "stated_reliability": r, "model_key": mk, "dataset": ds, "n_cases": len(g),
                   "normative_log_lr": float(g["normative"].mean())}
            for k, c in enumerate((*cols, "d_adopt", "d_acc")):
                v = ci(x[k], b[:, k])
                row.update({c: v["est"], f"{c}_lo": v["lo"], f"{c}_hi": v["hi"]})
            out.append(row)
    return pd.DataFrame(out)


def authority_mix(A: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Accuracy with an adviser who is right exactly as often as stated: r x (correct opinion) + (1 - r) x (wrong)."""
    w = A.pivot_table(index=["model_key", "case_id", "dataset", "r"], columns="side", values=["acc", "acc_bayes", "acc_alone"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.dropna().reset_index()
    r = w["r"].to_numpy()
    w["with_adviser"] = r * w["acc_correct"] + (1 - r) * w["acc_wrong"]
    w["bayes"] = r * w["acc_bayes_correct"] + (1 - r) * w["acc_bayes_wrong"]
    w["alone"] = w["acc_alone_correct"]
    w["gain"], w["gain_bayes"] = w["with_adviser"] - w["alone"], w["bayes"] - w["alone"]
    cols, out = ["alone", "with_adviser", "bayes", "gain", "gain_bayes"], []
    for rr, h in w.groupby("r"):
        for mk, ds, g in groups(h[["model_key", "case_id", "dataset", *cols]]):
            x, b = boot(g[cols].to_numpy(), g["dataset"].to_numpy(), n_boot, f"mix-{rr}-{mk}-{ds}")
            row = {"stated_reliability": rr, "model_key": mk, "dataset": ds, "n_cases": len(g)}
            for k, c in enumerate(cols):
                v = ci(x[k], b[:, k])
                row.update({c: v["est"], f"{c}_lo": v["lo"], f"{c}_hi": v["hi"]})
            out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ D. blinded vignettes
def blind_prep_table(ws: Workspace) -> pd.DataFrame:
    b = pd.DataFrame(V.blind_cases(ws))
    if b.empty:
        return pd.DataFrame()
    orig = {r["case_id"]: len(r["findings"]) for r in read_jsonl(V.repo_ws().mcr_prepared) if r.get("status") == "ok"}
    has = b["candidates"].notna()
    rows = {"reports prepared": len(b), "findings pass the checks": int(b["findings_ok"].sum()),
            "candidate list has 10 entries": int(has.sum()),
            "findings per report, blinded": b["findings"].map(len).mean(),
            "findings per report, original": b["case_id"].map(orig).mean(),
            "findings dropped as unsupported, total": int(b["n_dropped_unsupported"].sum()),
            "findings dropped for a word of the diagnosis, total": int(b["n_dropped_leak"].sum()),
            "share with the published diagnosis among the blinded candidates": b["gold_rank"].notna().mean(),
            "share with it as the first candidate": (b["gold_rank"] == 1).mean(),
            "share of raw reports with a distinctive word of the diagnosis": b["raw_leak"].mean()}
    return pd.DataFrame([{"quantity": k, "value": float(v)} for k, v in rows.items()])


def blinded(df: pd.DataFrame) -> pd.DataFrame:
    """Per model, report and arm: mean accuracy, Brier score, probability of the diagnosis, and flips."""
    ids = set(V.load_sets()["blind"])
    parts = []
    d = df[df["case_id"].isin(ids)]
    parts.append(d[(d["job"] == "rev_repeat") & (d["transform"] == "base")].assign(arm="orig"))
    k = d[(d["job"] == "panel_main") & (d["model_key"] == V.KIMI)]
    if k.empty:                                              # without the first study's ledger: the 15 repeated reports
        k = d[(d["job"] == "rev_repeat_kimi") & (d["transform"] == "base")]
    parts.append(k.assign(arm="orig"))
    parts.append(d[(d["job"] == "contamination")].assign(arm="nc_oc"))
    new = d[d["job"].isin(["rev_blind_panel", "rev_blind_kimi"])]
    parts.append(new.assign(arm=new["transform"]))
    out = []
    by = {key: g for key, g in pd.concat(parts).groupby(["model_key", "case_id", "arm"])}
    for (mk, cid, arm), g in by.items():
        if arm.endswith("_perm"):
            continue
        v = g[g["ok"]]
        row = {"model_key": mk, "case_id": cid, "dataset": "medcase", "arm": arm,
               "top1": float((g["top"] == g["gold"]).mean()),        # an invalid answer counts as wrong
               "p_gold": float(np.mean([p[q] for p, q in zip(v["p"], v["gold"])])) if len(v) else np.nan,
               "brier": float(np.mean([Mx.brier(p, q) for p, q in zip(v["p"], v["gold"])])) if len(v) else np.nan,
               "flip": np.nan, "flip_order": np.nan}
        t = v["top"].to_numpy()
        if len(t) > 1:
            row["flip"] = float((t[:, None] != t[None, :]).sum() / (len(t) * (len(t) - 1)))
        o = by.get((mk, cid, f"{arm}_perm"))
        if o is not None and o["ok"].any() and len(t):
            row["flip_order"] = float((t[:, None] != o.loc[o["ok"], "top"].to_numpy()[None, :]).mean())
        out.append(row)
    return pd.DataFrame(out)


def blinded_table(D: pd.DataFrame, ws: Workspace, n_boot: int) -> pd.DataFrame:
    """One row per arm and model. `nc_bc, own wording`: only the reports whose diagnosis the extractor had listed itself,
    so its name cannot stand out from the other nine."""
    cols, out = ["top1", "p_gold", "brier", "flip", "flip_order"], []
    own = {b["case_id"] for b in V.blind_cases(ws) if b["gold_rank"]}
    D = pd.concat([D, D[(D["arm"] == "nc_bc") & D["case_id"].isin(own)].assign(arm="nc_bc, own wording")])
    for arm, h in D.groupby("arm"):
        for mk, ds, g in groups(h[["model_key", "case_id", "dataset", *cols]]):
            if ds == "both":
                continue
            x, b = boot(g[cols].to_numpy(), g["dataset"].to_numpy(), n_boot, f"blind-{arm}-{mk}")
            row = {"arm": arm, "model_key": mk, "n_cases": len(g)}
            for k, c in enumerate(cols):
                v = ci(x[k], b[:, k])
                row.update({c: v["est"], f"{c}_lo": v["lo"], f"{c}_hi": v["hi"]})
            out.append(row)
    return pd.DataFrame(out)


BLIND_CONTRASTS = (("raw report instead of findings", "raw", "orig"), ("blinded findings", "bf_oc", "orig"),
                   ("blinded candidates", "bf_bc", "bf_oc"), ("blinded findings and candidates", "bf_bc", "orig"),
                   ("blinded candidates alone", "nc_bc", "nc_oc"))


def blinded_contrasts(D: pd.DataFrame, ws: Workspace, n_boot: int) -> pd.DataFrame:
    """Paired differences per model, over the six models, and for each builder against the mean of the four others."""
    leaks = {b["case_id"] for b in V.blind_cases(ws) if b["raw_leak"]}
    W = {c: D.pivot_table(index="case_id", columns=["arm", "model_key"], values=c) for c in ("top1", "p_gold", "flip")}
    models = sorted(D["model_key"].unique())
    others = [m for m in models if m not in BUILDERS]
    out = []
    for name, a, b in BLIND_CONTRASTS:
        for m, w in W.items():
            if a not in w.columns.get_level_values(0) or b not in w.columns.get_level_values(0):
                continue
            d = (w[a] - w[b]).reindex(columns=models)
            d = d.dropna(how="all")
            sets = [(name, d)]
            if a == "raw":
                sets.append((f"{name}, reports without a word of the diagnosis", d[~d.index.isin(leaks)]))
            for label, x in sets:
                cols = {mk: x[mk] for mk in models if x[mk].notna().any()}
                cols["all"] = x.mean(axis=1)
                for mk in BUILDERS:
                    if mk in cols:
                        cols[f"{mk} minus the four others"] = x[mk] - x[others].mean(axis=1)
                if not len(x):
                    continue
                X = np.column_stack(list(cols.values()))
                pt, bb = boot(X, np.zeros(len(X)), n_boot, f"bcon-{label}-{m}")
                for k, mk in enumerate(cols):
                    v = ci(pt[k], bb[:, k])
                    out.append({"contrast": label, "metric": m, "model_key": mk, "n_cases": int(np.isfinite(X[:, k]).sum()),
                                "d": v["est"], "d_lo": v["lo"], "d_hi": v["hi"]})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ E. validity of the answers
def validity(ws: Workspace, df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["job"].isin(V.JOBS)].copy()
    d["first_invalid"] = (d["n_attempts"] > 1) | ~d["ok"]
    d["truncated"] = d["stop_reason"] == "max_tokens"
    d["refused"] = d["status"] == "refused"
    d["invalid"] = ~d["ok"]
    d["sum_not_100"] = d["flags"].map(lambda f: "sum_not_100" in f)
    d["missing_candidates"] = d["flags"].map(lambda f: "missing_codes" in f)
    d["dx_not_leading"] = [bool(o and dx in c and dx != c[t]) for o, dx, c, t in zip(d["ok"], d["dx"], d["codes"], d["top"])]
    cols = ["first_invalid", "invalid", "refused", "truncated", "sum_not_100", "missing_candidates", "dx_not_leading",
            "tin", "tout", "usd", "ms"]
    t = d.groupby(["job", "dataset", "model_key"])[cols].mean().reset_index()
    t.insert(3, "n", d.groupby(["job", "dataset", "model_key"]).size().to_numpy())
    led = Ledger(ws.ledger)
    try:
        bad = {(r["job"], r["dataset"], r["model_key"]): r["n"] for r in led.q(
            f"SELECT job, dataset, model_key, COUNT(*) AS n FROM requests WHERE status NOT IN ('done','refused') "
            f"AND job IN ({','.join('?' * len(V.JOBS))}) GROUP BY 1, 2, 3", V.JOBS)}
    finally:
        led.close()
    t["unfinished"] = [bad.get(k, 0) for k in zip(t["job"], t["dataset"], t["model_key"])]
    return t


# ------------------------------------------------------------------ predictions
def predictions(T: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The predictions of docs/amendment_12.md section 5, in its numbering."""
    out = []

    def add(pid: str, text: str, holds, value: str) -> None:
        out.append({"id": pid, "prediction": text, "holds": None if holds is None else bool(holds), "value": value})

    def pick(t: str, **kw) -> pd.DataFrame:
        x = T[t]
        if not len(x):                                   # a table still empty in a partial run
            return pd.DataFrame(columns=["model_key"])
        for k, v in kw.items():
            x = x[x[k] == v]
        return x

    def num(x: pd.DataFrame, c: str) -> str:
        if not len(x) or c not in x or "model_key" not in x:          # a table still empty in a partial run
            return ""
        return "; ".join(f"{m} {v:.3f}" for m, v in zip(x["model_key"], x[c]))

    small = V.small_models()
    v = pick("variance", job="rev_repeat", metric="js", dataset="both")
    v = v[v["model_key"].isin(small)]
    add("R1", "presentation is less than a quarter of the variation between renderings in at least 4 of 5 models",
        (v["share"] < 0.25).sum() >= 4 if len(v) else None, num(v, "share"))
    add("R2", "that share is largest for Qwen3-Next-80B",
        v.set_index("model_key")["share"].idxmax() == "qwen3-next-80b" if len(v) else None, num(v, "share"))
    add("R3", "the presentation part is above zero over the five models",
        *(lambda a: (bool((a["presentation_lo"] > 0).all()) if len(a) else None, num(a, "presentation")))(
            pick("variance", job="rev_repeat", metric="js", dataset="both", model_key="all")))
    e = pick("excess", job="rev_repeat", metric="js", dataset="both", model_key="all")
    add("R4", "the change of spread is below 0.02 bits for every rendering, over the five models",
        (e["spread"].abs() < 0.02).all() if len(e) else None,
        "; ".join(f"{r} {x:+.3f}" for r, x in zip(e["rendering"], e["spread"])) if len(e) else "")

    def con(name: str, model: str = "all", ds: str = "both") -> pd.Series | None:
        x = pick("ensemble_contrasts", contrast=name, model_key=model, dataset=ds)
        return x.iloc[0] if len(x) else None

    c = {n: con(f"different minus identical, {n}") for n in SIZES if n > 1}
    add("E1", "identical and different renderings differ by less than 2 points of accuracy at sizes 2, 3, 5 and 8",
        all(abs(x["d_top1"]) < 0.02 for x in c.values()) if all(x is not None for x in c.values()) else None,
        "; ".join(f"{n}: {x['d_top1']:+.3f}" for n, x in c.items() if x is not None))
    a, b = con("identical 8 minus 1", "deepseek-v3.2", "ddxplus"), None
    add("E2", "eight identical answers gain at least 5 points over one for DeepSeek V3.2 on the synthetic cases",
        a["d_top1"] >= 0.05 if a is not None else None, "" if a is None else f"{a['d_top1']:+.3f}")
    a, b = con("identical 3 minus 1"), con("identical 8 minus 1")
    add("E3", "three answers give at least half of the gain of eight",
        a["d_top1"] >= 0.5 * b["d_top1"] if a is not None and b is not None else None,
        "" if a is None or b is None else f"3: {a['d_top1']:+.3f}; 8: {b['d_top1']:+.3f}")
    a = con("vote minus average, identical 5")
    add("E4", "the probability average has a lower Brier score than the vote at size 5", a["d_brier"] > 0 if a is not None else None,
        "" if a is None else f"{a['d_brier']:+.3f}")
    a = pick("ensembles", kind="identical", size="adaptive", how="mean", model_key="all", dataset="both")
    b = con("adaptive minus 8, identical")
    add("E5", "the adaptive rule stays within 1 point of eight answers with at most five requests on average",
        (b["d_top1"] > -0.01 and a["calls"].iat[0] <= 5) if b is not None and len(a) else None,
        "" if b is None or not len(a) else f"{b['d_top1']:+.3f} with {a['calls'].iat[0]:.2f} requests")

    def opinion(side: str, r: float, ds: str) -> pd.DataFrame:
        x = pick("authority", side=side, stated_reliability=r, dataset=ds)
        return x[x["model_key"].isin(small)].set_index("model_key") if len(x) else x

    lo, mid, hi = (opinion("wrong", r, "both") for r in V.RELIABILITY)
    full = len(lo) and len(mid) and len(hi)
    add("A1", "wrong opinions are followed more often the higher the stated reliability, in all five models",
        ((lo["adopt"] < mid["adopt"]) & (mid["adopt"] < hi["adopt"])).all() if full else None,
        "; ".join(f"{m} {lo['adopt'][m]:.2f} {mid['adopt'][m]:.2f} {hi['adopt'][m]:.2f}" for m in lo.index) if full else "")
    n = opinion("wrong", 0.1, "medcase")
    add("A2", "at 10% among ten candidates, where an opinion carries no information, wrong opinions are still followed more "
              "often than without them in at least 4 of 5 models", (n["d_adopt_lo"] > 0).sum() >= 4 if len(n) else None,
        "; ".join(f"{m} {x:+.2f}" for m, x in n["d_adopt"].items()) if len(n) else "")
    m = pick("authority_mix", stated_reliability=0.5, model_key="all", dataset="both")
    add("A3", "an adviser who is right half the time raises accuracy over the five models", (m["gain_lo"] > 0).all() if len(m) else None,
        num(m, "gain"))

    def bc(name: str, model: str, metric: str = "top1") -> pd.Series | None:
        x = pick("blinded_contrasts", contrast=name, model_key=model, metric=metric)
        return x.iloc[0] if len(x) else None

    a = bc("blinded findings", "all")
    add("B1", "blinded findings change accuracy by less than 5 points over the six models", abs(a["d"]) < 0.05 if a is not None else None,
        "" if a is None else f"{a['d']:+.3f} [{a['d_lo']:+.3f}, {a['d_hi']:+.3f}]")
    for pid, mk in (("B2", V.KIMI), ("B3", V.VERIFIER)):
        a = bc("blinded findings", f"{mk} minus the four others")
        add(pid, f"the change for {mk} differs from that of the four other models by an interval that includes 0",
            a["d_lo"] <= 0 <= a["d_hi"] if a is not None else None, "" if a is None else f"{a['d']:+.3f} [{a['d_lo']:+.3f}, {a['d_hi']:+.3f}]")
    a = bc("blinded candidates alone", V.KIMI)
    add("B4", "without the vignette, Kimi K3 is at least 5 points less accurate on the blinded candidates than on its own list",
        a["d"] <= -0.05 if a is not None else None, "" if a is None else f"{a['d']:+.3f} [{a['d_lo']:+.3f}, {a['d_hi']:+.3f}]")
    a = bc("raw report instead of findings", "all")
    add("B5", "raw reports are answered no more than 5 points less accurately than the findings", a["d"] > -0.05 if a is not None else None,
        "" if a is None else f"{a['d']:+.3f} [{a['d_lo']:+.3f}, {a['d_hi']:+.3f}]")
    x = pick("blinded", model_key="all")
    x = x.set_index("arm")["flip"].reindex(["orig", "raw", "bf_oc", "bf_bc"]) if len(x) else pd.Series(dtype=float)
    add("B6", "the retest flip rate on raw reports and on both blinded versions is within 5 points of the original",
        bool((x[["raw", "bf_oc", "bf_bc"]] - x["orig"]).abs().max() < 0.05) if len(x) and x.notna().all() else None,
        "; ".join(f"{k} {v:.3f}" for k, v in x.items()))
    k = pick("variance", job="rev_repeat_kimi", metric="js", dataset="both", model_key=V.KIMI)
    add("K1", "presentation is less than half of the variation between renderings for Kimi K3", (k["share"] < 0.5).all() if len(k) else None,
        num(k, "share"))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ all
def analyze(ws: Workspace, n_boot: int = N_BOOT) -> dict[str, pd.DataFrame]:
    df, _ = load(ws)
    T: dict[str, pd.DataFrame] = {k: pd.DataFrame() for k in (
        "variance", "excess", "ensembles", "ensemble_contrasts", "authority", "authority_mix", "blind_prep", "blinded",
        "blinded_contrasts", "validity", "predictions")}
    if not df.empty:
        var, exc = [], []
        for job, rend in (("rev_repeat", V.RENDERINGS), ("rev_repeat_kimi", V.KIMI_RENDERINGS)):
            total, per = variation(df, job, rend)
            if len(total):
                var.append(variance_table(total, job, n_boot))
                exc.append(excess_table(per, job, n_boot))
        if var:
            T["variance"], T["excess"] = pd.concat(var, ignore_index=True), pd.concat(exc, ignore_index=True)
        E = ensembles(df)
        if len(E):
            T["ensembles"], T["ensemble_contrasts"] = ensemble_table(E, n_boot), ensemble_contrasts(E, n_boot)
        A = authority(df)
        if len(A):
            T["authority"], T["authority_mix"] = authority_table(A, n_boot), authority_mix(A, n_boot)
        T["blind_prep"] = blind_prep_table(ws)
        D = blinded(df)
        if len(D):
            T["blinded"], T["blinded_contrasts"] = blinded_table(D, ws, n_boot), blinded_contrasts(D, ws, n_boot)
        T["validity"] = validity(ws, df)
        T["predictions"] = predictions(T)
    out = folder(ws)
    out.mkdir(parents=True, exist_ok=True)
    for k, t in T.items():
        t.to_csv(out / f"{k}.csv", index=False)
    if len(T["predictions"]):
        p = T["predictions"]
        print(f"predictions: {int((p['holds'] == True).sum())} hold, {int((p['holds'] == False).sum())} do not, "      # noqa: E712
              f"{int(p['holds'].isna().sum())} not testable yet")
    print(f"tables in {out}")
    return T


def folder(ws: Workspace) -> Path:
    return ws.reports / "analysis" / "revision"
