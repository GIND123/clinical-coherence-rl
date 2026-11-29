"""Amendment 7: correctness-gated coherence (docs/amendment_7.md)."""
import numpy as np
import pytest

from ccrl.reward.coherence import (PatientGroup, RewardConfig, advantages, correctness_gate, team_credit,
                                   team_credit_bruteforce)

K = 12
RC = dict(tau_I=0.788, delta_S=0.234, m0=0.459)


def _onehot(i, k=K, eps=0.0):
    v = np.full(k, eps)
    v[i] = 1.0
    return list(v / v.sum())


def _rand_group(rng, k=K, p_invalid=0.1, sharp=0.3):
    def d():
        if rng.random() < p_invalid:
            return None
        return list(rng.dirichlet(np.ones(k) * sharp))
    return PatientGroup([d() for _ in range(4)], [d() for _ in range(4)], [d() for _ in range(2)],
                        gold=int(rng.integers(k)), added_loglik=rng.normal(0, 2, k), K=k)


@pytest.mark.parametrize("mode", ["batch", "rollout"])
def test_gated_team_credit_equals_full_recomputation(mode):
    rng = np.random.default_rng(7)
    groups = [_rand_group(rng) for _ in range(7)] + [_rand_group(rng, k=K - 1)]
    cfg = RewardConfig(**RC, sensitivity=mode, coh_gate="correct")
    fast, _, _ = team_credit(groups, cfg, K)
    slow = team_credit_bruteforce(groups, cfg, K)
    assert max(np.abs(a - b).max() for a, b in zip(fast, slow)) < 1e-10


def test_gate_only_removes_coherence_of_wrong_rollouts():
    rng = np.random.default_rng(8)
    groups = [_rand_group(rng, p_invalid=0.0) for _ in range(6)]
    _, plain, _ = team_credit(groups, RewardConfig(**RC), K)
    _, gated, _ = team_credit(groups, RewardConfig(**RC, coh_gate="correct"), K)
    for g, p, q in zip(groups, plain, gated):
        Q = np.stack([np.asarray(r) / np.sum(r) for r in g.q_x + g.q_xp + g.q_xm])
        ok = Q.argmax(1) == g.gold
        assert np.allclose(q.coh[ok], p.coh[ok]) and np.all(q.coh[~ok] == 0)
        assert np.allclose(q.acc, p.acc) and np.allclose(q.fid, p.fid)


def _dissenter_batch():
    """Patient 0: one correct rollout on x against three wrong ones, and a wrong partner rendering
    (the untrained model's situation on two thirds of DDXPlus). Patients 1-7 answer correctly and
    consistently, each with a different diagnosis, and hedge on the reduced-evidence rendering, so
    both batch gates are open and saturated, as in the stage A runs (M >= m0 and G_S = 1 on 98% of
    steps): the comparison isolates the coherence term itself."""
    W, C = 0, 1
    x = [_onehot(C)] + [_onehot(W) for _ in range(3)]
    groups = [PatientGroup(x, [_onehot(W) for _ in range(4)], [_onehot(W, eps=0.02) for _ in range(2)],
                           gold=C, K=K)]
    for p in range(1, 8):
        d = (p + 1) % K
        hedge = list(0.5 * np.asarray(_onehot(d)) + 0.5 * np.asarray(_onehot((d + 5) % K)))
        groups.append(PatientGroup([_onehot(d) for _ in range(4)], [_onehot(d) for _ in range(4)],
                                   [hedge, hedge], gold=d, K=K))
    return groups


def _dissenter_gap(**kw):
    """Credit of the correct rollout minus that of a wrong-majority rollout, the sign of the correct
    rollout's advantage (None if the group carries no signal), and the batch gates."""
    D, res, M = team_credit(_dissenter_batch(), RewardConfig(**RC, gamma=0.0, **kw), K)
    a = advantages(D[0], True, 1e-6, (4, 4, 2))
    return D[0][0] - D[0][1], (None if a is None else float(np.sign(a[0]))), M, res[0].terms["gate_S"]


def test_additive_coherence_pushes_away_from_a_correct_minority():
    """The seed-0 failure in miniature: with beta = alpha the correct rollout loses its own
    invariance and lowers its partners', so its credit falls below the wrong majority's and its
    advantage is negative: training moves the policy away from the right answer."""
    d, a, M, gs = _dissenter_gap(alpha=1.0, beta=1.0)
    assert M > RC["m0"] and gs == 1.0        # gates open: this is not the hedging failure
    assert d < 0 and a == -1


@pytest.mark.parametrize("kw", [dict(beta=0.25), dict(beta=1.0, coh_gate="correct")])
def test_amendment_7_arms_reward_the_correct_minority(kw):
    d, a, _, gs = _dissenter_gap(alpha=1.0, **kw)
    assert gs == 1.0 and d > 0 and a == 1


def test_break_even_coherence_weight_is_about_half():
    """The beta at which the correct rollout's credit equals the majority's (reported in
    docs/amendment_7.md): below it accuracy can be learnt against a wrong majority."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _dissenter_gap(alpha=1.0, beta=mid)[0] > 0 else (lo, mid)
    assert 0.4 < lo < 0.6


def test_gate_needs_the_label():
    with pytest.raises(ValueError):
        correctness_gate(np.eye(3), None, RewardConfig(coh_gate="correct"))
    assert correctness_gate(np.eye(3), None, RewardConfig()).tolist() == [1.0, 1.0, 1.0]


def test_amendment_7_configs():
    from ccrl.train.grpo import load_config, reward_config
    g = reward_config(load_config("config/train/ccr_gated.yaml"))
    b = reward_config(load_config("config/train/ccr_b025.yaml"))
    m = reward_config(load_config("config/train/ccr_acc_fid.yaml"))
    assert g.coh_gate == "correct" and m.coh_gate == "none" and b.coh_gate == "none"
    assert (g.alpha, g.beta, g.gamma) == (m.alpha, m.beta, m.gamma) == (1.0, 1.0, 0.5)
    assert (b.alpha, b.beta, b.gamma) == (1.0, 0.25, 0.5)
    for r in (g, b):
        assert (r.tau_I, r.delta_S, r.m0, r.acc_mode) == (m.tau_I, m.delta_S, m.m0, m.acc_mode)


def test_amendment_9_beta_sweep_configs():
    """beta 0.5 and 0.75 (docs/amendment_9.md): only beta differs from the registered method."""
    from ccrl.train.grpo import load_config, reward_config
    m_cfg = load_config("config/train/ccr_acc_fid.yaml")
    m = reward_config(m_cfg)
    for name, beta in (("ccr_b050", 0.5), ("ccr_b075", 0.75)):
        c = load_config(f"config/train/{name}.yaml")
        r = reward_config(c)
        assert (r.alpha, r.beta, r.gamma, r.coh_gate) == (1.0, beta, 0.5, "none")
        assert (r.tau_I, r.delta_S, r.m0, r.acc_mode, r.sensitivity) == (m.tau_I, m.delta_S, m.m0, m.acc_mode,
                                                                          m.sensitivity)
        rest = lambda d: {k: v for k, v in d.items() if k not in ("reward", "name")}
        assert rest(c) == rest(m_cfg)
