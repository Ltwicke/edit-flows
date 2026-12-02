"""The instruments of the loop study: likelihood of a removal, the best subsequences, the posterior with an
unknown number of insertions (checked against brute force on small cases)."""

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from editflows import loop

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_synthetic_targets import sample_sequence, transition_table  # noqa: E402

P20 = transition_table(np.random.default_rng(0), 20, 5, 1.0)
P4 = transition_table(np.random.default_rng(1), 4, 2, 1.0)  # a small grammar: 2 of 4 letters allowed per context


def chain(y, P) -> float:
    """Probability of the target y: two free letters, then the transitions."""
    n = P.shape[0]
    out = (1 / n) ** min(len(y), 2)
    for i in range(2, len(y)):
        out *= P[y[i - 2], y[i - 1], y[i]]
    return out


def brute_force(seq, P, k):
    """Sum over all masks with exactly k insertions of P_chain(y) n^-k prod 1 / c_g!, and the mass per position."""
    n = P.shape[0]
    total, per_position = 0.0, np.zeros(len(seq))
    for mask in itertools.combinations(range(len(seq)), k):
        inserted = np.zeros(len(seq), dtype=bool)
        inserted[list(mask)] = True
        weight = chain(seq[~inserted], P) * n ** (-k)
        run = 0
        for flag in list(inserted) + [False]:  # the lengths of the runs of insertions are the counts per gap
            if flag:
                run += 1
            else:
                weight /= math.factorial(run)
                run = 0
        total += weight
        per_position[inserted] += weight
    return total, per_position


def test_score_and_rank():
    seq = sample_sequence(np.random.default_rng(0), P20.cumsum(-1), 30)
    s = loop.score(seq, P20)
    assert s["length"] == 30 and s["violations"] == 0
    assert np.isclose(s["loglik"], np.log(P20[seq[:-2], seq[1:-1], seq[2:]]).sum())
    rank = loop.letter_rank(seq, P20)
    assert rank[:2].tolist() == [0, 0] and rank[2:].min() >= 1 and rank[2:].max() <= 5
    i = 7
    assert rank[i] == 1 + (P20[seq[i - 2], seq[i - 1]] > P20[seq[i - 2], seq[i - 1], seq[i]]).sum()


def test_removal_gain_is_the_difference_of_the_scores():
    seq = sample_sequence(np.random.default_rng(3), P20.cumsum(-1), 40)
    gain = loop.removal_gain(seq, P20)
    before = loop.score(seq, P20)["loglik"]
    for i in range(len(seq)):
        after = loop.score(np.delete(seq, i), P20)
        if after["violations"]:
            assert gain[i] == -np.inf
        else:
            assert np.isclose(gain[i], after["loglik"] - before)
    assert gain[0] >= 0 and gain[-1] >= 0  # the ends can always go: one factor below 1 disappears


def test_best_subsequences_against_brute_force():
    seq = sample_sequence(np.random.default_rng(5), P20.cumsum(-1), 12)
    best = loop.best_subsequences(seq, P20, 6)
    for d in range(7):
        scores = [loop.score(np.delete(seq, list(gone)), P20) for gone in itertools.combinations(range(12), d)]
        valid = [s["loglik"] for s in scores if s["violations"] == 0]
        assert np.isclose(best[d], max(valid)) if valid else best[d] == -np.inf
    assert np.isclose(best[0], loop.score(seq, P20)["loglik"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_count_forward_and_marginals_against_brute_force(seed):
    rng = np.random.default_rng(seed)
    seq = sample_sequence(rng, P4.cumsum(-1), 7)
    seq = np.insert(seq, [2, 2, 5], rng.integers(0, 4, 3))  # three inserted letters, two of them in one gap
    M, J = 3, 3
    F0, F1, FA, scale = loop._count_forward(seq, P4, M, J)
    log_z = loop._log_z(F0, F1, FA, scale)
    marg = loop._count_backward(seq, P4, F0, F1, FA, scale, log_z)
    for k in range(M + 1):
        total, per_position = brute_force(seq, P4, k)
        if total == 0:
            assert log_z[k] == -np.inf
        else:
            assert np.isclose(np.exp(log_z[k]), total, rtol=1e-9)
            assert np.allclose(marg[k], per_position / total, atol=1e-9)
            assert np.isclose(marg[k].sum(), k)


def test_count_draw_follows_the_posterior():
    rng = np.random.default_rng(4)
    seq = sample_sequence(rng, P4.cumsum(-1), 8)
    seq = np.insert(seq, [3, 6], rng.integers(0, 4, 2))
    k = 2
    F0, F1, FA, scale = loop._count_forward(seq, P4, 3, 3)
    total, per_position = brute_force(seq, P4, k)
    draws = np.array([loop._count_draw(seq, P4, k, F0, F1, FA, rng.random(len(seq) + 1)) for _ in range(4000)])
    assert (draws.sum(1) == k).all()
    assert np.abs(draws.mean(0) - per_position / total).max() < 0.03


def test_count_prior_is_the_distribution_of_the_coupling():
    rng = np.random.default_rng(0)
    n1 = 300
    f = rng.uniform(0.5, 0.99, 200_000)
    k = np.array([round(n1 * (1 / v - 1)) for v in f])
    assert k.min() == 3  # no source of a 300-letter target has fewer than three insertions
    for value in (3, 4, 10):
        prior = loop.count_prior(n1 + value, value)[value] / 0.49  # P(K = value | n_1 = 300)
        assert abs(prior - (k == value).mean()) < 0.001
    assert loop.count_prior(n1 + 2, 2).sum() == 0  # two insertions never happen for this length


def test_a_perfectly_informed_model_finds_insertions_in_a_clean_sequence():
    seq = sample_sequence(np.random.default_rng(7), P20.cumsum(-1), 300)
    post = loop.count_posterior(seq, P20)
    assert post["k_low"] == 3 and post["expected_k"] >= 3
    assert np.isclose(post["q"].sum(), post["expected_k"])
    gain = loop.removal_gain(seq, P20)
    assert post["q"][np.isneginf(gain)].max() < post["q"].max()  # the likely insertions are letters that can go
    mask = loop.count_sample(seq, P20, np.random.default_rng(0))
    assert mask.sum() >= 3 and loop.score(seq[~mask], P20)["violations"] == 0


def test_deletion_events_and_trajectory():
    gone = np.zeros(20, dtype=bool)
    gone[[2, 3, 6, 12, 19]] = True  # 2, 3 and 6 are two kept letters apart at most; 12 and 19 stand alone
    assert [e.tolist() for e in loop.deletion_events(gone)] == [[2, 3, 6], [12], [19]]
    assert loop.deletion_events(np.zeros(5, dtype=bool)) == []
    seq = sample_sequence(np.random.default_rng(9), P20.cumsum(-1), 30)
    death = np.full(30, -1)
    death[[0, 29]] = [0, 1]  # the first letter goes in pass 0, the last one in pass 1: both can always go
    path = loop.trajectory(seq, death, P20, passes=3)
    assert path["length"].tolist() == [30, 29, 28, 28] and path["violations"].tolist() == [0, 0, 0, 0]
    assert np.isclose(path["loglik"][2], loop.score(seq[1:-1], P20)["loglik"]) and path["loglik"][2] > path["loglik"][0]
