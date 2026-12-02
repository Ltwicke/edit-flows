"""The accordion: the forced sampler of the insertion flow, its corpus, and the coupling that reads it."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from editflows import DataBatch
from editflows.accordion import Expansions, StoredCoupling, empirical_table, expand, insertions_per_round, spaced_top
from editflows.coupling import KnownAligner
from editflows.editflows import LogRate, rm_blanks
from editflows.schedules import ExponentialKappaSchedule

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_synthetic_targets import sample_sequence, transition_table  # noqa: E402

BOS = 20
KAPPA = ExponentialKappaSchedule(rate=6.0, normalize=False)


class Dummy:
    """A flow that wants to insert after even tokens only (the BOS is even) and always proposes the letter 7."""

    def __call__(self, x, t):
        n = len(x.x)
        log_lambdas = torch.full((3, n), -10.0)
        log_lambdas[0] = torch.where(x.x % 2 == 0, 5.0, -10.0)
        q = torch.zeros(2, n, BOS + 1)
        q[0, :, 7] = 40.0
        return LogRate(log_lambdas=log_lambdas, Q_logits=q)


def targets(n_seqs=40, seed=0, lo=40, hi=120):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 20, rng.integers(lo, hi)) for _ in range(n_seqs)]


def test_insertions_per_round():
    assert insertions_per_round(0, 100, 0.05).tolist() == [0]
    assert insertions_per_round(3, 100, 0.05).tolist() == [3], "a small enlargement takes one round"
    assert insertions_per_round(5, 100, 0.05).tolist() == [5]
    assert insertions_per_round(6, 100, 0.05).tolist() == [3, 3]
    doubling = insertions_per_round(100, 100, 0.05)
    assert len(doubling) == 20 and doubling.sum() == 100 and doubling.max() == 5
    assert insertions_per_round(4, 10, 0.05).tolist() == [1, 1, 1, 1], "at least one letter per round"


def test_spaced_top():
    keys = np.array([9.0, 8.0, 7.0, 0.0, 0.0, 0.0, 0.0, 6.0, 5.0, 0.0])
    assert spaced_top(keys, 2, 5).tolist() == [0, 7], "1 and 2 are too close to 0"
    assert spaced_top(keys, 3, 0).tolist() == [0, 1, 2]


def test_expand_bookkeeping():
    tgts = targets()
    seqs, born = expand(Dummy(), tgts, KAPPA, BOS, device="cpu", seed=3)

    rng = np.random.default_rng(3)  # the amounts are drawn first, one per target
    for tgt, seq, b in zip(tgts, seqs, born):
        k = round(len(tgt) * (1 / rng.uniform(0.5, 0.99) - 1))
        assert np.array_equal(seq[b == 0], tgt), "the originals are untouched and in order"
        assert int((b > 0).sum()) == k, "exactly the drawn number of insertions"
        plan = insertions_per_round(k, len(tgt), 0.05)
        assert np.bincount(b, minlength=len(plan) + 1)[1:].tolist() == plan.tolist()
        assert (seq[b > 0] == 7).all(), "the letter comes from the flow's distribution"
        if len(plan) == 1:  # nothing was inserted later, so the left neighbour is the token the flow chose
            left = np.concatenate(([BOS], seq))[np.flatnonzero(b > 0)]
            assert (left % 2 == 0).all(), "insertions land where the insert rate is high"
            assert (np.diff(np.flatnonzero(b > 0)) > 5).all(), "insertions of one round are spaced"

    again, _ = expand(Dummy(), tgts, KAPPA, BOS, device="cpu", seed=3)
    assert all(np.array_equal(a, s) for a, s in zip(again, seqs))


def test_expand_letter_noise():
    tgts = targets(n_seqs=10)
    seqs, born = expand(Dummy(), tgts, KAPPA, BOS, device="cpu", seed=0, epsilon=1.0)
    inserted = np.concatenate([s[b > 0] for s, b in zip(seqs, born)])
    assert len(np.unique(inserted)) > 10 and inserted.max() < BOS, "epsilon = 1 draws every letter uniformly"


def test_amounts_follow_the_fraction_range():
    tgts = [np.zeros(200, dtype=np.int64)] * 400
    seqs, _ = expand(Dummy(), tgts, KAPPA, BOS, device="cpu", seed=1)
    fraction = 200 / np.array([len(s) for s in seqs])
    assert fraction.min() >= 0.5 - 1e-9 and fraction.max() <= 200 / 202 + 1e-9  # round(200 * 0.0101) = 2 insertions
    assert abs(fraction.mean() - 0.745) < 0.03, "f is uniform between 0.5 and 0.99, as in ExtendedCoupling"


def corpus_of(tgts, copies=2) -> Expansions:
    letters, born = [], []
    for i, tgt in enumerate(tgts):
        for copy in range(copies):
            seqs, rounds = expand(Dummy(), [tgt], KAPPA, BOS, device="cpu", seed=10 * i + copy)
            letters.append(seqs[0])
            born.append(rounds[0])
    return Expansions(
        np.concatenate(letters).astype(np.int8), np.concatenate(born).astype(np.int16),
        np.concatenate([[0], np.cumsum([len(s) for s in letters])]), np.repeat(np.arange(len(tgts)), copies).astype(np.int32),
        np.zeros(len(letters), dtype=np.int8), {"original_fraction": [0.5, 0.99]},
    )


def test_stored_coupling(tmp_path):
    tgts = targets(n_seqs=6)
    corpus_of(tgts).save(tmp_path / "corpus.npz")
    corpus = Expansions.load(tmp_path / "corpus.npz")
    assert len(corpus) == 12 and corpus.meta["original_fraction"] == [0.5, 0.99]

    coupling = StoredCoupling(path=str(tmp_path / "corpus.npz"), bos_token=BOS, original_fraction=(0.5, 0.99))
    x_1 = DataBatch.from_sequences([np.concatenate(([BOS], t)) for t in tgts])
    seen = set()
    generator = torch.Generator().manual_seed(0)
    for _ in range(8):
        x_0, out = coupling.couple(None, x_1, generator=generator)
        assert out is x_1
        for i, (src, ins, tgt) in enumerate(zip(x_0.split_sequences(), torch.split(x_0.inserted, list(x_0.seq_lens)), x_1.split_sequences())):
            assert src[0] == BOS and not ins[0]
            assert torch.equal(src[~ins], tgt), "the source is the target plus the stored insertions"
            stored = [j for j in (2 * i, 2 * i + 1) if np.array_equal(corpus.seq(j), src[1:].numpy())]
            assert stored and np.array_equal(corpus.inserted(stored[0]), ins[1:].numpy())
            seen.add(stored[0])
    assert len(seen) == 12, "both enlargements of every target are used"

    z_0, z_1 = KnownAligner().align(x_0, x_1)
    assert torch.equal(rm_blanks(z_0).x, x_0.x) and torch.equal(rm_blanks(z_1).x, x_1.x)

    with pytest.raises(AssertionError):
        StoredCoupling(path=str(tmp_path / "corpus.npz"), bos_token=BOS, original_fraction=(0.4, 0.9))
    stranger = DataBatch.from_sequences([np.concatenate(([BOS], np.arange(15)))])
    with pytest.raises(KeyError):
        coupling.couple(None, stranger, generator=generator)


def test_empirical_table():
    P = transition_table(np.random.default_rng(1), 4, 2, 1.0)  # 2 of 4 letters allowed after every pair
    rng = np.random.default_rng(0)
    seqs = [sample_sequence(rng, P.cumsum(-1), 400) for _ in range(300)]
    estimate = empirical_table(seqs, 4)
    assert np.array_equal(estimate > 0, P > 0), "the forbidden windows are exactly those never seen"
    assert np.abs(estimate - P).max() < 0.1 and np.abs(estimate - P).mean() < 0.01  # rare contexts are noisier
    assert np.allclose(estimate.sum(-1), 1)
