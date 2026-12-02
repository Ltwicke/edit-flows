import torch

from editflows import DataBatch, EditFlow, TokenWiseMixturePath
from editflows.coupling import NullSource
from editflows.editflows import rm_blanks
from editflows.insertion_task import MissingAligner, ReverseCoupling, ShrunkTarget, insertion_counts, insertion_rates
from editflows.schedules import ExponentialKappaSchedule
from test_model import BOS, make_model

EPS = EditFlow.EPSILON_TOKEN


def targets(n_seqs=6, seed=0, lo=20, hi=60):
    g = torch.Generator().manual_seed(seed)
    seqs = []
    for _ in range(n_seqs):
        n = int(torch.randint(lo, hi, (), generator=g))
        seqs.append(torch.cat((torch.tensor([BOS]), torch.randint(0, 20, (n,), generator=g))))
    return DataBatch.from_sequences(seqs)


def couple(x_1, kept_fraction=(0.5, 0.99), seed=0):
    coupling = ReverseCoupling(kept_fraction=kept_fraction, bos_token=BOS)
    noise = NullSource(bos_token=BOS).sample(x_1.batch_size, generator=torch.Generator())
    return coupling.couple(noise, x_1, generator=torch.Generator().manual_seed(seed))


def test_source_is_the_target_without_the_missing_letters():
    x_1 = targets()
    x_0, shrunk = couple(x_1)
    assert isinstance(shrunk, ShrunkTarget) and torch.equal(shrunk.x, x_1.x)

    masks = torch.split(shrunk.missing, list(x_1.seq_lens))
    for src, missing, tgt in zip(x_0.split_sequences(), masks, x_1.split_sequences()):
        assert src[0] == BOS and not missing[0], "BOS stays first and is never deleted"
        assert torch.equal(src, tgt[~missing]), "the kept letters survive in order"
        n_1 = len(tgt) - 1
        assert round(n_1 * 0.01) <= int(missing.sum()) <= round(n_1 * 0.5)


def test_fixed_fraction_and_reproducibility():
    x_1 = targets()
    x_0, _ = couple(x_1, kept_fraction=(0.8, 0.8))
    for src, tgt in zip(x_0.split_sequences(), x_1.split_sequences()):
        n_1 = len(tgt) - 1
        assert len(src) == 1 + n_1 - round(n_1 * 0.2)

    again, _ = couple(x_1, kept_fraction=(0.8, 0.8))
    assert torch.equal(again.x, x_0.x)
    other, _ = couple(x_1, kept_fraction=(0.8, 0.8), seed=1)
    assert not torch.equal(other.x, x_0.x)

    whole, shrunk = couple(x_1, kept_fraction=(1.0, 1.0))
    assert torch.equal(whole.x, x_1.x) and not shrunk.missing.any()


def test_aligner_round_trip():
    x_1 = targets()
    x_0, shrunk = couple(x_1)
    z_0, z_1 = MissingAligner().align(x_0, shrunk)

    assert z_0.shape == z_1.shape == (x_1.batch_size, max(x_1.seq_lens))
    back_0, back_1 = rm_blanks(z_0), rm_blanks(z_1)
    assert back_0.seq_lens == x_0.seq_lens and torch.equal(back_0.x, x_0.x)
    assert back_1.seq_lens == x_1.seq_lens and torch.equal(back_1.x, x_1.x)
    # the only difference between the two is a blank in z_0 where a letter is missing: pure insertions
    differs = z_0 != z_1
    assert (z_0[differs] == EPS).all() and int(differs.sum()) == int(shrunk.missing.sum())
    assert (z_0[:, 0] == BOS).all(), "every blank has a token before it, so no insertion is dropped from the loss"


def test_loss_trains_the_insert_outputs():
    model = make_model()
    x_1 = targets(n_seqs=3, seed=1, lo=8, hi=20)
    x_0, shrunk = couple(x_1, kept_fraction=(0.5, 0.8))
    z_0, z_1 = MissingAligner().align(x_0, shrunk)

    g = torch.Generator().manual_seed(0)
    path = TokenWiseMixturePath(ExponentialKappaSchedule(rate=6.0, normalize=False))
    edit_flow = EditFlow(probability_path=path, bos_token=BOS)
    loss = edit_flow.bregman_divergence(model, z_0=z_0, z_1=z_1, generator=g)
    assert loss.shape == (x_1.batch_size,) and torch.isfinite(loss).all()
    loss.mean().backward()

    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    q_grad = model.head.Q_head[-1].weight.grad.unflatten(0, (2, -1))  # [insert, substitute] x vocabulary
    assert q_grad[0].abs().sum() > 0, "the letter distribution of insertions is trained"
    assert q_grad[1].abs().sum() == 0, "no substitution is ever needed"

    x_0.origin = torch.arange(len(x_0.x))
    x_hat = edit_flow.sample_euler(model, x_0=x_0, n_steps=5, generator=g)
    assert all(seq[0] == BOS for seq in x_hat.split_sequences())


def test_insertion_counts():
    target = torch.tensor([1, 2, 3, 4, 5, 6])
    source = torch.tensor([1, 3, 4, 6])  # 2 and 5 are missing
    # the sampler inserted 2 (right), 9 (wrong), dropped the 4 and changed the 6 into a 7
    output = torch.tensor([1, 2, 3, 9, 7])
    origin = torch.tensor([0, -1, 1, -1, 3])
    counts = insertion_counts(source, target, output, origin)
    assert counts == {"n_seq": 1, "missing": 2, "inserted": 2, "gained": 0, "deleted": 1, "substituted": 1,
                      "exact": 0, "abs_len_err": 1}

    perfect = insertion_counts(source, target, target, torch.tensor([0, -1, 1, 2, -1, 3]))
    assert perfect["gained"] == 2 and perfect["exact"] == 1 and perfect["deleted"] == 0
    rates = insertion_rates(perfect)
    assert rates["ins_precision"] == rates["ins_recall"] == rates["ins_f1"] == 1.0

    # a missing letter with an identical neighbour: either position is the same answer
    twin = insertion_counts(torch.tensor([1, 2, 3]), torch.tensor([1, 2, 2, 3]), torch.tensor([1, 2, 2, 3]),
                            torch.tensor([0, -1, 1, 2]))
    assert twin["gained"] == 1 and twin["exact"] == 1
