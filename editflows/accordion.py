"""The accordion: an insertion flow enlarges real targets, and the deletion flow learns to shrink them again.

`expand` is the forced sampler of the insertion flow, `Expansions` the corpus of enlarged sequences it produces
and `StoredCoupling` the coupling that hands that corpus to the deletion task in place of fresh random
insertions. `empirical_table` estimates the order-2 table of a data set, so the analyses need no knowledge of
how the data were generated. The repository's sampler is not involved: `expand` reads the insert outputs of the
model and applies the insertions itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from editflows import DataBatch
from editflows.coupling import CoupledBatch


def insertions_per_round(k: int, n: int, per_round: float) -> np.ndarray:
    """How many of the `k` insertions every round makes: at most the share `per_round` of the target length `n`
    (at least one letter), spread evenly. Small `k` therefore take a single round."""
    cap = max(1, int(per_round * n))
    rounds = max(1, -(-k // cap))
    return np.diff(k * np.arange(rounds + 1) // rounds)


def spaced_top(keys: np.ndarray, m: int, spacing: int) -> np.ndarray:
    """Positions of the `m` largest keys among those more than `spacing` apart, in ascending order."""
    picked, blocked = [], np.zeros(len(keys), dtype=bool)
    for j in np.argsort(-keys, kind="stable"):
        if len(picked) == m:
            break
        if not blocked[j]:
            picked.append(j)
            blocked[max(0, j - spacing) : j + spacing + 1] = True
    return np.sort(np.array(picked, dtype=np.int64))


@torch.inference_mode()
def expand(
    model,
    targets: list[np.ndarray],
    kappa,
    bos_token: int,
    *,
    device,
    original_fraction: tuple[float, float] = (0.5, 0.99),
    per_round: float = 0.05,
    spacing: int = 5,
    temperature: float = 1.0,
    epsilon: float = 0.0,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    r"""Enlarge every target (letters without BOS) with the insertion flow `model`.

    The amount is drawn as `ExtendedCoupling` draws it: $f \sim U(f_\min, f_\max)$ and
    $K = \operatorname{round}(n (1/f - 1))$ insertions. They are made in rounds (`insertions_per_round`). A round
    is one forward pass: every token gets the rate of an insertion after it and the distribution of the letter.
    Tokens are drawn without replacement with probability proportional to that rate, more than `spacing` apart,
    so the number of insertions is forced and the places are the flow's own choice. The letter is drawn from the
    flow's distribution at `temperature`, and with probability `epsilon` uniformly from all letters. Round r of
    R is read at the time t with kappa(t) = r / R, where the path has made that share of its insertions.

    Returns the enlarged sequences and, per letter, the round that inserted it (0 for an original letter). The
    random numbers depend on the batch, so give every batch its own `seed`.
    """
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device).manual_seed(seed)
    n_letters = bos_token
    lo, hi = original_fraction
    seqs = [np.asarray(t, dtype=np.int64) for t in targets]
    born = [np.zeros(len(t), dtype=np.int16) for t in targets]
    plans = [insertions_per_round(round(len(t) * (1 / rng.uniform(lo, hi) - 1)), len(t), per_round) for t in seqs]
    grid = torch.linspace(0, 1, 2001, dtype=torch.float64)
    kappa_grid = kappa(grid).numpy()

    for r in range(max(len(p) for p in plans)):
        active = [i for i, p in enumerate(plans) if r < len(p) and p[r] > 0]
        if not active:
            continue
        x = DataBatch.from_sequences([np.concatenate(([bos_token], seqs[i])) for i in active])
        x = DataBatch(seq_lens=x.seq_lens, x=x.x.to(device))
        t = np.interp([r / len(plans[i]) for i in active], kappa_grid, grid.numpy())
        rate = model(x, torch.tensor(t, dtype=torch.float32, device=device))

        # Gumbel top-m: m draws without replacement with probability proportional to the insert rate
        u = torch.rand(len(x.x), generator=generator, device=device).clamp(1e-20, 1 - 1e-7)
        keys = (rate.log_lambda_ins.float() - torch.log(-torch.log(u))).cpu().numpy()
        first = np.cumsum([0, *x.seq_lens[:-1]])
        picks = [at + spaced_top(keys[at : at + n], int(plans[i][r]), spacing) for i, at, n in zip(active, first, x.seq_lens)]

        flat = torch.as_tensor(np.concatenate(picks), device=device)
        logits = rate.Q_ins_logits.float()[flat, :n_letters] / temperature  # the BOS is never inserted
        letters = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)[:, 0]
        if epsilon > 0:
            random = torch.rand(len(flat), generator=generator, device=device) < epsilon
            uniform = torch.randint(0, n_letters, (len(flat),), generator=generator, device=device)
            letters = torch.where(random, uniform, letters)
        letters = np.split(letters.cpu().numpy(), np.cumsum([len(p) for p in picks])[:-1])

        for i, at, where, new in zip(active, first, picks, letters):
            # token j of the batch row is the BOS (j = 0) or letter j - 1: "after token j" is "before letter j"
            seqs[i] = np.insert(seqs[i], where - at, new)
            born[i] = np.insert(born[i], where - at, r + 1)
    return seqs, born


@dataclass
class Expansions:
    """Enlarged sequences, one after the other and without BOS. `born` is 0 for an original letter and r for a
    letter inserted in round r. `target` numbers the target an enlargement belongs to and `split` says where that
    target lives (0 train, 1 validation, 2 test). `meta` records how the corpus was made."""

    letters: np.ndarray
    born: np.ndarray
    offsets: np.ndarray
    target: np.ndarray
    split: np.ndarray
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def seq(self, i: int) -> np.ndarray:
        return self.letters[self.offsets[i] : self.offsets[i + 1]]

    def inserted(self, i: int) -> np.ndarray:
        return self.born[self.offsets[i] : self.offsets[i + 1]] > 0

    def save(self, path: Path):
        np.savez_compressed(path, letters=self.letters, born=self.born, offsets=self.offsets, target=self.target,
                            split=self.split, meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: Path) -> Expansions:
        z = np.load(path)
        return cls(z["letters"], z["born"], z["offsets"], z["target"], z["split"], json.loads(z["meta"].item()))


class StoredCoupling:
    """Sources from a corpus of enlargements instead of fresh random insertions: for every target of the batch one
    of its stored enlargements is drawn. The result has the form of `ExtendedCoupling`'s, so the known aligner,
    the deletion task and its metrics apply unchanged. `original_fraction` is not used to build anything: it is
    checked against the range the corpus was made with."""

    def __init__(self, *, path: str, bos_token: int, original_fraction: tuple[float, float] | None = None):
        self.corpus = Expansions.load(Path(path))
        self.bos_token = bos_token
        made_with = self.corpus.meta.get("original_fraction")
        assert original_fraction is None or made_with is None or list(original_fraction) == list(made_with), (
            f"the corpus {path} was made with original_fraction {made_with}, the task asks for {list(original_fraction)}"
        )
        self.rows: dict[bytes, list[int]] = {}
        for i in range(len(self.corpus)):
            self.rows.setdefault(self.corpus.seq(i)[~self.corpus.inserted(i)].tobytes(), []).append(i)

    def couple(self, x_0: DataBatch, x_1: DataBatch, *, generator: torch.Generator) -> tuple[CoupledBatch, DataBatch]:
        """Look the targets of `x_1` up in the corpus; `x_0` is ignored."""
        seqs, masks = [], []
        for seq in x_1.split_sequences():
            assert seq[0] == self.bos_token, "targets start with the BOS"
            rows = self.rows.get(seq[1:].numpy().astype(self.corpus.letters.dtype).tobytes())
            if rows is None:
                raise KeyError("a target of this batch has no enlargement in the corpus")
            i = rows[int(torch.randint(len(rows), (), generator=generator))]
            seqs.append(torch.cat((seq[:1], torch.as_tensor(self.corpus.seq(i), dtype=seq.dtype))))
            masks.append(torch.cat((torch.zeros(1, dtype=torch.bool), torch.as_tensor(self.corpus.inserted(i)))))
        source = CoupledBatch(seq_lens=tuple(len(s) for s in seqs), x=torch.cat(seqs), inserted=torch.cat(masks))
        return source, x_1


def empirical_table(seqs: list[np.ndarray], n_letters: int) -> np.ndarray:
    """The order-2 table estimated from sequences: P[a, b, c] is the share of c among the letters that follow
    a, b, and 0 where c never follows them (a forbidden window)."""
    windows = [(s[:-2] * n_letters + s[1:-1]) * n_letters + s[2:] for s in (np.asarray(s, dtype=np.int64) for s in seqs)]
    counts = np.bincount(np.concatenate(windows), minlength=n_letters**3).reshape((n_letters,) * 3).astype(float)
    total = counts.sum(-1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)


def dataset_splits(config) -> dict[str, list[np.ndarray]]:
    """The sequences of a run's data set (letters without BOS) by split, exactly as the training saw them."""
    from hydra.utils import instantiate

    dm = instantiate(config.data, seed_sequence=np.random.SeedSequence(0))
    dm.prepare_data()
    dm.setup("fit")
    dm.setup("test")
    parts = (("train", dm.train_data), ("val", dm.val_data), ("test", dm.test_data))
    return {name: [data[i][1:].numpy().astype(np.int8) for i in range(len(data))] for name, data in parts}
