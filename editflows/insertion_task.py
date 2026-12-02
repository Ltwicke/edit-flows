"""The insertion flow: the source is the target with random letters deleted.

The mirror image of the extended coupling. The only edits that lead from the source $x_0$ to the target $x_1$ are
insertions of the deleted letters, and the alignment is known at construction time. Model, loss, path and sampler
are the ones of the deletion flow; only the coupling, the aligner and the evaluation differ.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from jaxtyping import Bool, Int
from torch import Tensor

from editflows import DataBatch, EditFlow
from editflows.deletion_task import DeletionTask
from editflows.errors import lcs_length

log = logging.getLogger(__name__)


@dataclass
class ShrunkTarget(DataBatch):
    """A target batch that remembers which of its tokens the source lacks."""

    missing: Bool[Tensor, "n"] | None = None


class ReverseCoupling:
    r"""Delete uniformly random letters of the target.

    For a target of $n_1$ letters the share that the source keeps, $g \sim U(g_\min, g_\max)$, is drawn per
    sequence and $D = \operatorname{round}(n_1 (1 - g))$ letters are deleted. A BOS token at the start is never
    deleted: the flow inserts *after* an existing token, so the BOS is what makes an insertion before the first
    letter possible.
    """

    def __init__(self, *, kept_fraction: tuple[float, float], bos_token: int | None = None):
        lo, hi = kept_fraction
        assert 0 < lo <= hi <= 1, "kept_fraction must be a range within (0, 1]"
        self.kept_fraction = (float(lo), float(hi))
        self.bos_token = bos_token

    def couple(self, x_0: DataBatch, x_1: DataBatch, *, generator: torch.Generator) -> tuple[DataBatch, ShrunkTarget]:
        """Build the source from `x_1`; `x_0` is ignored."""
        lo, hi = self.kept_fraction
        sources, masks = [], []
        for seq in x_1.split_sequences():
            has_bos = self.bos_token is not None and len(seq) > 0 and bool(seq[0] == self.bos_token)
            n_1 = len(seq) - has_bos

            g = lo + (hi - lo) * torch.rand((), generator=generator).item()
            d = round(n_1 * (1 - g))
            missing = torch.zeros(len(seq), dtype=torch.bool)
            missing[torch.randperm(n_1, generator=generator)[:d] + has_bos] = True
            sources.append(seq[~missing])
            masks.append(missing)

        source = DataBatch(seq_lens=tuple(len(s) for s in sources), x=torch.cat(sources))
        return source, ShrunkTarget(seq_lens=x_1.seq_lens, x=x_1.x, missing=torch.cat(masks))


class MissingAligner:
    r"""Alignment for sources built by `ReverseCoupling`: $z_1 = x_1$ and $z_0$ is $x_1$ with the deleted tokens
    blanked, so $\operatorname{rmblanks}(z_0) = x_0$."""

    def align(
        self, x_0: DataBatch, x_1: DataBatch
    ) -> tuple[Int[Tensor, "batch_size aug_seq_len"], Int[Tensor, "batch_size aug_seq_len"]]:
        assert isinstance(x_1, ShrunkTarget) and x_1.missing is not None, "MissingAligner needs the target of ReverseCoupling"
        z_1 = x_1.x.new_full((x_1.batch_size, max(x_1.seq_lens)), EditFlow.EPSILON_TOKEN)
        z_1[x_1.seq_idx, x_1.token_pos] = x_1.x
        z_0 = z_1.clone()
        z_0[x_1.seq_idx[x_1.missing], x_1.token_pos[x_1.missing]] = EditFlow.EPSILON_TOKEN
        return z_0, z_1


INSERTION_COUNTS = ("n_seq", "missing", "inserted", "gained", "deleted", "substituted", "exact", "abs_len_err")


def insertion_counts(source: Tensor, target: Tensor, output: Tensor, origin: Tensor) -> dict[str, int]:
    """Outcome of sampling one sequence (all without BOS). `origin` is the index in `source` of every output token,
    -1 for an inserted one. `gained` counts the inserted letters that are right: by how much the longest common
    subsequence with the target grew beyond the source, which needs no decision about *which* of several
    identical letters was the missing one."""
    kept = origin >= 0
    return {
        "n_seq": 1,
        "missing": len(target) - len(source),
        "inserted": int((~kept).sum()),
        "gained": max(lcs_length(output.tolist(), target.tolist()) - len(source), 0),
        "deleted": len(source) - int(kept.sum()),
        "substituted": int((output[kept] != source[origin[kept]]).sum()),
        "exact": int(len(output) == len(target) and bool(torch.equal(output, target))),
        "abs_len_err": abs(len(output) - len(target)),
    }


def insertion_rates(counts: dict[str, int]) -> dict[str, float]:
    """Precision = right letters among the inserted ones, recall = right letters among the missing ones."""
    n = max(counts["n_seq"], 1)
    precision = counts["gained"] / max(counts["inserted"], 1)
    recall = counts["gained"] / max(counts["missing"], 1)
    return {
        "ins_precision": precision,
        "ins_recall": recall,
        "ins_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "ins_per_missing": counts["inserted"] / max(counts["missing"], 1),
        "del_per_seq": counts["deleted"] / n,
        "sub_per_seq": counts["substituted"] / n,
        "exact_match": counts["exact"] / n,
        "len_err": counts["abs_len_err"] / n,
    }


class InsertionTask(DeletionTask):
    """Edit-flow training on the reverse coupling. Training step, optimizer and `init` are those of
    `DeletionTask`; every epoch `n_sample_seqs` held-out sources are sampled end to end and scored with
    `insertion_rates`. Results go to the loggers (`<stage>/ins_f1`, ...) and to `<run dir>/eval/`."""

    def _eval_epoch_start(self):
        self.trainer.datamodule.use_eval_generator()
        self._rank_counts = None

    def _eval_epoch_end(self, stage: str, dataset, generator: torch.Generator):
        self.trainer.datamodule.restore_train_generator()
        if self.trainer.sanity_checking:
            return
        self._report(stage, self._sampling_eval(dataset, generator))

    def _sampling_eval(self, dataset, generator: torch.Generator) -> dict[str, int]:
        config = self.eval_config
        n = min(config["n_sample_seqs"], len(dataset))
        batch_size = self.trainer.datamodule.eval_batch_size
        coupling_generator = torch.Generator().manual_seed(config.get("seed", 1234))

        counts = dict.fromkeys(INSERTION_COUNTS, 0)
        for start in range(0, n, batch_size):
            x_1 = DataBatch.from_sequences([dataset[i] for i in range(start, min(start + batch_size, n))])
            x_0, x_1, _, _ = self.create_aligned_pair(x_1, coupling_generator)
            source = DataBatch(
                seq_lens=x_0.seq_lens, x=x_0.x.to(self.device), origin=torch.arange(len(x_0.x), device=self.device)
            )
            x_hat = self.edit_flow.sample_euler(
                self.eval_model, x_0=source, n_steps=config["sample_steps"], generator=generator
            )
            first = torch.tensor([0, *x_0.seq_lens[:-1]]).cumsum(0)  # index of every BOS in the source batch
            outputs = zip(x_0.split_sequences(), x_1.split_sequences(), x_hat.split_sequences(),
                          torch.split(x_hat.origin.cpu(), list(x_hat.seq_lens)), first)
            for src, tgt, out, origin, at in outputs:
                # drop the BOS and count positions within the sequence
                one = insertion_counts(src[1:], tgt[1:], out[1:].cpu(), torch.where(origin[1:] < 0, -1, origin[1:] - at - 1))
                for name, value in one.items():
                    counts[name] += value
        return counts

    def _report(self, stage: str, counts: dict[str, int]):
        summary = insertion_rates(counts)
        for name, value in summary.items():
            self.log(f"{stage}/{name}", value, prog_bar=name in ("ins_precision", "ins_recall"))

        epoch, step = self.current_epoch, self.global_step
        out_dir = Path(self.trainer.default_root_dir) / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame([{"stage": stage, "epoch": epoch, "step": step, **counts, **summary}])
        csv_path = out_dir / "insertion_metrics.csv"
        if csv_path.is_file():
            old = pd.read_csv(csv_path)
            new = pd.concat([old[~((old["stage"] == stage) & (old["epoch"] >= epoch))], new], ignore_index=True)
        new.to_csv(csv_path, index=False)
        log.info(f"{stage} epoch {epoch} step {step}: " + ", ".join(f"{k}={v:.3f}" for k, v in summary.items()))
