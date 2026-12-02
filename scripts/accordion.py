#!/usr/bin/env python
"""The accordion study: an insertion flow (ECEF) enlarges real targets, deletion flows train on the result.

Every command takes a run directory and works on the data set of that run (`data.path` of its config), so the
same commands serve any data set. Outputs go to `runs/<run>/accordion/`.

    # the insertion flow
    python scripts/accordion.py natural runs/ecef-wide                  # unforced: real targets and shrunk targets
    python scripts/accordion.py profile runs/ecef-wide                  # its rates on real targets over the time t
    python scripts/accordion.py expand runs/ecef-wide --tag wide        # the corpus: every target enlarged twice
    python scripts/accordion.py expand runs/ecef-light --tag boltz --temperature 2 --epsilon 0.05

    # a deletion flow trained on such a corpus (python train.py experiment=accordion-laptop ...)
    python scripts/accordion.py score runs/acc-wide --noise uniform     # sampled on fresh uniform insertions
    python scripts/accordion.py score runs/acc-wide --noise runs/ecef-wide/accordion/wide.npz --tag wide
    python scripts/accordion.py loop runs/acc-wide                      # looped on real targets

`expand` writes `<tag>.npz` (`editflows.accordion.Expansions`): for all targets of the train, validation and test
split `--copies` enlargements, the amount of each drawn from `--original-fraction` as the deletion coupling
draws it. `natural` writes `natural.npz`: source, output and the origin of every output letter (-1 = inserted)
for real test targets (`clean_*`) and for test targets shrunk by the run's own coupling (`shrunk_*`). `profile`
writes `profile.npz`: mean rates per letter over t, and for t = 0 the insert rate after every token and the
letter distribution. `score` writes `score-<tag>.npz`: the sources, which letters are insertions, which the
repository's sampler deleted, the first reading of every letter (deletion rate / hazard at t = 0) and the
insert / substitute events per sequence. `loop` writes `loop.npz`: the sequence after every pass, the position
every letter had in the input of that pass (-1 = inserted) and the first reading of every input letter.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from loop_study import load, token_chunks  # noqa: E402


def setup(args):
    """The run's model and the test targets of its data set."""
    from omegaconf import OmegaConf

    from editflows.accordion import dataset_splits

    os.chdir(ROOT)  # data paths in the config are relative to the repository
    config = OmegaConf.load(args.run / "config.yaml")
    data = dataset_splits(config)
    model, edit_flow, bos, device, epoch = load(args.run, args.gpu_fraction)
    (args.run / "accordion").mkdir(exist_ok=True)
    return config, data, model, edit_flow, bos, device, epoch


def flat(seqs) -> dict[str, np.ndarray]:
    """Sequences of letters as one array plus offsets."""
    return {"letters": np.concatenate([np.asarray(s) for s in seqs]).astype(np.int8),
            "offsets": np.concatenate([[0], np.cumsum([len(s) for s in seqs])])}


def sample(edit_flow, model, seqs, bos, device, steps, generator, max_tokens):
    """One pass of the repository's sampler over `seqs` (letters without BOS). Returns the outputs and, per output
    letter, its position in the input (-1 = inserted by the sampler)."""
    import torch

    from editflows import DataBatch

    seqs = [torch.as_tensor(np.asarray(s), dtype=torch.int32) for s in seqs]
    out, came_from = list(seqs), [np.arange(len(s)) for s in seqs]
    for ids in token_chunks(np.array([len(s) for s in seqs]), max_tokens):
        x_0 = DataBatch.from_sequences([torch.cat([torch.tensor([bos], dtype=torch.int32), seqs[i]]) for i in ids])
        x_0 = DataBatch(seq_lens=x_0.seq_lens, x=x_0.x.to(device), origin=torch.arange(len(x_0.x), device=device))
        x_hat = edit_flow.sample_euler(model, x_0=x_0, n_steps=steps, generator=generator)
        starts = np.cumsum([0] + list(x_0.seq_lens[:-1]))  # index of every BOS in the input batch
        for i, at, seq, origin in zip(ids, starts, torch.split(x_hat.x.cpu(), list(x_hat.seq_lens)),
                                      torch.split(x_hat.origin.cpu(), list(x_hat.seq_lens))):
            origin = origin[1:].numpy()
            out[i], came_from[i] = seq[1:], np.where(origin < 0, -1, origin - at - 1)
    return [s.numpy() for s in out], came_from


def read(model, seqs, bos, device, t, max_tokens):
    """One forward pass at time t: the log-rates [3, tokens] and letter logits [2, tokens, letters] of every token
    (the BOS of every sequence included, so sequence i owns len(seqs[i]) + 1 tokens), in the order of `seqs`."""
    import torch

    from editflows import DataBatch

    rates, logits = [None] * len(seqs), [None] * len(seqs)
    with torch.inference_mode():
        for ids in token_chunks(np.array([len(s) for s in seqs]), max_tokens):
            x = DataBatch.from_sequences([np.concatenate(([bos], np.asarray(seqs[i]))) for i in ids])
            x = DataBatch(seq_lens=x.seq_lens, x=x.x.to(device))
            rate = model(x, torch.full((x.batch_size,), float(t), device=device))
            parts = zip(torch.split(rate.log_lambdas.float().cpu(), list(x.seq_lens), dim=1),
                        torch.split(rate.Q_logits.float()[:, :, :bos].cpu(), list(x.seq_lens), dim=1))
            for i, (r, q) in zip(ids, parts):
                rates[i], logits[i] = r.numpy(), q.numpy()
    empty = [i for i, s in enumerate(seqs) if len(s) == 0]  # token_chunks leaves empty sequences out
    for i in empty:
        rates[i], logits[i] = np.full((3, 1), -np.inf, dtype=np.float32), np.zeros((2, 1, bos), dtype=np.float32)
    return rates, logits


def first_reading(model, edit_flow, seqs, bos, device, max_tokens) -> np.ndarray:
    """P(letter is an insertion) as the deletion flow reads it at t = 0: deletion rate / hazard, per letter."""
    import torch

    hazard = float(edit_flow.probability_path.kappa.loss_coefficient(torch.tensor(0.0)))
    rates, _ = read(model, seqs, bos, device, 0.0, max_tokens)
    return np.concatenate([np.minimum(np.exp(r[2, 1:]) / hazard, 1.0) for r in rates]).astype(np.float32)


def cmd_expand(args):
    from editflows.accordion import Expansions, expand

    config, data, model, edit_flow, bos, device, epoch = setup(args)
    targets, split = [], []
    for code, name in enumerate(("train", "val", "test")):
        part = data[name][: args.first or None]
        targets += part
        split += [code] * len(part)
    lengths = np.array([len(t) for t in targets])
    letters, born = [[None] * args.copies for _ in targets], [[None] * args.copies for _ in targets]
    start = time.time()
    for copy in range(args.copies):
        chunks = token_chunks(lengths, args.max_tokens // 2)  # an enlargement at most doubles the length
        for c, ids in enumerate(chunks):
            seqs, rounds = expand(
                model, [targets[i] for i in ids], edit_flow.probability_path.kappa, bos, device=device,
                original_fraction=tuple(args.original_fraction), per_round=args.per_round, spacing=args.spacing,
                temperature=args.temperature, epsilon=args.epsilon, seed=(args.seed * 100 + copy) * 100_003 + c,
            )
            for i, s, r in zip(ids, seqs, rounds):
                letters[i][copy], born[i][copy] = s, r
            if c % 100 == 0:
                print(f"copy {copy + 1}/{args.copies}, chunk {c}/{len(chunks)}: {time.time() - start:.0f} s", flush=True)
    everything = flat([s for group in letters for s in group])
    meta = {"run": args.run.name, "epoch": epoch, "data": str(config.data.path), "copies": args.copies,
            "original_fraction": list(args.original_fraction), "per_round": args.per_round, "spacing": args.spacing,
            "temperature": args.temperature, "epsilon": args.epsilon, "seed": args.seed}
    corpus = Expansions(everything["letters"], np.concatenate([r for group in born for r in group]).astype(np.int16),
                        everything["offsets"], np.repeat(np.arange(len(targets)), args.copies).astype(np.int32),
                        np.repeat(split, args.copies).astype(np.int8), meta)
    corpus.save(args.run / "accordion" / f"{args.tag}.npz")
    grown = (np.diff(corpus.offsets) / np.repeat(lengths, args.copies)).mean()
    print(f"{args.run.name} {args.tag}: {len(targets)} targets x {args.copies}, mean length x {grown:.3f}, "
          f"{time.time() - start:.0f} s", flush=True)


def cmd_natural(args):
    """What the insertion flow does unforced, with the repository's sampler."""
    import torch
    from hydra.utils import instantiate

    from editflows import DataBatch

    config, data, model, edit_flow, bos, device, epoch = setup(args)
    targets = data["test"][: args.first]
    generator = torch.Generator(device).manual_seed(args.seed)
    saved = {"first": len(targets), "steps": args.steps, "epoch": epoch}

    cases = {"clean": targets}
    x_1 = DataBatch.from_sequences([np.concatenate(([bos], t)) for t in targets])
    x_0, _ = instantiate(config.task.coupling).couple(None, x_1, generator=torch.Generator().manual_seed(args.seed))
    cases["shrunk"] = [s[1:].numpy() for s in x_0.split_sequences()]
    for name, sources in cases.items():
        outputs, came_from = sample(edit_flow, model, sources, bos, device, args.steps, generator, args.max_tokens)
        for key, value in flat(sources).items():
            saved[f"{name}_source_{key}"] = value
        for key, value in flat(outputs).items():
            saved[f"{name}_output_{key}"] = value
        saved[f"{name}_origin"] = np.concatenate(came_from).astype(np.int16)
        added = sum(int((c < 0).sum()) for c in came_from)
        print(f"{name}: {added / sum(len(s) for s in sources):.4%} letters inserted per source letter", flush=True)
    for key, value in flat(targets).items():
        saved[f"target_{key}"] = value
    np.savez_compressed(args.run / "accordion" / "natural.npz", **saved)


def cmd_profile(args):
    """The three rates of a flow on real targets over t, and its reading of every gap at t = 0."""
    config, data, model, edit_flow, bos, device, epoch = setup(args)
    targets = data["test"][: args.first]
    times = np.array([0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.99])
    n = sum(len(t) for t in targets)
    mean_rate, at_floor = np.zeros((3, len(times))), np.zeros((3, len(times)))
    for k, t in enumerate(times):
        rates, logits = read(model, targets, bos, device, t, args.max_tokens)
        lam = np.exp(np.concatenate(rates, axis=1))
        mean_rate[:, k] = lam.sum(1) / n            # insert: the BOS gap counts, so this is per letter of the sequence
        at_floor[:, k] = (lam < 1.01 * np.exp(-10)).mean(1)
        if k == 0:
            first = {"log_rate_ins": np.concatenate([r[0] for r in rates]).astype(np.float32),
                     "q_ins": np.concatenate([np.exp(q[0] - np.logaddexp.reduce(q[0], axis=-1, keepdims=True)) for q in logits]).astype(np.float16)}
    np.savez_compressed(args.run / "accordion" / "profile.npz", first=len(targets), epoch=epoch, times=times,
                        mean_rate=mean_rate, share_at_floor=at_floor, **first,
                        **{f"target_{k}": v for k, v in flat(targets).items()})
    for name, row in zip(("insert", "substitute", "delete"), mean_rate):
        print(f"{name:>10}: events per letter and unit time at t = {times.tolist()}: {np.round(row, 5).tolist()}", flush=True)


def test_sources(args, config, data, bos):
    """Sources for the first test targets: fresh uniform insertions, or the first stored enlargement of a corpus."""
    import torch

    from editflows import DataBatch
    from editflows.accordion import Expansions
    from editflows.coupling import ExtendedCoupling

    targets = data["test"][: args.first]
    if args.noise == "uniform":
        coupling = ExtendedCoupling(original_fraction=tuple(config.task.coupling.original_fraction), n_letters=bos, bos_token=bos)
        x_1 = DataBatch.from_sequences([np.concatenate(([bos], t)) for t in targets])
        x_0, _ = coupling.couple(None, x_1, generator=torch.Generator().manual_seed(args.seed))
        masks = torch.split(x_0.inserted, list(x_0.seq_lens))
        return [s[1:].numpy() for s in x_0.split_sequences()], [m[1:].numpy() for m in masks]
    corpus = Expansions.load(Path(args.noise))
    rows = np.flatnonzero(corpus.split == 2)
    rows = rows[np.unique(corpus.target[rows], return_index=True)[1]][: len(targets)]  # the first copy of every test target
    sources, masks = [corpus.seq(i) for i in rows], [corpus.inserted(i) for i in rows]
    assert all(np.array_equal(s[~m], t) for s, m, t in zip(sources, masks, targets)), "the corpus belongs to another data set"
    return sources, masks


def cmd_score(args):
    """A deletion flow on sources of a chosen noise, sampled with the repository's sampler."""
    import torch

    config, data, model, edit_flow, bos, device, epoch = setup(args)
    sources, masks = test_sources(args, config, data, bos)
    q0 = first_reading(model, edit_flow, sources, bos, device, args.max_tokens)
    generator = torch.Generator(device).manual_seed(args.seed)
    outputs, came_from = sample(edit_flow, model, sources, bos, device, args.steps, generator, args.max_tokens)
    deleted, substituted = [], []
    for src, out, origin in zip(sources, outputs, came_from):
        gone = np.ones(len(src), dtype=bool)
        gone[origin[origin >= 0]] = False
        deleted.append(gone)
        substituted.append(int((out[origin >= 0] != src[origin[origin >= 0]]).sum()))
    tag = args.tag or args.noise
    np.savez_compressed(args.run / "accordion" / f"score-{tag}.npz", first=len(sources), steps=args.steps, epoch=epoch,
                        noise=args.noise, **flat(sources), inserted=np.concatenate(masks), deleted=np.concatenate(deleted),
                        q0=q0, ins_events=np.array([int((c < 0).sum()) for c in came_from]), sub_events=np.array(substituted))
    ins, gone = np.concatenate(masks), np.concatenate(deleted)
    tp = (ins & gone).sum()
    print(f"{args.run.name} on {tag}: precision {tp / max(gone.sum(), 1):.3f}, recall {tp / max(ins.sum(), 1):.3f}", flush=True)


def cmd_loop(args):
    """A deletion flow fed its own output, starting from real targets."""
    import torch

    config, data, model, edit_flow, bos, device, epoch = setup(args)
    seqs = [np.asarray(t) for t in data["test"][: args.first]]
    generator = torch.Generator(device).manual_seed(args.seed)
    saved = {"first": len(seqs), "passes": args.passes, "steps": args.steps, "epoch": epoch}
    for key, value in flat(seqs).items():
        saved[f"start_{key}"] = value
    start = time.time()
    for p in range(args.passes):
        saved[f"q{p}"] = first_reading(model, edit_flow, seqs, bos, device, args.max_tokens)
        seqs, came_from = sample(edit_flow, model, seqs, bos, device, args.steps, generator, args.max_tokens)
        for key, value in flat(seqs).items():
            saved[f"{key}{p}"] = value
        saved[f"origin{p}"] = np.concatenate(came_from).astype(np.int16)
        print(f"pass {p + 1}/{args.passes}: mean length {np.mean([len(s) for s in seqs]):.1f}, {time.time() - start:.0f} s", flush=True)
    np.savez_compressed(args.run / "accordion" / f"{args.tag}.npz", **saved)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    commands = {"expand": cmd_expand, "natural": cmd_natural, "profile": cmd_profile, "score": cmd_score, "loop": cmd_loop}
    for name, function in commands.items():
        s = sub.add_parser(name)
        s.set_defaults(function=function)
        s.add_argument("run", type=Path)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--max-tokens", type=int, default=30000)
        s.add_argument("--gpu-fraction", type=float, default=0.45)
        s.add_argument("--first", type=int, default={"expand": 0, "natural": 300, "profile": 300, "score": 500, "loop": 200}[name],
                       help="number of targets (expand: per split, 0 = all)")
        if name in ("natural", "score", "loop"):
            s.add_argument("--steps", type=int, default=100, help="Euler steps")
        if name == "expand":
            s.add_argument("--tag", required=True)
            s.add_argument("--copies", type=int, default=2, help="enlargements per target")
            s.add_argument("--original-fraction", type=float, nargs=2, default=[0.5, 0.99], metavar=("MIN", "MAX"))
            s.add_argument("--per-round", type=float, default=0.05, help="a round inserts at most this share of the target length")
            s.add_argument("--spacing", type=int, default=5, help="insertions of one round are more than this many letters apart")
            s.add_argument("--temperature", type=float, default=1.0, help="of the inserted letter")
            s.add_argument("--epsilon", type=float, default=0.0, help="chance that the inserted letter is drawn uniformly")
        if name == "score":
            s.add_argument("--noise", default="uniform", help="'uniform' or the path of a corpus written by expand")
            s.add_argument("--tag")
        if name == "loop":
            s.add_argument("--passes", type=int, default=15)
            s.add_argument("--tag", default="loop")
    args = p.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
