#!/usr/bin/env python
"""Feed the flow its own output: sample deletions for clean targets, then for the result, and so on.

The inputs are the held-out targets of the error study (`runs/error-study/sources.npz` without its insertions),
so no letter is an insertion and every deletion removes a letter of a correct sequence.

    python scripts/loop_study.py model runs/lap-long --passes 1 --tag clean               # one pass, all targets
    python scripts/loop_study.py repo runs/lap-long --first 300 --passes 60               # the loop, repository's sampler
    python scripts/loop_study.py model runs/lap-long --first 200 --passes 40 --tag base   # the loop, deletions only
    python scripts/loop_study.py model runs/lap-long --first 200 --passes 40 --variant anchor2e-5
    python scripts/loop_study.py repo runs/lap-long --first 80 --passes 800 --steps 20 --tag repo-long
    python scripts/loop_study.py rates runs/lap-long --first 300                          # the three rates on clean input
    python scripts/loop_study.py reference posterior                                      # exact readings (CPU)
    python scripts/loop_study.py reference ideal --first 300 --passes 60                  # exact samplers (CPU)

Variants of `model` (the sampler is `editflows.errors.model_euler`, the analysis-side copy of `sample_euler` for
the delete operation; the repository's sampler is not changed):

    base          100 Euler steps, deletions only
    anchor<c>     letters whose first reading in this pass is below c are never deleted in this pass
    veto<c>       the standard sample, then the deletions of letters with first reading below c are undone
    oneshot<c>    one forward pass: delete where the first reading exceeds c, identical neighbours decided together
    steps<n>      n Euler steps (can be joined with `+`, e.g. anchor0.2+steps20)

`model` writes `runs/<run>/loop/<tag>.npz`: arrays flat over the letters of the first `--first` targets,
`death` (the pass in which the letter was deleted, -1 = never), `del_step` (the Euler step of that deletion),
`q0` (letters x passes: the model's first reading at the start of every pass, NaN once the letter is gone) and
`exposure` (letters x passes: the deletion probability summed over the Euler steps the letter was present; with
`--log-q` also `qlog`, letters x steps, for a single pass).
`repo` stores the sequence after every pass and, per letter, the position it had in the input of that pass
(-1 = inserted by the sampler, which may also substitute).

`reference` needs the grammar and no model, and writes `runs/error-study/loop-<what>.npz`:

    posterior     what a perfect model reads in every clean target: `q_count` (it knows that the coupling always
                  inserts at least round(0.0101 n) letters), `q_blind_<rho>` (every letter judged as an insertion
                  independently with probability rho), and the posterior of the number of insertions
    ideal         the loop with the exact sampler of `q_count`, in the format of `model`
    blind         the loop with the exact sampler for independent insertions at `--rho`
    paths         log-likelihood after d deletions, d = 0, 1, ...: the best subsequence, greedy (always the
                  deletion that gains most), and random deletions that break no rule
    cleanlooking  how often does a training source contain no forbidden window? (simulation of the coupling)
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from editflows.errors import Sources  # noqa: E402

STUDY = ROOT / "runs" / "error-study"


def targets(first: int) -> list[np.ndarray]:
    """The first `first` held-out targets (0 = all), as arrays of letter ids."""
    src = Sources.load(STUDY / "sources.npz")
    return [src.seq(i)[~src.mask(i)] for i in range(min(first or len(src), len(src)))]


def token_chunks(lengths: np.ndarray, max_tokens: int) -> list[np.ndarray]:
    """Sequences of similar length, at most `max_tokens` letters per chunk; empty sequences are left out."""
    out, current, total = [], [], 0
    for i in np.argsort(lengths, kind="stable"):
        if lengths[i] == 0:
            continue
        if current and total + lengths[i] > max_tokens:
            out.append(np.array(current))
            current, total = [], 0
        current.append(int(i))
        total += int(lengths[i])
    return out + ([np.array(current)] if current else [])


def parse_variant(name: str) -> dict:
    spec = {"anchor": None, "veto": None, "oneshot": None, "steps": 100}
    for part in name.split("+"):
        if part == "base":
            continue
        m = re.fullmatch(r"(anchor|veto|oneshot|steps)([0-9.]+(?:e-?[0-9]+)?)", part)
        if m is None:
            raise SystemExit(f"unknown variant part '{part}'")
        spec[m.group(1)] = int(m.group(2)) if m.group(1) == "steps" else float(m.group(2))
    return spec


def decide_together(seqs: list[np.ndarray], q: np.ndarray, threshold: float) -> np.ndarray:
    """Delete where q > threshold, a run of identical neighbours decided as one unit: its letters are
    interchangeable, so ceil(sum of q - threshold) of them go, those with the largest q first."""
    letters = np.concatenate(seqs)
    new = np.ones(len(letters), dtype=bool)
    new[1:] = letters[1:] != letters[:-1]
    new[np.cumsum([0] + [len(s) for s in seqs[:-1]])] = True
    run = np.cumsum(new) - 1
    k = np.ceil(np.bincount(run, weights=q) - threshold - 1e-9)
    order = np.lexsort((-q, run))
    rank = np.empty(len(q), dtype=np.int64)
    rank[order] = np.arange(len(q)) - np.flatnonzero(new)[run[order]]
    return rank < k[run]


def load(run: Path, gpu_fraction: float):
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from evaluate import load_model

    checkpoint = torch.load(run / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    config = OmegaConf.create(checkpoint["config"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(gpu_fraction)
    model = load_model(checkpoint, config, ema=True).to(device)
    from editflows import EditFlow

    bos = config.data.vocab_size - 1
    edit_flow = EditFlow(probability_path=instantiate(config.task.path), bos_token=bos,
                         low_discrepancy_sampling=config.task.low_discrepancy_sampling)
    return model, edit_flow, bos, device, int(checkpoint["epoch"])


def cmd_model(args):
    from editflows.errors import model_euler

    spec = parse_variant(args.variant)
    seqs0 = targets(args.first)
    model, edit_flow, bos, device, epoch = load(args.run, args.gpu_fraction)
    kappa = edit_flow.probability_path.kappa
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs0])])
    n = int(offsets[-1])
    death = np.full(n, -1, dtype=np.int16)
    del_step = np.full(n, -1, dtype=np.int16)
    q0 = np.full((n, args.passes), np.nan, dtype=np.float32)
    exposure = np.full((n, args.passes), np.nan, dtype=np.float32)
    alive = [np.arange(len(s)) for s in seqs0]  # positions of the letters still present, per target
    log_rows = []
    start = time.time()
    for p in range(args.passes):
        lengths = np.array([len(a) for a in alive])
        for chunk, ids in enumerate(token_chunks(lengths, args.max_tokens)):
            seqs = [seqs0[i][alive[i]] for i in ids]
            sizes = np.array([len(s) for s in seqs])
            # `model_euler` keys its random numbers by the position of a letter in its batch, so every chunk of
            # every pass gets its own stream (otherwise all chunks would share the rare draws)
            common = dict(device=device, n_steps=spec["steps"], seed=(args.seed * 1000 + p) * 1000 + chunk)
            threshold = spec["anchor"] if spec["anchor"] is not None else spec["veto"]
            steps = np.full(int(sizes.sum()), -1)
            exposed = np.full(len(steps), np.nan, dtype=np.float32)
            if spec["oneshot"] is not None or threshold is not None:
                first = model_euler(model, seqs, kappa, bos, end_step=1, **common)["q0"]
            if spec["oneshot"] is not None:
                steps = np.where(decide_together(seqs, first.astype(np.float64), spec["oneshot"]), 0, -1)
            else:  # with a threshold, only a sequence that holds a letter above it can change
                active = np.ones(len(seqs), dtype=bool)
                if threshold is not None:
                    active = np.add.reduceat(first >= threshold, np.cumsum(sizes) - sizes) > 0
                if active.any():
                    member = np.repeat(active, sizes)
                    keep = first[member] < spec["anchor"] if spec["anchor"] is not None else None
                    result = model_euler(model, [s for s, a in zip(seqs, active) if a], kappa, bos, keep=keep,
                                         log_q=args.log_q, **common)
                    if threshold is None:
                        first = result["q0"]
                    steps[member], exposed[member] = result["del_step"], result["exposure"]
                    if args.log_q:
                        log_rows.append((np.concatenate([offsets[i] + alive[i] for i, a in zip(ids, active) if a]), result["qlog"]))
                    if spec["veto"] is not None:
                        steps = np.where(first < spec["veto"], -1, steps)
            at = 0
            for i in ids:
                m = len(alive[i])
                where = offsets[i] + alive[i]
                gone = steps[at : at + m] >= 0
                q0[where, p] = first[at : at + m]
                exposure[where, p] = exposed[at : at + m]
                death[where[gone]] = p
                del_step[where[gone]] = steps[at : at + m][gone]
                alive[i] = alive[i][~gone]
                at += m
        left = sum(len(a) for a in alive)
        print(f"pass {p + 1}/{args.passes}: {left / n:.4f} of the letters left, {time.time() - start:.0f} s", flush=True)
    out = args.run / "loop"
    out.mkdir(exist_ok=True)
    tag = args.tag or args.variant
    extra = {}
    if args.log_q:  # the model's q for every letter at every Euler step of the (single) pass, NaN once it is gone
        extra["qlog"] = np.full((n, spec["steps"]), np.nan, dtype=np.float16)
        for where, values in log_rows:
            extra["qlog"][where] = values
    np.savez_compressed(out / f"{tag}.npz", first=len(seqs0), passes=args.passes, steps=spec["steps"], seed=args.seed,
                        variant=args.variant, epoch=epoch, offsets=offsets, death=death, del_step=del_step,
                        q0=q0, exposure=exposure, **extra)
    print(f"{args.run.name} {tag}: {len(seqs0)} targets, {args.passes} passes -> {out / f'{tag}.npz'}", flush=True)


def cmd_repo(args):
    """The loop with `EditFlow.sample_euler` itself, which may also insert and substitute letters."""
    import torch

    from editflows import DataBatch

    seqs = [torch.as_tensor(s) for s in targets(args.first)]
    model, edit_flow, bos, device, epoch = load(args.run, args.gpu_fraction)
    generator = torch.Generator(device).manual_seed(args.seed)
    saved = {"first": len(seqs), "passes": args.passes, "steps": args.steps, "seed": args.seed, "epoch": epoch}
    start = time.time()
    for p in range(args.passes):
        lengths = np.array([len(s) for s in seqs])
        came_from = [np.arange(len(s)) for s in seqs]
        for ids in token_chunks(lengths, args.max_tokens):
            x_0 = DataBatch.from_sequences([torch.cat([torch.tensor([bos]), seqs[i]]) for i in ids])
            x_0 = DataBatch(seq_lens=x_0.seq_lens, x=x_0.x.to(device), origin=torch.arange(len(x_0.x), device=device))
            x_hat = edit_flow.sample_euler(model, x_0=x_0, n_steps=args.steps, generator=generator)
            starts = np.cumsum([0] + list(x_0.seq_lens[:-1]))  # index of every BOS in the input batch
            for i, at, seq, origin in zip(ids, starts, torch.split(x_hat.x.cpu(), list(x_hat.seq_lens)),
                                          torch.split(x_hat.origin.cpu(), list(x_hat.seq_lens))):
                seqs[i] = seq[1:]
                origin = origin[1:].numpy()
                came_from[i] = np.where(origin < 0, -1, origin - at - 1)
        saved[f"letters{p}"] = np.concatenate([s.numpy() for s in seqs]).astype(np.int8)
        saved[f"origin{p}"] = np.concatenate(came_from).astype(np.int16)
        saved[f"offsets{p}"] = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
        print(f"pass {p + 1}/{args.passes}: {time.time() - start:.0f} s", flush=True)
    out = args.run / "loop"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{args.tag}.npz", **saved)
    print(f"{args.run.name} {args.tag}: {len(seqs)} targets, {args.passes} passes", flush=True)


def cmd_rates(args):
    """The model's insert, substitute and delete rates on clean targets, averaged per letter, at several times."""
    import torch

    from editflows import DataBatch

    seqs = targets(args.first)
    model, _, bos, device, epoch = load(args.run, args.gpu_fraction)
    times = np.array([0.0, 0.25, 0.5, 0.75, 0.99])
    mean_rate = np.zeros((3, len(times)))  # insert, substitute, delete: mean rate per letter
    share_at_floor = np.zeros((3, len(times)))  # share of letters whose rate is below 1.01 e^-10
    bos_share = np.zeros((2, len(times)))  # probability that the letter proposed for insert / substitute is BOS (no effect)
    n = sum(len(s) for s in seqs)
    with torch.inference_mode():
        for k, t in enumerate(times):
            for ids in token_chunks(np.array([len(s) for s in seqs]), args.max_tokens):
                x = DataBatch.from_sequences([torch.cat([torch.tensor([bos]), torch.as_tensor(seqs[i])]) for i in ids])
                x = DataBatch(seq_lens=x.seq_lens, x=x.x.to(device))
                rate = model(x, torch.full((x.batch_size,), float(t), device=device))
                letter = x.x != bos
                lam = rate.log_lambdas.float().exp()[:, letter]
                mean_rate[:, k] += lam.sum(1).cpu().numpy() / n
                share_at_floor[:, k] += (lam < 1.01 * np.exp(-10)).sum(1).cpu().numpy() / n
                bos_share[:, k] += torch.softmax(rate.Q_logits.float(), -1)[:, letter, bos].sum(1).cpu().numpy() / n
    out = args.run / "loop"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "rates.npz", first=len(seqs), epoch=epoch, times=times, mean_rate=mean_rate,
                        share_at_floor=share_at_floor, bos_share=bos_share)
    for name, row, floor in zip(("insert", "substitute", "delete"), mean_rate, share_at_floor):
        print(f"{name:>10}: mean rate per letter / e^-10 at t = {times.tolist()}: {np.round(row / np.exp(-10), 2).tolist()}; "
              f"share of letters at the floor: {np.round(floor, 3).tolist()}", flush=True)
    print("probability that the proposed letter is BOS (insert, substitute):", np.round(bos_share, 3).tolist(), flush=True)


def cmd_reference(args):
    from editflows import loop
    from make_synthetic_targets import transition_table

    P = transition_table(np.random.default_rng(0), 20, 5, 1.0)
    start = time.time()
    if args.what == "cleanlooking":
        from make_synthetic_targets import sample_sequence

        rng = np.random.default_rng(args.seed)
        n1 = rng.integers(100, 501, args.simulate)
        k = np.rint(n1 * (1 / rng.uniform(0.5, 0.99, args.simulate) - 1)).astype(np.int64)
        cumulative, clean = P.cumsum(-1), []
        for length, count in zip(n1[k <= 3], k[k <= 3]):  # with more insertions a clean look has probability < 1e-7
            target = sample_sequence(rng, cumulative, int(length))
            source = np.insert(target, np.sort(rng.integers(0, length + 1, count)), rng.integers(0, 20, count))
            if loop.score(source, P)["violations"] == 0:
                clean.append((length, count))
        clean = np.array(clean).reshape(-1, 2)
        np.savez_compressed(STUDY / "loop-cleanlooking.npz", simulated=args.simulate, tried=int((k <= 3).sum()),
                            target_length=clean[:, 0], insertions=clean[:, 1])
        print(f"{args.simulate:,} simulated sources: {len(clean)} without a forbidden window "
              f"(1 in {args.simulate / max(len(clean), 1):,.0f}); {time.time() - start:.0f} s", flush=True)
        return
    seqs0 = targets(args.first)
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs0])])
    n = int(offsets[-1])
    saved = {"first": len(seqs0), "offsets": offsets}
    if args.what == "posterior":
        import torch

        from editflows import exact

        q_count = np.zeros(n, dtype=np.float32)
        k_low = np.zeros(len(seqs0), dtype=np.int16)
        p_k = np.zeros((len(seqs0), 5), dtype=np.float32)  # P(K = k_low + 0 ... 4 | sequence)
        for i, seq in enumerate(seqs0):
            post = loop.count_posterior(seq, P)
            q_count[offsets[i] : offsets[i + 1]] = post["q"]
            k_low[i], p_k[i] = post["k_low"], post["p_k"][post["k_low"] :]
            if i % 500 == 499:
                print(f"{i + 1} targets, {time.time() - start:.0f} s", flush=True)
        saved.update(q_count=q_count, k_low=k_low, p_k=p_k)
        S, valid = exact.pad(seqs0, torch.device("cpu"))
        table = torch.tensor(P, dtype=torch.float64)
        for rho in (0.003, 0.01, 0.03):
            q = exact.posterior(S, valid, torch.full((len(seqs0),), rho, dtype=torch.float64), table).numpy()
            saved[f"q_blind_{rho}"] = np.concatenate([q[i, : len(s)] for i, s in enumerate(seqs0)]).astype(np.float32)
    elif args.what in ("ideal", "blind"):
        rng = np.random.default_rng(args.seed)
        death = np.full(n, -1, dtype=np.int16)
        alive = [np.arange(len(s)) for s in seqs0]
        if args.what == "blind":
            import torch

            from editflows import exact

            table = torch.tensor(P, dtype=torch.float64)
            generator = torch.Generator().manual_seed(args.seed)
        for p in range(args.passes):
            current = [seqs0[i][alive[i]] for i in range(len(seqs0))]
            if args.what == "ideal":
                masks = [loop.count_sample(s, P, rng) if len(s) > 2 else np.zeros(len(s), dtype=bool) for s in current]
            else:
                S, valid = exact.pad(current, torch.device("cpu"))
                rho = torch.full((len(current),), args.rho, dtype=torch.float64)
                drawn = exact.posterior_sample(S, valid, rho, table, generator=generator).numpy()
                masks = [drawn[i, : len(s)] for i, s in enumerate(current)]
            for i, mask in enumerate(masks):
                death[offsets[i] + alive[i][mask]] = p
                alive[i] = alive[i][~mask]
            if p % 10 == 9:
                print(f"pass {p + 1}/{args.passes}: {sum(map(len, alive)) / n:.4f} of the letters left, {time.time() - start:.0f} s", flush=True)
        saved.update(passes=args.passes, seed=args.seed, death=death, rho=args.rho)
    else:  # paths
        rng = np.random.default_rng(args.seed)
        depth = [int(args.share * len(s)) for s in seqs0]
        best, greedy, random = (np.full((len(seqs0), max(depth) + 1), np.nan) for _ in range(3))
        for i, seq in enumerate(seqs0):
            best[i, : depth[i] + 1] = loop.best_subsequences(seq, P, depth[i])
            for out, pick in ((greedy, lambda g: int(np.argmax(g))), (random, lambda g: int(rng.choice(np.flatnonzero(np.isfinite(g)))))):
                current, value = seq, loop.score(seq, P)["loglik"]
                out[i, 0] = value
                for d in range(1, depth[i] + 1):
                    gain = loop.removal_gain(current, P)
                    j = pick(gain)
                    current, value = np.delete(current, j), value + gain[j]
                    out[i, d] = value
            if i % 50 == 49:
                print(f"{i + 1} targets, {time.time() - start:.0f} s", flush=True)
        saved.update(best=best, greedy=greedy, random=random, depth=np.array(depth))
    name = args.what if args.what != "blind" else f"blind{args.rho:g}"
    np.savez_compressed(STUDY / f"loop-{name}.npz", **saved)
    print(f"reference {name}: {len(seqs0)} targets in {time.time() - start:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("model")
    m.add_argument("run", type=Path)
    m.add_argument("--variant", default="base")
    m.add_argument("--tag", default="")
    m.add_argument("--log-q", action="store_true", help="store the model's q at every Euler step (one pass only)")
    r = sub.add_parser("repo")
    r.add_argument("run", type=Path)
    r.add_argument("--steps", type=int, default=100)
    r.add_argument("--tag", default="repo")
    t = sub.add_parser("rates")
    t.add_argument("run", type=Path)
    for q in (m, r, t):
        q.add_argument("--first", type=int, default=0, help="number of targets (0 = all)")
        q.add_argument("--passes", type=int, default=1)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--max-tokens", type=int, default=30_000, help="letters per forward pass")
        q.add_argument("--gpu-fraction", type=float, default=0.45)
    e = sub.add_parser("reference")
    e.add_argument("what", choices=["posterior", "ideal", "blind", "paths", "cleanlooking"])
    e.add_argument("--first", type=int, default=0, help="number of targets (0 = all)")
    e.add_argument("--passes", type=int, default=60)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--rho", type=float, default=0.01, help="blind: the share of insertions the sampler assumes")
    e.add_argument("--share", type=float, default=0.5, help="paths: delete up to this share of every target")
    e.add_argument("--simulate", type=int, default=20_000_000, help="cleanlooking: number of simulated sources")
    args = p.parse_args()
    {"model": cmd_model, "repo": cmd_repo, "rates": cmd_rates, "reference": cmd_reference}[args.command](args)


if __name__ == "__main__":
    main()
