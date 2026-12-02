# Training search log

A running record of the search for a training recipe under which the unchanged edit flow learns the deletion
task. One row per run: hypothesis → what was changed → numbers → decision. The conclusions are collected in
[`TRAINING.md`](TRAINING.md).

## Rules

- Target data and `ExtendedCoupling` untouched; `task.coupling.original_fraction=[0.5,0.99]` in every run.
- The edit flow is not edited: `EncoderWithEditHead` + `EditFlowHead`, the loss `bregman_divergence`, the sampler.
- Levers: the κ schedule, weight initialisation, optimizer settings, training order, precision, encoder pretraining.

## Protocol

Every run is `train.py experiment=deletion-laptop name=<run> from_ckpt=none
task.coupling.original_fraction=[0.5,0.99] trainer.max_epochs=<E> +trainer.limit_val_batches=12` plus the
overrides listed per run, followed by `scripts/eval_grammar.py runs/<run>` (it scores `last.ckpt`, the best
epoch by `val/del_f1`). Screening runs: 8 epochs (6 248 steps, 200 000 sequences), learning rate constant after
the warm-up (`task.lr_scheduler.end_lr=<lr>`), seed 13, two runs at a time on the GPU.

## References for f in [0.5, 0.99]

| | value |
|---|---|
| share of inserted tokens on the evaluation's 128 sources (`del_chance`) | 0.301 |
| `rank_p_at_k` of a random ranking | 0.349 (validation split), 0.372 (the 128 sources) |
| exact Bayes model: ranking AUROC at t = 0 / `rank_p_at_k` | 0.994 / 0.930 |
| exact Bayes model: sampled precision / recall / F1 (each token deleted with its posterior) | 0.910 / 0.916 / 0.913 |
| exact Bayes model: rule probe | 400 / 400 rules, median AUROC 1.000 |

Loss values depend on the schedule; `eval_grammar.py` reports the time-only optimum and the Bayes loss for the
schedule of each run and the share of that distance the model covered.

## Starting point

| run | steps | distance covered | AUROC x_t | rules ≥ 0.9 | sampled P / R / F1 |
|---|---|---|---|---|---|
| `lap-lr1e-3` (cubic, default init, lr 1e-3, clip 1.0), epoch 53 | 42 174 | 0.5 % | 0.534 | 2 / 400 | 0.33 / 0.34 / 0.33 |

## Stage 1 — reproduce and attribute: schedule × head initialisation

Question: does the in-memory result hold in `train.py`, and which of the two changes is necessary?
"prior" = `task.init.head_log_rates=[-9.95,-9.95,-1.1]` (insert and substitute at the floor, delete at the
average context-free rate 0.33). All arms: lr 3e-4, warm-up 300 steps.

| run | changed vs. the baseline | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 | sampled P / R / F1 | gradient norm median / max, clip | note |
|---|---|---|---|---|---|---|---|
| `s1-base` | nothing (cubic, default init, clip 1.0) | 20.7 % | 0.722 / 0.674 | 5 | 0.41 / 0.49 / 0.44 | 428 / 7.7e7, clipped 100 % | learns, slowly: the default lr 3e-4 does not wipe the encoder the way lr 1e-3 did |
| `s1-exp6-prior` | κ = 1 − e^(−6t), head at the prior, clip 500 | **63.0 %** | 0.962 / 0.854 | 117 | 0.53 / 0.74 / 0.62 | 460 / 1.7e4, clipped 46 % | still rising by 0.05 F1 per epoch at the end; no spikes |
| `s1-cubic-prior` | head at the prior, clip 500 (schedule stays cubic) | 32.3 % | 0.787 / 0.743 | 5 | 0.44 / 0.53 / 0.48 | 585 / 1.3e4, clipped 58 % | the initialisation alone helps a little |
| `s1-linear-prior` | κ = t, head at the prior, clip 500 | 55.4 % | 0.908 / 0.831 | 54 | 0.50 / 0.70 / 0.58 | 402 / 7.4e3, clipped 32 % | most of the gain comes from leaving the cubic schedule |
| `s1-exp6-prior-clip1` | as `s1-exp6-prior` but the configured clip 1.0 | 54.6 % | 0.946 / 0.827 | 61 | 0.49 / 0.72 / 0.59 | 499 / 1.4e4, clipped 100 % | clipping every step costs about 8 points |
| `s1-exp6-default` | κ = 1 − e^(−6t), **default** head init, clip 500 | **75.4 %** | 0.979 / 0.901 | 116 | **0.61 / 0.81 / 0.69** | 341 / 1.6e5, clipped 25 % | best arm: the schedule alone, without the prior-matched start |

**Reading (single seeds, to be confirmed):** the schedule is the lever (cubic → linear → constant hazard). The
prior-matched head start is not needed and looks harmful under the constant-hazard schedule (63 % vs 75 %); under
the cubic schedule its apparent gain (21 % → 32 %) is confounded with the clip value, which changed in the same
arm. The large first gradient of the default start (norm 1.6e5) does no visible damage at lr 3e-4: the warm-up
absorbs it and the encoder read-out stays at 1.00. New incumbent: `s1-exp6-default`.

Missing for a clean table and queued: cubic and linear with the default start at clip 500, second seeds of both
constant-hazard arms.

## Seed noise and learning rate

| run | changed vs. `s1-exp6-default` | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 | sampled P / R / F1 | gradient norm median / max, clip | note |
|---|---|---|---|---|---|---|---|
| `s1-exp6-default-seed14` | seed 14 | 75.0 % | 0.981 / 0.901 | 117 | 0.63 / 0.77 / 0.69 | 344 / 7.9e5, clipped 23 % | seed noise ≈ ±0.5 points: two seeds give 75.4 % and 75.0 %, 116 and 117 rules, F1 0.694 and 0.692 |
| `s4-lr1e-3` | lr 1e-3 (constant after 300 warm-up steps) | 15.0 % | 0.741 / 0.665 | 2 | 0.37 / 0.46 / 0.41 | 644 / 2.0e7, clipped 61 % | stalls for six epochs; encoder read-out: own letter 1.00, letter before 0.16. The learning rate is a second cause of the failed run, independent of the schedule |

Loss and gradient traces of the two learning rates (same schedule, default start, clip 500), median per epoch:

| epoch | lr 3e-4: train loss | gradient norm max | encoder share | lr 1e-3: train loss | gradient norm max | encoder share |
|---|---|---|---|---|---|---|
| 0 | 167 | 1.6e5 | 0.02 | 168 | 1.6e5 | 0.01 |
| 2 | 140 | 1.4e3 | 0.28 | 150 | 7.8e5 | 0.01 |
| 4 | 77 | 1.3e3 | 0.51 | 148 | 8.7e4 | 0.04 |
| 7 | −8 | 2.1e3 | 0.41 | 133 | 2.3e5 | 0.08 |

At lr 1e-3 every epoch contains gradient spikes of 1e5–2e7 (rates of single sequences jumping to the cap e^10,
the spikes of `lap-lr1e-3`), and the encoder's share of the gradient stays below 8 %: the head and time pathway
are unstable at that rate, and the encoder never receives a usable signal.

| run | changed vs. `s1-exp6-default` | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 | sampled P / R / F1 | gradient norm median / max, clip | note |
|---|---|---|---|---|---|---|---|
| `s1-exp6-prior-seed14` | head at the prior, seed 14 | 66.6 % | 0.969 / 0.862 | 123 | 0.54 / 0.76 / 0.63 | 453 / 3.4e4, clipped 43 % | prior start: 63.0 % and 66.6 %; default start: 75.4 % and 75.0 %. The default start is better by about 10 points on both seeds |

**Continuation of `s1-exp6-default` at constant lr 3e-4** (sampled P / R / F1, `rank_p_at_k`, length error):
epoch 8: 0.61 / 0.81 / 0.69, 0.73, 41 · epoch 12: 0.72 / 0.84 / 0.78, 0.81, 21 · epoch 16: 0.77 / 0.86 / 0.81, 0.84, 15.
Precision catches up with recall and the over-deletion shrinks; still +0.01 F1 per epoch.


**Checks on the long run (read-only).**

- *No overfitting.* Training loss (raw model, fresh noise, mean per epoch) and validation loss (EMA model, held-out
  targets) fall together: epoch 8 −20.6 / −30.8, epoch 12 −40.6 / −49.8, epoch 18 −55.9 / −59.6. The validation
  loss is the lower one at every epoch (it is taken at the end of the epoch), so regularisation is not what is
  missing. References under this schedule: time-only 151.0, Bayes −77.4, so epoch 18 has covered 92 % of the
  distance while the sampled F1 is 0.83 of 0.91: the last tenth of the loss holds much of the ranking quality.
- *EMA horizon.* `task.ema` ramps its decay as 1 − (step − 1000)^(−2/3): about 300 steps at step 6 000, 700 at
  20 000, 1 300 at 50 000, i.e. 0.4–1.7 epochs. The evaluated (EMA) model therefore lags the raw model by less
  than an epoch in the screening runs; the EMA is not what makes the arms look slow.
- *Time sampling.* The time `t` is drawn inside `EditFlow.bregman_divergence`, and training already uses the
  upstream option `task.low_discrepancy_sampling: yes`: the batch's time points are an evenly spaced grid with
  a random offset (as in variational diffusion models), so every batch covers the whole path. Importance
  sampling of `t` would mean editing the loss code and is outside the rules; the constant-hazard schedule
  already does what it would do, since with it every sample has the same loss weight.

## Long run, pretrained encoder, schedule family (first part)

| run | changed vs. `s1-exp6-default` | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 | gradient norm median / max, clip | note |
|---|---|---|---|---|---|---|---|
| `s1-exp6-default`, continued | 24 epochs instead of 8 (constant lr 3e-4) | 93.6 % | 0.996 / 0.973 | 361 (399) | 0.81 / 0.88 / 0.84 | 225 / 1.6e5, clipped 8 % | F1 per epoch 0.69 (8), 0.79 (12), 0.82 (16), 0.835 (20), 0.840 (23): flattening, +0.002 per epoch at the end |
| `s6-ft-full` | encoder from masked-letter pretraining (`enc-mlm`, 8 epochs), trained along | 91.0 % | 0.995 / 0.959 | 341 (399) | 0.78 / 0.83 / 0.81 | 410 / 1.0e5, clipped 40 % | F1 0.69 after the first flow epoch, where the from-scratch run needs 8 |
| `s6-ft-frozen` | same encoder, frozen (only the head learns) | 70.2 % | 0.979 / 0.868 | 116 (338) | 0.58 / 0.68 / 0.63 | 883 / 1.0e5, clipped 74 % | plateau from epoch 5 (F1 0.626 → 0.629); the encoder read-out is perfect (1.00 / 1.00) but the head cannot turn it into rates |
| `s2-linear-default` | κ = t | 58.9 % | 0.916 / 0.840 | 54 (261) | 0.52 / 0.72 / 0.60 | 403 / 1.9e5, clipped 34 % | linear is behind the constant hazard with either head start (prior: 55 % vs 63 %; default: 59 % vs 75 %) |
| `s2-exp3n` | κ = (1 − e^(−3t)) / (1 − e^(−3)) | 72.4 % | 0.970 / 0.888 | 177 (357) | 0.59 / 0.80 / 0.68 | 402 / 1.7e5, clipped 36 % | close to c = 6: more rules above 0.9, slightly lower F1 and AUROC |

**Pretraining buys time in the flow stage, not sequences.** F1 of `s6-ft-full` after n flow epochs against the
from-scratch run after 8 + n − 1 epochs:

| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| pretrained encoder, n flow epochs | 0.694 | 0.738 | 0.760 | 0.776 | 0.781 | 0.794 | 0.802 | 0.806 |
| from scratch, epoch index 8 + n − 1 | 0.728 | 0.750 | 0.764 | 0.778 | 0.791 | 0.798 | 0.802 | 0.814 |

The two curves coincide: counted in sequences seen (pretraining included), the edit-flow loss teaches the grammar
as fast as masked-letter prediction does. With an encoder that already exists (the project's later setting) the
flow training starts about 7 epochs ahead, but the encoder has to be trained along: frozen, it stops at F1 0.63.

**Decision.** The schedule stays c = 6 pending `s2-exp6n` and `s2-exp10`. The open question is the late phase:
at constant lr 3e-4 the from-scratch run flattens at F1 0.84 (Bayes 0.91) although 39 rules are still below 0.9.
Next: forks of that run at epoch 22 (`task.init.checkpoint`, fresh optimizer) with lower and higher constant
learning rates, a cosine tail, and four times the sequences per step.

## Schedule family (second part)

Same budget and settings as `s1-exp6-default` (default head start, lr 3e-4, clip 500); only the schedule differs.

| run | schedule | hazard over t | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 |
|---|---|---|---|---|---|---|
| `s1-exp6-default` / `-seed14` | 1 − e^(−6t) | 6, flat | 75.4 % / 75.0 % | 0.979 / 0.901 | 116 (349) / 117 (337) | 0.61 / 0.81 / 0.69 |
| `s2-exp3n` | normalised, c = 3 | 3.2 → 5 (t = 0.7) → 157 at the end | 72.4 % | 0.970 / 0.888 | 177 (357) | 0.59 / 0.80 / 0.68 |
| `s2-exp6n` | normalised, c = 6 | 6 → 7 (t = 0.7) → 15 at the end | 68.5 % | 0.972 / 0.877 | 79 (308) | 0.59 / 0.77 / 0.66 |
| `s2-linear-default` | κ = t | 1 → 3.3 (t = 0.7) → 1000 | 58.9 % | 0.916 / 0.840 | 54 (261) | 0.52 / 0.72 / 0.60 |
| `s2-exp10` | 1 − e^(−10t) | 10, flat | 42.9 % | 0.909 / 0.796 | 36 (230) | 0.47 / 0.65 / 0.55 |
| `s1-base` | cubic (clip 1.0) | 0 → ∞ | 20.7 % | 0.722 / 0.674 | 5 (84) | 0.41 / 0.49 / 0.44 |

(The distance covered is relative to each schedule's own references; AUROC at t = 0, the rule probe and the
sampled metrics compare directly.)

**Reading.** Three properties separate the schedules.
1. *A bounded hazard.* Everything with a hazard that runs off (cubic, linear) is behind; ending exactly at κ = 1
   costs something even when the rise is mild (c = 6 normalised: 0.66 against 0.69, 79 against 116 rules — outside
   the seed noise of ±0.002 F1).
2. *Not too much of the path on clean sequences.* With a flat hazard c the share of training samples in which
   fewer than 5 % of the insertions are still present is 1 − 3/c: 50 % for c = 6, 70 % for c = 10. Those samples
   carry almost no signal (hardly any positive), and with c = 10 the ideal log-rates approach the head's floor of
   −10. c = 10 loses 14 F1 points.
3. *Enough of the path on noisy sequences.* c = 3 learns the most rules (177) despite its end spike.

That points to a low hazard early and a bounded one late, which neither the flat nor the normalised form gives.
Added `growth` to `ExponentialKappaSchedule`: hazard c·e^(g t), κ(t) = 1 − exp(−c (e^(g t) − 1) / g). Arms:
`s2-gomp3` (c = 3, g = 1.5: hazard 3 → 13.4, κ(1) = 0.9991, 27 % of the samples with more than 37 % of the
insertions present, against 17 % for the flat hazard 6) and `s2-gomp2` (c = 2, g = 2.13: 2 → 16.8, 34 %).

**Where the long run still loses** (`s1-exp6-default`, epoch 23, the 128 evaluation sources by original fraction):

| original fraction | sources | Bayes top-k / F1 | model top-k / F1 | gap top-k / F1 |
|---|---|---|---|---|
| 0.50 – 0.55 | 19 | 0.929 / 0.905 | 0.836 / 0.813 | 0.093 / 0.092 |
| 0.55 – 0.70 | 38 | 0.929 / 0.913 | 0.866 / 0.833 | 0.063 / 0.079 |
| 0.70 – 0.99 | 71 | 0.935 / 0.923 | 0.906 / 0.883 | 0.029 / 0.040 |

The ceiling is the same at every noise level; the model's distance to it grows with the share of inserted
letters. What is still missing is inference in heavily corrupted sequences, not the rules themselves (361 of 400
above 0.9). `s2-exp3n` is therefore continued to 24 epochs for a like-for-like long-run comparison.

## Learning rate: which part limits it

| run | learning rate | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 | gradient norm median / max, clip | encoder read-out: letter before |
|---|---|---|---|---|---|---|---|
| `s1-exp6-default` / `-seed14` | 3e-4 | 75.4 % / 75.0 % | 0.979 / 0.901 | 116 (349) / 117 (337) | 0.61 / 0.81 / 0.69 | 341 / 1.6e5, clipped 25 % | 0.76 / 0.66 |
| `s4-lr6e-4` | 6e-4 | 67.9 % | 0.971 / 0.873 | 111 (308) | 0.57 / 0.77 / 0.65 | 351 / 1.0e6, clipped 30 % | 0.57 |
| `s4-enc-lr3x` | encoder 9e-4, head 3e-4 | 18.8 % | 0.770 / 0.689 | 4 (97) | 0.39 / 0.47 / 0.43 | 267 / 1.6e5, clipped 8 % | 0.23 |
| `s4-lr1e-3` | 1e-3 | 15.0 % | 0.741 / 0.665 | 2 (75) | 0.37 / 0.46 / 0.41 | 644 / 2.0e7, clipped 61 % | 0.16 |

**Reading.** The encoder is the part that cannot take a high learning rate: with the head left at 3e-4 and only
the encoder at 9e-4 the run stalls just like the run with everything at 1e-3, and without any gradient spikes
(the spikes of `s4-lr1e-3` come from the head at 1e-3). 6e-4 still learns but takes off about half an epoch
later than 3e-4. So 3e-4 is at or near the upper edge of the usable range for this 6-layer encoder; `s4-lr1.5e-4`
brackets it from below and `s4-lr1e-3-warm2k` tests whether a long warm-up moves the edge.

| run | changed vs. `s1-exp6-default` | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 | gradient norm median / max, clip | note |
|---|---|---|---|---|---|---|---|
| `s4-lr1e-3-warm2k` | lr 1e-3, 2 000 warm-up steps instead of 300 | 54.7 % | 0.947 / 0.821 | 87 (303) | 0.50 / 0.72 / 0.59 | 1232 / 9.3e6, clipped 80 % | the long warm-up prevents the stall of `s4-lr1e-3` (15 %), but the run stays behind lr 3e-4 and its gradients are four times larger |
| `s6-ft-lpft` | pretrained encoder, frozen for 600 steps, then ramped up over 300 | 90.7 % | 0.994 / 0.958 | 329 (397) | 0.78 / 0.83 / 0.80 | 408 / 1.0e5, clipped 41 % | same end point as training the encoder along from the first step (`s6-ft-full`: 91.0 %, 341 rules, F1 0.81); the first epoch is behind (0.60 vs 0.69) |

**Decision.** Learning rate 3e-4 with the short warm-up stays (pending the bracket from below, `s4-lr1.5e-4`). A
higher rate is not a matter of warm-up length at this batch size (32 sequences ≈ 13 000 letters per step, far
below the batches the usual 6e-4 … 1e-3 recipes assume). For a pretrained encoder, plain joint training is
enough; freezing it first buys nothing.

## A rising hazard

| run | schedule | hazard over t | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 | `rank_p_at_k` |
|---|---|---|---|---|---|---|---|
| `s1-exp6-default` / `-seed14` | 1 − e^(−6t) | 6, flat | 75.4 % / 75.0 % | 0.979 / 0.901 | 116 (349) / 117 (337) | 0.61 / 0.81 / 0.69 | 0.725 |
| `s2-gomp3` | 1 − exp(−3 (e^(1.5t) − 1) / 1.5) | 3 → 13.4, log-linear | **78.4 %** | 0.979 / **0.913** | **244 (380)** | **0.65 / 0.80 / 0.72** | **0.748** |

The rising hazard is ahead on every measure, by far more than the seed noise: twice as many rules above 0.9 and
+0.02 F1 after the same 200 000 sequences. It keeps what was good about the flat hazard (bounded, no end spike,
a log-hazard the time embedding can represent with a straight line) and removes its waste: under the flat hazard
6 half of the training samples are sequences from which more than 95 % of the insertions are already gone.

Long-run check of the low-hazard schedules at constant lr 3e-4 (sampled F1 / `rank_p_at_k`):

| epoch | 8 | 10 | 12 | 14 | 15 |
|---|---|---|---|---|---|
| `s1-exp6-default` (flat 6) | 0.728 / 0.756 | 0.764 / 0.796 | 0.791 / 0.820 | 0.802 / 0.836 | 0.814 / 0.842 |
| `s2-exp3n` (normalised c = 3), continued | 0.716 / 0.739 | 0.758 / 0.783 | 0.779 / 0.811 | 0.803 / 0.831 | 0.809 / 0.839 |

The normalised c = 3 schedule does not overtake the flat hazard in the long run (complete numbers below once it
reaches 24 epochs). Next: `s2-gomp3` continued to 24 epochs, `s2-gomp2` (lower start), and the late-phase forks.

| run | schedule | hazard over t | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 |
|---|---|---|---|---|---|---|
| `s2-gomp2` | 1 − exp(−2 (e^(2.13t) − 1) / 2.13) | 2 → 16.8 | 77.5 % | 0.975 / 0.907 | 151 (360) | 0.64 / 0.80 / 0.71 |

A lower start than 3 is not better (`s2-gomp2`: fewer rules, same F1 within noise); `s2-gomp4` (4 → 10.9) brackets
it from above.

**Long run of the normalised c = 3 schedule** (`s2-exp3n` continued to 24 epochs, constant lr 3e-4): 94.0 % of the
distance, AUROC at t = 0 0.973, 367 (399) rules, sampled 0.81 / 0.88 / 0.84, `rank_p_at_k` 0.871 — the same as the
flat hazard 6 after 24 epochs (93.6 %, 0.973, 361, 0.81 / 0.88 / 0.84, 0.872). Epoch by epoch the two curves meet
at epoch 14 and stay together. So the schedules differ in how fast the first 400 000 sequences are used, and
all of them run into the same slow late phase at constant lr 3e-4.

## The late phase: is the flattening a learning-rate noise floor?

Forks of `s1-exp6-default` at epoch 22 (its evaluated EMA weights, `task.init.checkpoint`; fresh optimizer, 300
warm-up steps), 4 epochs = 100 000 sequences each. Sampled F1 / `rank_p_at_k` per epoch:

| run | learning rate | epoch 1 | 2 | 3 | 4 | distance covered | AUROC t=0 | gradient norm median |
|---|---|---|---|---|---|---|---|---|
| the run itself, epochs 22 / 23 | 3e-4 | 0.841 / 0.869 | 0.840 / 0.872 | | | 93.6 % | 0.973 | 225 |
| `f1-lr3e-4` (control) | 3e-4 | 0.808 / 0.855 | 0.831 / 0.866 | 0.836 / 0.871 | 0.838 / 0.872 | 94.2 % | 0.975 | 186 |
| `f1-lr1e-4` | 1e-4 | 0.834 / 0.869 | 0.831 / 0.873 | 0.834 / 0.876 | 0.841 / 0.878 | 94.8 % | 0.976 | 125 |

**Reading.** The restart itself costs about one epoch at 3e-4 (warm-up, fresh Adam statistics, EMA restart) and
nothing at 1e-4. After four epochs a three times lower learning rate is ahead by 0.003 F1 and 0.006 in the
ranking: there is no jump. The flattening of the long run is therefore not noise that a learning-rate decay would
remove; the model is in a slow phase in which the remaining error falls with the number of sequences seen. From
the long run, gap to the Bayes F1 after 8 / 12 / 16 / 20 / 24 epochs: 0.219 / 0.135 / 0.099 / 0.087 / 0.073. A
log-log fit from epoch 12 or 16 on gives an exponent of −0.85 to −0.95 for the F1 gap and −1.0 for the gap of
`rank_p_at_k` (the same for `s1-exp6-default`, `s2-exp3n` and `s2-gomp3`): roughly 1 / sequences. Extrapolated:
0.04 at 1 M sequences, 0.03 at 1.5 M, 0.02 at 2.5 M, 0.01 at 5 M. (An earlier version of this entry gave −0.65
from epoch indices that were off by one.)

Consequences: the learning-rate decay of the final run is worth little by itself (a few thousandths), the run
length decides how close to the ceiling it ends, and what counts in the late phase is progress per sequence.
Queued forks on that: a higher late learning rate (`f1-lr6e-4`), twice the updates per sequence (`f1-b16`), a
quarter of them (`f1-acc4`, the cluster's batch size).

**The rising hazard in the long run** (`s2-gomp3` continued at constant lr 3e-4), sampled F1 / `rank_p_at_k`:

| epoch | 8 | 10 | 12 | 14 | 15 |
|---|---|---|---|---|---|
| `s1-exp6-default` (flat 6) | 0.728 / 0.756 | 0.764 / 0.796 | 0.791 / 0.820 | 0.802 / 0.836 | 0.814 / 0.842 |
| `s2-gomp3` (3 → 13.4) | 0.745 / 0.775 | 0.777 / 0.811 | 0.806 / 0.832 | 0.816 / 0.848 | 0.822 / 0.853 |

Unlike the normalised c = 3 schedule, the rising hazard keeps a lead: at epoch 15 it is where the flat hazard is
about three epochs later.

**After 24 epochs** (constant lr 3e-4, best epoch by validation F1):

| run | schedule | distance covered | AUROC t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 | `rank_p_at_k` at epoch 23 | length error |
|---|---|---|---|---|---|---|---|
| `s1-exp6-default` | flat 6 | 93.6 % | 0.973 | 361 (399) | 0.81 / 0.88 / 0.840 | 0.872 | 10.6 |
| `s2-exp3n` | normalised c = 3 | 94.0 % | 0.973 | 367 (399) | 0.81 / 0.88 / 0.843 | 0.871 | 10.8 |
| `s2-gomp3` | rising 3 → 13.4 | 94.2 % | 0.974 | **374 (400)** | **0.82 / 0.88 / 0.850** | **0.878** | 9.7 |

| run | schedule | hazard over t | distance covered | AUROC x_t / t=0 | rules ≥ 0.9 (≥ 0.7) | sampled P / R / F1 (8 epochs) |
|---|---|---|---|---|---|---|
| `s2-gomp4` | 1 − exp(−4 (e^t − 1)) | 4 → 10.9 | 70.7 % | 0.971 / 0.879 | 193 (359) | 0.58 / 0.78 / 0.67 |

`s2-gomp4` took off about half an epoch later than the other arms (F1 0.49 at epoch 4, the others 0.52–0.55) and
ends below the flat hazard in F1 although it knows more rules. In the steep phase F1 rises by 0.05 per epoch, so
the F1 after exactly 8 epochs carries a timing noise of ±0.02 that the two flat-hazard seeds (0.694 / 0.692) had
understated. The number of rules above 0.9 is the more stable read-out, and it orders the schedules cleanly:
flat 6: 116 / 117, normalised 6: 79, and every schedule with a low early hazard above them (normalised 3: 177,
2 → 16.8: 151, 3 → 13.4: 244, 4 → 10.9: 193).

**Decision: the schedule of the recipe is the rising hazard 3·e^(1.5 t)** (`task/path/kappa=rising-hazard`). It is
the best arm after 8 epochs and after 24 on every measure, by a small margin in the long run (+0.009 F1, about
three epochs of progress), it ends the path at κ(1) = 0.9991 instead of 0.9975, and its log-hazard is a straight
line in t. `config/experiment/deletion-base.yaml` now selects it, together with `original_fraction: [0.5, 0.99]`,
matching fraction buckets and `gradient_clip_val: 500`; `task/path/kappa=cubic trainer.gradient_clip_val=1.0`
restores upstream's settings.

**More forks of the same epoch-22 checkpoint** (4 epochs each; sampled F1 / `rank_p_at_k` per epoch):

| run | change | epoch 1 | 2 | 3 | 4 | distance covered | gradient norm median |
|---|---|---|---|---|---|---|---|
| `f1-lr3e-4` (control) | — | 0.808 / 0.855 | 0.831 / 0.866 | 0.836 / 0.871 | 0.838 / 0.872 | 94.2 % | 186 |
| `f1-lr3e-5` | lr 3e-5 | 0.831 / 0.873 | 0.831 / 0.875 | 0.831 / 0.876 | 0.834 / 0.877 | 94.8 % | 112 |
| `f1-lr6e-4` | lr 6e-4 | 0.792 / 0.833 | 0.829 / 0.856 | 0.829 / 0.862 | 0.839 / 0.866 | 93.2 % | 227 |
| `f1-b16` | batch 16 (twice the updates per sequence) | 0.822 / 0.859 | 0.829 / 0.864 | 0.836 / 0.867 | 0.835 / 0.870 | 93.4 % | 212 |
| `f1-acc4` | 4 × 32 sequences per step | 0.818 / 0.867 | 0.829 / 0.872 | 0.836 / 0.875 | 0.843 / 0.877 | 94.6 % | 85 |

**Reading.** None of them changes the slope. 3e-5 is too low (F1 stands still at 0.831–0.834 while 1e-4 reaches
0.841); 6e-4 is no faster than 3e-4; twice the updates per sequence buy nothing and cost 1.6 times the wall
clock; a four times larger batch is level with the lower learning rate (0.843 / 0.877). The late phase is limited
by the sequences seen.

**Decisions for the final run.** Batch 32; lr 3e-4 with a cosine that ends at 1e-4 (a third of the peak, inside
the range where the late phase runs at full speed; `task.lr_scheduler.end_lr` in `deletion-base.yaml`); 60 epochs
(1.5 M sequences, extrapolated F1 gap ≈ 0.03). Started: `lap-01` (seed 13, 60 epochs), then `lap-s14`, `lap-s15`
(seeds 14 and 15, 24 epochs) and `lap-base` (upstream's cubic schedule, clip 1.0 and 1 % end learning rate, 24
epochs).

**A warning about the 8-epoch numbers.** `lap-01` has the same configuration and seed as `s2-gomp3` for its first
epochs (the cosine has moved the learning rate by 0.1 % by then), yet after its second epoch it is at F1 0.411
where `s2-gomp3` was at 0.340: the take-off of two runs of the same configuration can differ by more than an epoch
(GPU arithmetic is not bit-reproducible, and the trajectories diverge). Differences of a few hundredths in F1
between screening arms after 8 epochs are therefore within noise; the three seed runs of the recipe will measure
the spread.

## Final runs

`lap-01` (the recipe, seed 13, 60 epochs), `lap-s14` / `lap-s15` (seeds 14 and 15, 24 epochs), `lap-base`
(upstream's cubic schedule, clip 1.0, 1 % end learning rate, 24 epochs). All with the defaults of
`experiment=deletion-laptop`, i.e. `python train.py experiment=deletion-laptop name=<run> trainer.max_epochs=<n>`
(plus `+trainer.limit_val_batches=12` as in every run of the search).

**Run-to-run spread of the recipe.** Sampled F1 / `rank_p_at_k` after 8, 12, 16, 20 and 24 epochs:

| run | schedule, seed, learning rate | 8 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|
| `s1-exp6-default` | flat 6, seed 13, constant 3e-4 | 0.694 / 0.725 | 0.778 / 0.809 | 0.814 / 0.842 | 0.826 / 0.860 | 0.840 / 0.872 |
| `s1-exp6-default-seed14` | flat 6, seed 14, constant 3e-4 | 0.692 / 0.729 | | | | |
| `s2-exp3n` | normalised 3, seed 13, constant 3e-4 | 0.679 / 0.708 | 0.765 / 0.799 | 0.809 / 0.839 | 0.831 / 0.859 | 0.843 / 0.871 |
| `s2-gomp3` | rising, seed 13, constant 3e-4 | 0.716 / 0.748 | 0.793 / 0.824 | 0.822 / 0.853 | 0.840 / 0.869 | 0.849 / 0.878 |
| `lap-01` | rising, seed 13, cosine over 60 epochs | 0.756 / 0.789 | 0.804 / 0.832 | 0.829 / 0.855 | 0.834 / 0.867 | 0.844 / 0.876 |
| `lap-s14` | rising, seed 14, cosine over 24 epochs | 0.732 / 0.752 | 0.795 / 0.822 | 0.822 / 0.851 | 0.832 / 0.866 | 0.836 / 0.873 |

`lap-s14` at its best epoch: 93.9 % of the loss distance, AUROC at t = 0 0.972, 360 (399) rules, sampled
0.80 / 0.88 / 0.84.

**Reading, correcting the schedule decision above.** After 8 epochs all three rising-hazard runs are ahead of
both flat-hazard runs (0.716–0.756 against 0.692–0.694): the early advantage is real, about one to two epochs.
After 24 epochs it is gone: 0.836–0.849 for the rising hazard, 0.840 for the flat one, 0.843 for the normalised
one, which is the spread between runs of one configuration. So the bounded-hazard schedules differ in how fast
the first 300 000 sequences are used and not in where a long run ends; the "+0.009 F1, three epochs" of
`s2-gomp3` over `s1-exp6-default` was within noise. The rising hazard stays the recipe for the early speed and
because its path ends at κ(1) = 0.9991.

## End of the search

The search was ended here at the user's request (2026-11-22, 15:15), with `lap-01` at epoch 32 of 60.

* `lap-s15` (seed 15) was stopped after 10 epochs so that `lap-01` could finish alone: 86 % of the loss distance,
  299 (392) rules, sampled 0.70 / 0.85 / 0.77 at epoch 10. After 8 epochs the three seeds of the recipe stand at
  F1 0.756 (`lap-01`), 0.732 (`lap-s14`) and 0.718 (`lap-s15`); `s2-gomp3`, the same schedule at a constant
  learning rate, at 0.716.
* **Not run** (they were queued): the baseline with upstream's settings for 24 epochs (`lap-base`); a matched
  flat-hazard run with the recipe's learning-rate schedule (`lap-flat6-s14`); the concept tests on top of the
  recipe — Adam β₂ 0.99, weight decay 0.1 on matrices only, twice the sequences per step from the start, scaled
  initialisation of the residual branches, no warm-up, clip value 5 000, bias-only prior start, a learning rate of
  1.5e-4; the recipe on the pretrained encoder (`lap-pre`); the cubic schedule at clip 500; the prior start at lr
  1e-3; the pretrained encoder at a tenth of the learning rate; a cosine tail from the epoch-22 fork; fp32; and a
  continuation of `lap-01` to 200 epochs (`lap-long`) to test the 1 / sequences extrapolation directly.
* The command for the continuation, should it be wanted later (about 5 hours on the laptop):
  `python train.py experiment=deletion-laptop name=lap-long trainer.max_epochs=140 task.init.checkpoint=runs/lap-01/checkpoints/last.ckpt task.optimizer.lr=1e-4 task.lr_scheduler.end_lr=1e-4`

**`lap-01` finished** (60 epochs, 1.5 M sequences, 2 h 54 min; best epoch 59 of 60): 97.2 % of the loss distance,
AUROC at t = 0 0.985 (Bayes 0.994), 388 (399) of 400 rules, sampled 0.848 / 0.903 / 0.875 (Bayes 0.910 / 0.916 /
0.913), `rank_p_at_k` 0.903 (Bayes 0.930), length error 8.8, gradient norm median 232, clip active on 17 % of the
steps, no loss spikes. Sampled F1 / `rank_p_at_k` after 8, 16, 24, 32, 48, 60 epochs: 0.756 / 0.789, 0.829 / 0.855,
0.844 / 0.876, 0.857 / 0.888, 0.866 / 0.900, 0.873 / 0.904.

**The late-phase law, corrected.** Gap of the sampled F1 to the Bayes F1 in `lap-01`: 0.157, 0.084, 0.069, 0.056,
0.047, 0.040 at the same epochs. Between 400 k and 1.5 M sequences that is (sequences)^(−0.55), not the 1 / sequences
the 24-epoch runs had suggested: halving the gap takes three to four times the sequences. Extrapolated: 0.03 at
2.5 M sequences, 0.02 at 5 M, 0.016 at 7.5 M (the 300 epochs of `deletion-gpu-24h`).

By noise level at the end of `lap-01` (Bayes top-k / F1 → model): original fraction 0.50 – 0.65: 0.927 / 0.906 →
0.887 / 0.853; 0.65 – 0.80: 0.936 / 0.924 → 0.925 / 0.910; 0.80 – 0.99: 0.938 / 0.927 → 0.930 / 0.918. On lightly
and moderately corrupted sources the model is within 0.01 – 0.015 of the best possible; what is left sits in the
sources with up to half their letters inserted.

## `lap-long`: the continuation of `lap-01` (2026-11-24)

Run for the error study (`docs/ERROR-CLUSTERS.md`), at the user's request to extend the best run by 5 – 6 hours
before its errors are analysed:

`python train.py experiment=deletion-laptop name=lap-long trainer.max_epochs=150 +trainer.limit_val_batches=12 task.init.checkpoint=runs/lap-01/checkpoints/last.ckpt task.optimizer.lr=1e-4 task.lr_scheduler.end_lr=1e-4`

* **What it is.** `lap-01`'s best checkpoint (59 epochs) continued at the constant learning rate 1e-4 at which
  its cosine had ended; nothing else changed. Stopped by hand after 5 h 01 min (01:12 – 06:14): 115 further
  epochs, 2.9 M further sequences, 4.35 M in all. For the first three hours the GPU was shared with the analyses
  of the error study (2.7 – 5 min per epoch instead of 1.9), which is why 115 and not 150 epochs fitted.
* **Which state is analysed.** The last saved state (`periodic.ckpt`, 101 steps into the 116th epoch of the
  continuation, copied to `last.ckpt`). The checkpoint with the best validation value (107th epoch, F1 0.887 on
  12 validation batches) is kept beside it as `best-epoch=106-step=83567.ckpt`; that value is a noise peak
  (single epochs scatter by ± 0.003 around the trend), 16 minutes of training earlier.
* **Validation F1 in blocks of 16 epochs:** 0.871, 0.875, 0.878, 0.880, 0.880, 0.880, 0.882 (precision 0.841 →
  0.857, recall 0.903 → 0.908, `rank_p_at_k` 0.904 → 0.916).
* **Result** (`eval_grammar.py`; `lap-01` in brackets): 98.1 % of the loss distance (97.2 %), AUROC at t = 0
  0.989 (0.985; Bayes 0.994), 388 of 400 rules (388), `rank_p_at_k` 0.915 (0.902), length error 7.7 (8.8), no
  loss spikes; gradient norm median 673 (232), clip active on 61 % of the steps (17 %). Sampled precision /
  recall / F1 on the 6 000 held-out sources of the error study: 0.865 / 0.909 / 0.886 (0.848 / 0.904 / 0.875).
* **By noise level**, `rank_p_at_k` (Bayes with the prior of this log → `lap-01` → `lap-long`): original
  fraction 0.50 – 0.65: 0.927 → 0.887 → 0.905; 0.65 – 0.80: 0.936 → 0.925 → 0.932; 0.80 – 0.99: 0.938 → 0.930 →
  0.932. The gain is in the heavily corrupted sources.
* **The late-phase law, again.** Three times the sequences moved the sampled F1 from 0.875 to 0.886. Against
  the Bayes F1 of this log (0.913) the gap went from 0.038 to 0.027, where (sequences)^(−0.55) had predicted
  0.021. Against the corrected best possible value (0.925, next point) it went from 0.050 to 0.039, about
  (sequences)^(−0.24): halving what is left would take sixteen to eighteen times the sequences at this learning
  rate.
  Not tested: a cosine tail below 1e-4 at the end of the continuation.
* **The yardstick of this log is slightly too low.** The values called "Bayes" or "ideal" here (sampler F1
  0.913, decision F1 0.932, `rank_p_at_k` 0.930) come from `editflows/grammar.py`, which treats every source
  letter as an insertion independently. The coupling drops its insertions into uniformly drawn gaps, which
  makes a second insertion in the same gap rarer; with that prior the best possible values are **0.925**
  (sampler), **0.942** (decision) and 0.942 (`rank_p_at_k`). Every "gap to the best possible" in this log is
  therefore 0.012 larger than written; the ranking of the runs is not affected. Derivation and check:
  appendix of `docs/ERROR-CLUSTERS.md`.
* **What the error study adds** (`docs/ERROR-CLUSTERS.md`, §9). Per 1 000 source letters `lap-long` mislabels
  65.7 [64.5, 67.1] (`lap-01` 72.9, a perfect sampler 42.3). All of the surplus is holes: stretches of the
  target that the sampler deletes after one wrong deletion has broken the grammar. More training makes holes
  rarer (4.8 → 3.6 per 1 000 letters) and more often repaired to the end, not smaller, and it makes the
  reaction to a broken sequence stronger (the ideal delete-only flow reacts most strongly). Counted on the
  output string, F1 is 0.931 (`lap-01` 0.919, perfect sampler 0.969). Protecting the letters that the model
  reads as originals at the start of sampling ("anchoring"; a sampler variant in analysis code, the edit
  flow's sampler is unchanged) lifts it to 0.954 and `lap-01` to 0.945: more than this tripling of the
  training gained.
