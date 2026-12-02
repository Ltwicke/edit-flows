# Training the deletion edit flow: what went wrong, and what works

This note records why the first long run (`lap-lr1e-3`) learned nothing, how that was measured, and the training
recipe that makes the **unchanged** edit flow learn the task. Every run of the search, with its command-line
overrides and numbers, is in [`training-search-log.md`](training-search-log.md).

Rules of the search: the target data and `ExtendedCoupling` are untouched, `original_fraction = [0.5, 0.99]` in
every run, and the edit flow itself is not edited — `EncoderWithEditHead` with its `10·tanh` log-rates for insert,
substitute and delete, the loss `EditFlow.bregman_divergence`, the sampler. What was varied: the κ schedule, the
weight initialisation, the optimizer settings, the training order, and (as an option) pretraining of the encoder.

## 1. The recipe

```bash
python train.py experiment=deletion-laptop name=lap-01     # the cluster experiments inherit the same recipe
```

| setting | value | config key | what the search showed |
|---|---|---|---|
| κ schedule | rising hazard, κ(t) = 1 − exp(−3 (e^(1.5t) − 1) / 1.5) | `task/path/kappa=rising-hazard` | the largest lever: F1 after 200 000 sequences 0.44 (cubic) → 0.72 (§4.1) |
| learning rate | 3e-4 after 300 warm-up steps, cosine down to 1e-4 | `task.optimizer.lr`, `task.lr_scheduler.*` | 6e-4 is slower and 1e-3 stalls: the encoder is the limit (§4.3); below 1e-4 the late phase slows down (§4.6) |
| gradient clip value | 500 | `trainer.gradient_clip_val` | the gradient norm is in the hundreds; upstream's 1.0 clips every step and costs 8 points (§4.4) |
| initialisation | default | `task.init.*` | a head that starts at the prior rates is slower, not faster (§4.2) |
| batch | 32 sequences per step (laptop) | `data.batch_size` | in the late phase the progress per sequence is the same for 16, 32 and 128 (§4.6) |
| original fraction | U(0.5, 0.99) | `task.coupling.original_fraction` | given |

AdamW β = (0.9, 0.95), weight decay 0.01, bf16 and the EMA of the weights are as before (§4.7). Upstream's
settings stay one command-line override away: `task/path/kappa=cubic trainer.gradient_clip_val=1.0`.

What it gives, on the 128 sources of the per-epoch evaluation (each run at its best epoch):

| run | sequences seen | loss distance covered | AUROC at t = 0 | rules ≥ 0.9 (of 400) | sampled P / R / F1 | `rank_p_at_k` |
|---|---|---|---|---|---|---|
| original run `lap-lr1e-3` (cubic, lr 1e-3) | 2.0 M | 0 % | 0.530 | 2 | 0.33 / 0.34 / 0.33 | 0.350 |
| upstream's settings at lr 3e-4 (`s1-base`) | 200 k | 21 % | 0.674 | 5 | 0.41 / 0.49 / 0.44 | 0.491 |
| the recipe, seed 14 (`lap-s14`) | 600 k | 94 % | 0.972 | 360 | 0.80 / 0.88 / 0.84 | 0.869 |
| the recipe, seed 15, stopped early (`lap-s15`) | 250 k | 86 % | 0.936 | 299 | 0.70 / 0.85 / 0.77 | 0.791 |
| **the recipe, seed 13 (`lap-01`)** | 1.5 M | 97 % | 0.985 | 388 | 0.85 / 0.90 / 0.87 | 0.903 |
| exact Bayes model | – | 100 % | 0.994 | 400 | 0.91 / 0.92 / 0.91 | 0.930 |

## 2. The yardstick: what a perfect model would do

The synthetic targets come from a known table (400 contexts × 5 eligible letters), so "which letters are
insertions" has an exact answer: a hidden-Markov forward–backward pass gives every letter's probability of being
an insertion (`editflows/grammar.py`). No model can beat it. On the 128 sources of the per-epoch evaluation:

> **Correction (2026-11-24).** This yardstick is slightly too low. `editflows/grammar.py` treats every source
> letter as an insertion independently, whereas `ExtendedCoupling` drops the insertions into random gaps, which
> makes a second insertion in the same gap rarer. With the coupling's own prior the best possible values on the
> 6 000 held-out sources are **F1 0.925** for a sampler (not 0.913), **0.942** for a single decision per letter
> (not 0.932) and **`rank_p_at_k` 0.942** (not 0.930); the difference is largest at high noise and negligible
> below 20 % insertions. Every "Bayes" number and every distance to the ceiling in this note and in
> `training-search-log.md` uses the old yardstick: distances are about 0.012 larger than stated (`lap-01`: 0.050
> instead of 0.038). Rankings of runs and the recipe are not affected. Details and evidence:
> [`ERROR-CLUSTERS.md`](ERROR-CLUSTERS.md), appendix.

| | random | exact Bayes model |
|---|---|---|
| ranking AUROC at t = 0 | 0.5 | 0.994 |
| `rank_p_at_k` | 0.349 (not `del_chance` = 0.30, see below) | 0.930 |
| sampled precision / recall / F1 | 0.30 / – / – | 0.91 / 0.92 / 0.91 |
| rules a probe can read off (AUROC ≥ 0.9, of 400) | 0 | 400 |

It is not 1.0 because 25 % of the inserted letters are eligible after their left neighbours by chance, 1.6 % fit
all three windows around them, and about 10 % sit next to an identical letter (deleting either copy gives the same
target, but the metric credits only one). The sampled ceiling is the same for every schedule: running the Euler
sampler with the exact rates gives 0.90 / 0.92 / 0.91 for the cubic, the linear and the exponential schedules. It
is also nearly the same at every noise level (F1 0.905 for sources with half their letters inserted, 0.923 for
lightly corrupted ones).

`python scripts/eval_grammar.py runs/<name>` scores any run against these references and writes
`runs/<name>/eval/grammar.json`: the share of the loss distance between the best function of time alone and the
Bayes model that the run covered, the ranking AUROC, the rule probe, the sampled metrics, the ranking by noise
level and a linear read-out of the encoder output. `notebooks/on-node-training-analysis.ipynb` §3.4b plots it.

A random ranking scores k²/n hits among the k insertions of an n-letter source, and sources with many insertions
weigh more, so the chance level of `rank_p_at_k` is 0.349 here and not `del_chance`. Runs now log it as
`val/rank_chance`.

## 3. Why `lap-lr1e-3` learned nothing

**It sat exactly on the best loss reachable from the time `t` alone.** Loss per sequence on 2 048 validation
samples: model 197.6 ± 3.7, best function of `t` only 198.3 ± 3.7, exact Bayes model −50.6 ± 12. That level is
reached within the first epoch and held for the remaining 79. The model had learned how much to delete at
which time, and nothing about which letters: ranking AUROC 0.53, 2 of 400 rules, and a linear read-out of the
encoder output recovers a token's own letter with 54 % accuracy (100 % at initialisation) and its neighbours at
chance.

Two things caused it, and the search separated them. Each is enough to prevent learning within the budget.

| | cubic schedule (upstream) | flat hazard 6 |
|---|---|---|
| lr 3e-4 | slow: 21 % of the loss distance, F1 0.44 after 8 epochs (`s1-base`) | learns: 75 %, F1 0.69 (`s1-exp6-default`) |
| lr 1e-3 | dead (`lap-lr1e-3`, 80 epochs) | stalls: 15 %, F1 0.41 (`s4-lr1e-3`) |

* **The learning rate.** At 1e-3 the encoder is wiped in the first epoch and does not recover. The culprit is the
  encoder, not the rate head: with the head left at 3e-4 and only the encoder at 9e-4 the run stalls in the same
  way (`s4-enc-lr3x`, 19 %). A long warm-up (2 000 steps) softens it (55 %) but does not make 1e-3 competitive.
* **The schedule.** Under the cubic schedule the factor κ̇/(1−κ) in front of every rate runs from 0 to ∞. The time
  embedding that has to produce it grows from norm 2 to 20–575 and is added to an encoder output whose
  token-specific part has norm 2.6; and in the loss a handful of letters at t → 1 carry most of the weight. Even
  at lr 3e-4 the model spends its first epochs on the time profile alone.

What did *not* cause it, although it looked like it: the size of the first gradients. The head starts with rates
e⁰ = 1 for all three operations at every token, so the first gradients have norm ≈ 150 000, are 99 % identical
between batches, and 89 % of them land in the encoder. At lr 3e-4 the warm-up absorbs this without visible
damage, and removing it with a prior-matched head start makes training slower (§4.2).

**Insert and substitute rates are at the floor, as far as the head allows.** Every token's log-rate for both is
−10.000 at every time, the lower bound of `10·tanh`. That floor still yields ≈ 0.017 events per sampled sequence
and operation, about two per 128-sequence evaluation, which is what the logs show (the evaluation replays the same
random stream every epoch, so these are the same few events re-drawn). The loss cannot push further — both
operations together cost 0.036 of 198 loss units — and since the head is not changed, the floor stays.

## 4. What the search found

Screening protocol: 8 epochs (200 000 sequences), batch 32, constant learning rate after the warm-up, one change
per arm, evaluated with `eval_grammar.py`. The sampled F1 after exactly 8 epochs falls into the steep part of
every curve (+0.05 per epoch), so half an epoch of difference in the take-off moves it by 0.02–0.03; the number
of rules with a probe AUROC ≥ 0.9 is the steadier read-out. Two seeds of the flat-hazard arm agree closely
(116 / 117 rules, F1 0.694 / 0.692), but four runs of the rising-hazard recipe span F1 0.716 – 0.756 at this
point, and two of them have the same seed: GPU arithmetic is not bit-reproducible and the take-off can come an
epoch earlier or later. Read differences of a few hundredths between arms as noise; the conclusions below rest
on the large gaps.

### 4.1 The schedule

In the token-wise mixture path a needed edit happens at a random time with distribution function κ(t), i.e. it
fires with the **hazard** κ̇/(1−κ). That one function does three things:

1. it is the factor in front of every ideal rate (ideal rate = hazard × probability that the letter is a leftover
   insertion), so the model has to reproduce it through its time embedding, inside the range of `10·tanh`;
2. it is the weight of every still-needed edit in the loss;
3. because `t` is drawn uniformly, it decides how much of the training is spent on sequences that are still full
   of insertions and how much on nearly clean ones.

Model, loss and sampler are the same for every schedule. Default head start, lr 3e-4, clip 500 (`s1-base`: 1.0):

| schedule | hazard: start → t = 0.7 → end | training samples with > ⅓ / < 5 % of the insertions left | loss distance covered | AUROC at t = 0 | rules ≥ 0.9 | sampled F1 | run |
|---|---|---|---|---|---|---|---|
| cubic κ = t³ (upstream) | 0 → 2.2 → 3000 | 87 % / 2 % | 21 % | 0.674 | 5 | 0.44 | `s1-base` |
| linear κ = t | 1 → 3.3 → 1000 | 67 % / 5 % | 59 % | 0.840 | 54 | 0.60 | `s2-linear-default` |
| flat hazard 10 | 10 | 11 % / 70 % | 43 % | 0.796 | 36 | 0.55 | `s2-exp10` |
| flat hazard 6, normalised to κ(1) = 1 | 6 → 7.2 → 21 | 18 % / 51 % | 69 % | 0.877 | 79 | 0.66 | `s2-exp6n` |
| flat hazard 6: κ = 1 − e^(−6t) | 6 | 18 % / 50 % | 75 % | 0.901 | 116 | 0.69 | `s1-exp6-default` |
| hazard 3, normalised to κ(1) = 1 | 3.2 → 5.1 → 160 | 33 % / 22 % | 72 % | 0.888 | 177 | 0.68 | `s2-exp3n` |
| rising hazard 4·e^t | 4 → 8.1 → 10.9 | 24 % / 44 % | 71 % | 0.879 | 193 | 0.67 | `s2-gomp4` |
| rising hazard 2·e^(2.13t) | 2 → 8.9 → 16.8 | 36 % / 33 % | 78 % | 0.907 | 151 | 0.71 | `s2-gomp2` |
| **rising hazard 3·e^(1.5t)** | 3 → 8.6 → 13.4 | 29 % / 39 % | **78 %** | **0.913** | **244** | **0.72** | `s2-gomp3` |

(The loss distance is measured against each schedule's own two references; the other columns compare directly.)

Three properties separate the schedules:

* **A bounded hazard.** Everything whose hazard runs off (cubic, linear) is behind. Even the mild rise that makes
  the flat hazard end exactly at κ(1) = 1 costs 3 F1 points and a third of the rules.
* **Not too much of the path on clean sequences.** With a flat hazard c, a share 1 − 3/c of the training samples
  are sequences from which more than 95 % of the insertions are already gone: 50 % for c = 6, 70 % for c = 10.
  They carry almost no signal, and with c = 10 the ideal log-rates approach the head's floor of −10.
* **Enough of the path on noisy sequences.** Every schedule with a low hazard at the start knows more rules after
  8 epochs than the flat hazard 6 (151–244 against 116).

The rising hazard has all three: h(t) = c·e^(g t), κ(t) = 1 − exp(−c (e^(g t) − 1) / g), implemented as the
`growth` parameter of `editflows.schedules.ExponentialKappaSchedule`. Its log-hazard is a straight line in t, it
stays between 3 and 13.4, and κ(1) = 0.9991 — the path ends (upstream's own schedules clamp 1 − κ at 0.001).

The rising hazard's lead after 8 epochs is real — every run with it (0.716, 0.718, 0.732, 0.756) is ahead of both
flat-hazard runs (0.692, 0.694) — and it is worth one to two epochs. In the long run the schedules that learn at
all converge: after 24 epochs the runs below differ by no more than runs of one configuration do (three runs of
the rising hazard: F1 0.836, 0.844, 0.849; flat hazard 0.840; hazard 3, normalised 0.843). The rising hazard is
the recipe's schedule for its early speed and because its path ends at κ(1) = 0.9991.

| after 24 epochs | loss distance covered | AUROC at t = 0 | rules ≥ 0.9 | sampled P / R / F1 | `rank_p_at_k` |
|---|---|---|---|---|---|
| flat hazard 6 (`s1-exp6-default`) | 93.6 % | 0.973 | 361 | 0.81 / 0.88 / 0.840 | 0.872 |
| hazard 3, normalised (`s2-exp3n`) | 94.0 % | 0.973 | 367 | 0.81 / 0.88 / 0.843 | 0.871 |
| rising hazard 3·e^(1.5t) (`s2-gomp3`) | 94.2 % | 0.974 | 374 | 0.82 / 0.88 / 0.850 | 0.878 |

### 4.2 Head initialisation

`task.init.head_log_rates=[-9.95,-9.95,-1.1]` starts the last layer of the rate head with zero weights and the
bias that gives insert and substitute the floor rate and delete the average rate 0.33. The initial loss is then
≈ 200 instead of ≈ 1 300 and the giant first gradient is gone. It is still the worse start: 63 % / 67 % of the
loss distance (two seeds) against 75 % / 75 % for the default start under the same schedule, F1 0.62 against 0.69.
With zero output weights nothing flows back into the encoder until the head has grown its weights again.
The default initialisation stays.

### 4.3 Learning rate and warm-up

Flat hazard 6, default start, clip 500, 8 epochs:

| learning rate | warm-up | loss distance covered | rules ≥ 0.9 | sampled F1 | gradient norm, median / max | run |
|---|---|---|---|---|---|---|
| 3e-4 | 300 steps | 75 % | 116 | 0.69 | 341 / 1.6e5 | `s1-exp6-default` |
| 6e-4 | 300 steps | 68 % | 111 | 0.65 | 351 / 1.0e6 | `s4-lr6e-4` |
| encoder 9e-4, head 3e-4 | 300 steps | 19 % | 4 | 0.43 | 267 / 1.6e5 | `s4-enc-lr3x` |
| 1e-3 | 300 steps | 15 % | 2 | 0.41 | 644 / 2.0e7 | `s4-lr1e-3` |
| 1e-3 | 2 000 steps | 55 % | 87 | 0.59 | 1232 / 9.3e6 | `s4-lr1e-3-warm2k` |

3e-4 is at the upper edge of what this 6-layer encoder takes at 32 sequences (≈ 13 000 letters) per step — the
usual 6e-4 … 1e-3 of language-model recipes assume batches forty times larger. The limit is the encoder (third
row); at 1e-3 the head additionally produces gradient spikes of 1e5–2e7 in every epoch, single sequences whose
rates jump to the cap e¹⁰. These are the loss spikes of `lap-lr1e-3`.

### 4.4 Clip value

The loss is a sum over the tokens of a sequence, so its gradient norm is in the hundreds (median 340–450 in the
learning runs). Upstream's `gradient_clip_val: 1.0` is therefore active at every step and turns the optimizer
into a fixed-length-step method: under the same schedule and start, clip 1.0 covers 55 % of the loss distance and
clip 500 covers 63 % (`s1-exp6-prior-clip1` against `s1-exp6-prior`). With 500 the clip is active on a quarter of
the steps early on and on 8 % later, which is what a clip is for.

### 4.5 Pretraining the encoder

`task=mlm` trains the same encoder alone on masked-letter prediction over the targets (15 % of the letters, BERT's
80/10/10 corruption; `editflows/encoder_pretraining.py`); `task.init.encoder_checkpoint` starts the edit flow from
it. After 8 pretraining epochs (validation accuracy 0.87, ceiling ≈ 0.9) and 8 flow epochs:

| encoder | loss distance covered | AUROC at t = 0 | rules ≥ 0.9 | sampled P / R / F1 | run |
|---|---|---|---|---|---|
| from scratch (flat hazard 6) | 75 % | 0.901 | 116 | 0.61 / 0.81 / 0.69 | `s1-exp6-default` |
| pretrained, trained along | 91 % | 0.959 | 341 | 0.78 / 0.83 / 0.81 | `s6-ft-full` |
| pretrained, frozen 600 steps, then ramped up | 91 % | 0.958 | 329 | 0.78 / 0.83 / 0.80 | `s6-ft-lpft` |
| pretrained, frozen throughout | 70 % | 0.868 | 116 | 0.58 / 0.68 / 0.63 | `s6-ft-frozen` |

With a pretrained encoder the first flow epoch already reaches F1 0.69, the level the from-scratch run needs 8
epochs for. Counted in sequences seen, though, nothing is gained: the F1 after n flow epochs on the pretrained
encoder equals the from-scratch F1 after 8 + n − 1 epochs to within about 0.01 for every n from 2 to 8, and the errors
have the same pattern by noise level. The edit-flow loss teaches the grammar as fast as masked-letter prediction
does. Two practical points for the later setting with an existing encoder: it has to be trained along (frozen,
the run stops at F1 0.63 although every neighbouring letter can be read off the encoder output linearly), and
plain joint training is enough (freezing it first for the head to settle buys nothing).

### 4.6 The late phase: what limits it

At a constant learning rate every schedule that learns flattens in the same way: the flat-hazard run gains 0.08
F1 from its 8th to its 12th epoch and 0.014 from the 20th to the 24th (0.840, with the ceiling at 0.913). Three questions
were asked of that plateau, with forks of the run at epoch 22 (`task.init.checkpoint` starts a new run from the
weights another run was evaluated with; fresh optimizer, 4 epochs = 100 000 sequences each):

| fork | change | F1 / `rank_p_at_k` after epoch 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `f1-lr3e-4` (control) | none: lr 3e-4, batch 32 | 0.808 / 0.855 | 0.831 / 0.866 | 0.836 / 0.871 | 0.838 / 0.872 |
| `f1-lr1e-4` | lr 1e-4 | 0.834 / 0.869 | 0.831 / 0.873 | 0.834 / 0.876 | 0.841 / 0.878 |
| `f1-lr3e-5` | lr 3e-5 | 0.831 / 0.873 | 0.831 / 0.875 | 0.831 / 0.876 | 0.834 / 0.877 |
| `f1-lr6e-4` | lr 6e-4 | 0.792 / 0.833 | 0.829 / 0.856 | 0.829 / 0.862 | 0.839 / 0.866 |
| `f1-b16` | batch 16: twice the updates per sequence | 0.822 / 0.859 | 0.829 / 0.864 | 0.836 / 0.867 | 0.835 / 0.870 |
| `f1-acc4` | 4 × 32 sequences per step: a quarter of the updates | 0.818 / 0.867 | 0.829 / 0.872 | 0.836 / 0.875 | 0.843 / 0.877 |

(The first epoch of a fork at 3e-4 or more pays for the restart: warm-up, fresh Adam statistics, EMA restart.)

* **It is not a learning-rate noise floor.** A three times lower rate gains 0.003 F1 and 0.006 in the ranking
  over four epochs, no jump. A learning-rate decay therefore does not unlock a hidden reserve.
* **It does not depend on the number of updates.** Twice as many updates per sequence (batch 16) change nothing,
  and a quarter of them (128 sequences per step, the cluster's batch) is, if anything, slightly ahead.
* **Between 1e-4 and 3e-4 the learning rate does not matter; 3e-5 is too low** (the ranking still creeps up, the
  sampled F1 stands still), and 6e-4 is no faster than 3e-4.

So in the late phase the model is limited by the number of sequences it has seen, and nothing in the optimizer
changes the exchange rate. From the long flat-hazard run, the distance of the sampled F1 to the Bayes ceiling is
0.219 after 200 000 sequences, 0.135 after 300 000, 0.099 after 400 000, 0.087 after 500 000 and 0.073 after
600 000. Up to there it falls almost like 1 / sequences, and the 60-epoch run of §5 shows that it slows down
after that: from 400 000 to 1.5 M sequences its gap goes from 0.084 to 0.040, about (sequences)^(−0.55), so
halving the gap takes three to four times the sequences. Extrapolated with that exponent: 0.03 after 2.5 M
sequences, 0.02 after 5 M, 0.016 after 7.5 M. What helps is whatever makes a sequence more informative — the
schedule, in the first few hundred thousand sequences (§4.1) — and a longer run.

Where the remaining error sits (flat-hazard run, epoch 23, by original fraction of the 128 evaluation sources):

| original fraction | sources | Bayes: top-k precision / F1 | model | gap |
|---|---|---|---|---|
| 0.50 – 0.55 (half the letters inserted) | 19 | 0.929 / 0.905 | 0.836 / 0.813 | 0.093 / 0.092 |
| 0.55 – 0.70 | 38 | 0.929 / 0.913 | 0.866 / 0.833 | 0.063 / 0.079 |
| 0.70 – 0.99 | 71 | 0.935 / 0.923 | 0.906 / 0.883 | 0.029 / 0.040 |

The ceiling is the same at every noise level; the model's distance to it grows with the share of inserted
letters. By epoch 23 the rules themselves are known (361 of 400 read off by the probe, 399 above 0.7); what is
still being learned is inference in heavily corrupted sequences, where the neighbours a letter has to be checked
against are often insertions themselves.

Consequence for the learning-rate schedule of the recipe: the cosine ends at a third of the peak (1e-4), inside
the range in which the late phase runs at full speed, instead of upstream's 1 % of the peak.

### 4.7 Optimizer details

Not tested: AdamW β₂ 0.99 instead of 0.95, weight decay 0.1 on the matrices only, twice the sequences per step at
twice the learning rate from the start, GPT-2 style scaled initialisation of the residual branches, training
without warm-up, a clip value of 5 000, fp32 instead of bf16, a bias-only prior start of the head. These arms
were queued when the search was ended. The options exist (`task.optim.*`, `task.init.*`, the optimizer config)
and their defaults are unchanged. What §4.6 shows makes it unlikely that any of them moves the end point of a
long run; they could shift the take-off by an epoch, which is the size of the run-to-run noise.

### 4.8 Left out

* Anything that edits the edit flow: a rate head that predicts the probability of "inserted" and multiplies the
  known hazard onto it, dropping the insert and substitute outputs, a re-weighted loss, importance sampling of
  `t`. In-memory tests before the search showed that the first of these learns much faster (AUROC 0.97 after 9 000
  steps), which is what pointed to the schedule; none of them is in the code.
* The size of the encoder (6 layers, width 256, ≈ 5 M parameters). Larger models usually need fewer sequences;
  here it was treated as part of the architecture and not varied.
* A curriculum over the original fraction: the range is fixed at [0.5, 0.99] by the rules.

## 5. The final runs

`lap-01` is the recipe with its defaults for 60 epochs (1.5 M sequences):
`python train.py experiment=deletion-laptop name=lap-01 trainer.max_epochs=60`. `lap-s14` is the same with seed
14 for 24 epochs; `lap-s15` (seed 15) was stopped after 10 epochs when the search was wrapped up. (All runs of
this note evaluate on 12 validation batches per epoch, `+trainer.limit_val_batches=12`, and sample 128 sources.)

| sampled F1 / `rank_p_at_k` after … epochs | 8 | 16 | 24 | 32 | 48 | 60 |
|---|---|---|---|---|---|---|
| `lap-01` (recipe, seed 13, 60 epochs) | 0.756 / 0.789 | 0.829 / 0.855 | 0.844 / 0.876 | 0.857 / 0.888 | 0.866 / 0.900 | 0.873 / 0.904 |
| `lap-s14` (recipe, seed 14, 24 epochs) | 0.732 / 0.752 | 0.822 / 0.851 | 0.836 / 0.873 |  |  |  |
| `lap-s15` (recipe, seed 15, stopped after 10 epochs) | 0.718 / 0.749 |  |  |  |  |  |
| `s2-gomp3` (same schedule, constant lr 3e-4) | 0.716 / 0.748 | 0.822 / 0.853 | 0.849 / 0.878 |  |  |  |
| `s1-exp6-default` (flat hazard 6, constant lr 3e-4) | 0.694 / 0.725 | 0.814 / 0.842 | 0.840 / 0.872 |  |  |  |

* **It is stable.** Three seeds take off within the first three epochs and are within 0.04 F1 of each other after
  8 epochs (0.718, 0.732, 0.756); after 24 epochs the two that got there differ by 0.008. No loss spikes; the
  clip is active on a quarter of the steps early on and on fewer than 10 % later.
* **The gap keeps closing, more slowly than 1 / sequences** (§4.6): about (sequences)^(−0.55) from 400 000 on.

| epochs (sequences) | 8 (200 k) | 16 (400 k) | 24 (600 k) | 32 (800 k) | 48 (1200 k) | 60 (1500 k) |
|---|---|---|---|---|---|---|
| distance of the sampled F1 to the Bayes F1 (0.913) | 0.157 | 0.084 | 0.069 | 0.056 | 0.047 | 0.040 |

* **What is left sits in the heavily corrupted sources**, as in §4.6:

| original fraction | sources | Bayes: top-k precision / F1 | `lap-01` | gap |
|---|---|---|---|---|
| 0.5 – 0.65 | 46 | 0.927 / 0.906 | 0.887 / 0.853 | 0.039 / 0.053 |
| 0.65 – 0.8 | 41 | 0.936 / 0.924 | 0.925 / 0.910 | 0.012 / 0.014 |
| 0.8 – 0.99 | 41 | 0.938 / 0.927 | 0.930 / 0.918 | 0.009 / 0.009 |

Not run: a baseline with upstream's settings for the same 24 or 60 epochs. The comparison rests on `s1-base`
(upstream's settings at lr 3e-4, 8 epochs: F1 0.44 where the recipe has 0.72 – 0.76) and on the original
`lap-lr1e-3` (80 epochs on the level of random deletions).

`notebooks/run-analysis.ipynb` shows all runs side by side, the curves per sequence-length and noise-level
bucket, and the final model rule by rule. Figure: `docs/figures/training-search.png`.

![F1 and ranking of the schedules and the final run against the sequences seen](figures/training-search.png)

## 6. Using the recipe on the cluster

`experiment=deletion-base` and everything that inherits from it (`deletion-gpu-24h`, `deletion-gpu-check`,
`deletion-laptop`) now carry the recipe. Three things to keep in mind:

* **Run length decides the end point.** On the laptop 600 000 sequences (24 epochs) give F1 ≈ 0.84 and 1.5 M
  (60 epochs) give 0.875, with the ceiling at 0.913. `deletion-gpu-24h` is configured for 300 epochs (7.5 M
  sequences); extrapolated from `lap-01` that leaves a gap of about 0.016.
  **Update 2026-11-24:** that extrapolation was too optimistic. The continuation `lap-long` (`lap-01` trained on
  at lr 1e-4, 4.35 M sequences in all) reaches F1 0.886; against the corrected ceiling of 0.925 the gap went from
  0.050 to 0.039, about (sequences)^(−0.24) in this range. 7.5 M sequences should therefore leave a gap of about
  0.034, not 0.016. What is left are holes that the sampler digs after a wrong deletion, and changing the sampler
  removes more of them than this training did: see `docs/ERROR-CLUSTERS.md`, §8 and §9, and the end of
  `docs/training-search-log.md`.
* **The batch size is different** (128 per GPU instead of 32). In the late phase the progress per sequence did not
  depend on the batch size (§4.6), so the larger batch should cost nothing there. The learning rate was only
  tuned at batch 32: 3e-4 is safe, and with batches of 128 and more a higher rate may be usable — worth one
  comparison run, watching `train/grad_norm_max` and the loss for the spikes of §4.3.
* **The clip value** was chosen from the gradient norm at batch 32 (median ≈ 340). The norm of the averaged
  gradient does not grow with the batch, so 500 remains above it; `train/grad_norm` is logged, check it after the
  first epoch.

To compare runs: `python scripts/compare_runs.py runs/<a> runs/<b> … --out figure.png --table table.md`.
