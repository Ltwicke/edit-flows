# Error clusters in the verdict strings: cascades, categories and what cannot be avoided

*Study of 2026-11-24 on the deletion-only edit flow. Companion notebook: `notebooks/error-clusters.ipynb`
(figures, examples, plain-language captions). Data and scripts: §11.*

The verdict strings of the trained model (`+` correct deletion, `x` wrong deletion, `_` missed insertion, `.`
kept original) show errors in groups: `x_`, `_x`, `xxxx…`, `x+x+x…` and large mixed clusters. Three hypotheses
were put to the test, with the exact grammar of the synthetic data as ground truth:

- **A** A wrong or missed deletion can trigger a local cascade of further errors, because it breaks the pattern
  of the grammar.
- **B** The clusters can be categorised and their dynamics explained from elemental sources (`x`, `x_`, `_x`, …).
- **C** Because the coupling is imperfect, the errors cannot be fully erased, even by a perfectly informed model.

## 1. Results in brief

Unit: wrongly labelled letters (wrong deletions + missed insertions) per 1 000 source letters, on 6 000 held-out
sources of the 60k data set; brackets are 95 % intervals. Two checkpoints of the same run: `lap-01` (the best
checkpoint of the 60-epoch run) and its continuation `lap-long` (174 epochs, three times the training). The
text of this section and of §§5 – 8 quotes `lap-01`; §9 puts both side by side.

| | perfect sampler | `lap-01` | `lap-long` |
|---|---|---|---|
| all errors | 42.3 [41.6, 43.0] | 72.9 [71.6, 74.5] | 65.7 [64.5, 67.1] |
| Z: same string, other label (`x_`, `_x` on identical letters) | 21.3 | 18.9 | 19.7 |
| V: another valid reading (single `x`, single `_`) | 15.4 | 13.7 | 14.7 |
| R: repaired hole (`xxxx`, `x+x+x`, mixed) | 5.6 | 22.5 | 21.0 |
| U: sequence left broken | 0 | 17.9 | 10.4 |
| F1 counted on labels / on strings | 0.925 / 0.969 | 0.875 / 0.919 | 0.886 / 0.931 |

**C is true, and the amount is exact.** A sampler that knows the grammar and the coupling perfectly mislabels
42.3 letters in 1 000. Each letter is mislabelled with probability $2q(1-q)$, $q$ being the exact probability
that it is an insertion; the perfect sampler follows this law to within 1 %. Half of this floor (kind Z) is not
an error of the output: when an inserted letter stands next to an identical original (9.7 % of all insertions)
either copy can be deleted. Counted on the output string, the floor is 17.7. The perfect sampler makes few
holes and never leaves a sequence broken. Step-by-step sampling (+0.8) and not knowing the noise level (+0.2)
cost almost nothing. **The trained model sits on the floor in kinds Z and V; everything it adds is holes
(R and U).**

**A is true: the cascade is real, it is caused by the broken grammar, and it is the correct behaviour of a flow
that can only delete.** Removing one original by hand makes the model delete 2.6 – 3.0 further originals nearby
when the removal breaks a rule, and 0.03 when it does not. A *missed insertion*, the other trigger
named in the hypothesis, starts no cascade: forcing an insertion to stay adds 0.15 wrong deletions, the exchange
partner next to it. A model with exact rates reacts more strongly (3.5)
and thereby repairs the sequence in 99 – 100 % of the cases with exactly the fewest deletions the grammar
allows; the trained model stops early and leaves about half of the damaged places broken. A perfect model with
a deliberately added small defect loses about three and a half letters for every letter it deletes without
reason. The cascade is local (five letters) and slow (tens of Euler steps per letter). In ordinary runs of the
60-epoch model the dynamics add about one fifth of the wrong deletions (38 % of the surplus over the perfect
sampler) and turn isolated mistakes into long holes; the larger part of the surplus (62 %) is originals the
model misjudges in its very first reading of the source. The model goes wrong in about as many places as a
perfect sampler (13.3 against 12.1 per 1 000 letters) but loses twice as many letters per place (3.5 against
1.75).

**B is true for the mechanisms, not for the strings.** Three mechanisms produce every cluster: a relabelling
between identical neighbours (`x_`, `_x`), another valid reading (single `x`, single `_` and their exchanges),
and a hole (a seed and its repair). A grammar-blind analysis of the verdict strings arrived at the same
division. The first two occur in the model at the rate a perfect sampler predicts (0.9 – 1.0× for the simple
patterns); holes occur ten times more often (4.84 against 0.50 hole runs per 1 000 letters) and carry 95 % of
the surplus of wrong deletions. `xxxx` and `x+x+x` are the same object, a contiguous stretch of the target
that is gone. Holes are not a finite list of shapes: they grow letter by letter with a roughly constant
continuation probability.

**More training removes the surplus slowly, and it does not remove the cascade** (§9). The continuation
`lap-long` (three times the training) mislabels 65.7 instead of 72.9 letters per 1 000: 23 % of the surplus over
the perfect sampler is gone, and halving it by training alone would take roughly sixteen times the sequences.
Holes have become rarer (4.8 → 3.6 per 1 000 letters) and are more often repaired to the end (62 % → 72 %), but
a hole still costs the same five originals. The reaction to a forced wrong deletion has become *stronger* (3.2
– 3.5 further deletions, the value of the exact rates): a better model is closer to the ideal delete-only flow,
which cascades. All three verdicts hold for `lap-long` unchanged, and anchoring gains almost as much on it (string
F1 0.931 → 0.954) as on `lap-01`.

**For data with an unknown grammar** (§8): (1) count errors on the output string; (2) bracket the unavoidable
error from the labels (below) and from the model's first reading or from two samples (above); (3) measure the
deletions that the first reading did not ask for; (4) protect the letters the model was sure about in its first
reading ("anchoring"). On held-out sources step 4 lifts string-level F1 from 0.918 to 0.945 (perfect sampler
0.969; `lap-long`: from 0.931 to 0.954) and removes five sixths of the wrong deletions in repaired holes. The
change of sampler gains more than tripling the training did (0.918 → 0.931).

**A correction to earlier documents.** The "best possible" values quoted so far (sampler F1 0.913, decision
0.932) came from a model of the data in which every source letter is an insertion independently. The coupling
drops the insertions into random gaps, which makes a second insertion in the same gap rarer. With this taken
into account the best possible values are **0.925** (sampler) and **0.942** (decision); see the appendix.

### What the clusters look like: four examples from `lap-01`

One column per source letter. `letter`: inserted letters in lower case. `step`: the Euler step (0 – 99) of the
deletion. `model %` / `exact %`: the model's first reading and the exact probability that the letter is an
insertion. `rule broken`: `!` under the last letter of a forbidden window of the output. Below the block, where
shown: the deletions in the order they happened and the number of forbidden windows after each (counted without
the insertions that are removed later).

**Z: same string, other label.** An inserted letter next to an identical original; the model deleted the original copy. Both copies have probability one half; the output is the target.

```
source 2, letters 88-101 of 515; 17% of this source is inserted
  letter         A   T   Q   T   S   B   r   R   I   G   H   K   G   A
  verdict        .   .   .   .   .   .   _   x   .   .   .   .   .   .
  step                                      24                        
  model  %       0   0   0   0   0   0  50  53   0   1   0   0   0   0
  exact  %       0   0   0   0   1   0  50  50   0   0   0   0   0   0
  rule broken                                                         
  cluster                                ^   ^                        
```

**V: another valid reading.** An inserted letter that fits the grammar where it stands and is kept (first block), and an original whose removal leaves a valid sequence and is deleted (second block). The exact probabilities say that both can happen to a perfect sampler.

```
source 3, letters 113-125 of 171; 32% of this source is inserted
  letter         n   L   L   a   G   q   d   S   N   C   E   E   l
  verdict        +   .   .   +   .   +   _   .   .   .   .   .   +
  step           9          19      22                          72
  model  %      95   0   1 100   0 100   0   0   0   0   1   0 100
  exact  %     100   0   0 100   0 100   6   0   0   0   2   1 100
  rule broken                                                     
  cluster                                ^                        

source 4, letters 224-236 of 691; 31% of this source is inserted
  letter         A   Q   A   C   k   q   R   A   R   l   D   E   T
  verdict        .   .   .   .   +   +   x   .   .   +   .   .   .
  step                          15   5   1          30            
  model  %       0   0   8   1  99  99   6   1   2 100   1   2   0
  exact  %       0   0   0   0 100 100  14   0   0 100   0   0   0
  rule broken                                                     
  cluster                                ^                        
```

**R: a repaired hole.** Nothing in the first reading pointed at these letters. One original is deleted, a rule is broken, and further originals follow, tens of steps apart, until no forbidden window is left.

```
source 23, letters 381-397 of 460; 6% of this source is inserted
  letter         J   H   T   Q   T   S   O   F   K   A   A   K   E   N   J   K   A
  verdict        .   .   .   .   .   .   x   x   .   x   x   .   .   .   .   .   .
  step                                  54  48      30   7                        
  model  %       0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  exact  %       0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0   0
  rule broken                                                                     
  cluster                                ^   ^   ^   ^   ^                        
  step  7: deletes A at 391 (ORIGINAL: wrong)  ->  1 forbidden window
  step 30: deletes A at 390 (ORIGINAL: wrong)  ->  1 forbidden window
  step 48: deletes F at 388 (ORIGINAL: wrong)  ->  1 forbidden window
  step 54: deletes O at 387 (ORIGINAL: wrong)  ->  0 forbidden windows
```

**U: left broken.** The same beginning, but the repair was not finished when sampling ended.

```
source 12, letters 254-268 of 609; 41% of this source is inserted
  letter         S   q   m   I   h   g   T   L   B   T   S   O   S   t   Q
  verdict        .   +   +   .   +   +   x   .   x   .   .   .   .   +   .
  step              34  24      52   2  17       5                   9    
  model  %       1  93 100   1 100 100   2   0   1   1   0   0   0 100   0
  exact  %       0 100 100   0 100 100   1   0   3   3   0   0   0 100   0
  rule broken                                        !                    
  cluster                                ^   ^   ^                        
  step  2: deletes g at 259 (inserted: correct)  ->  0 forbidden windows
  step  5: deletes B at 262 (ORIGINAL: wrong)  ->  1 forbidden window
  step  9: deletes t at 267 (inserted: correct)  ->  1 forbidden window
  step 17: deletes T at 260 (ORIGINAL: wrong)  ->  1 forbidden window
  step 24: deletes m at 256 (inserted: correct)  ->  1 forbidden window
  step 34: deletes q at 255 (inserted: correct)  ->  1 forbidden window
  step 52: deletes h at 258 (inserted: correct)  ->  1 forbidden window
```

## 2. Setting and notation

**Data.** A target $z = (z_1,\dots,z_n)$ over 20 letters comes from an order-2 Markov chain with transition
table $P(c \mid a, b)$: after every pair of letters only 5 of the 20 letters have non-zero probability. A random
window of three letters is therefore *allowed* with probability $v = 5/20 = 1/4$. The five allowed letters are
not equally likely (their probabilities are drawn from a Dirichlet(1): median 0.16, between 0.0001 and 0.84).

**Coupling.** The source $x^0$ is the target with $K$ letters added, each letter uniform over the 20. Every
added letter is thrown into one of the $n+1$ gaps of the target, uniformly and independently of the others, so
the number of insertions in one gap is binomial, to a good approximation Poisson with mean $r = K/(n+1)$. The
share of originals $f = n/(n+K)$ is uniform on $[0.5, 0.99]$; $\rho = 1 - f$ is the share of insertions and
$r = \rho/(1-\rho)$ their odds. Every source letter $i$ carries a hidden mark $m_i \in \{0, 1\}$
(1 = inserted).

**Path.** Every inserted letter is removed at its own random time $T$ with $\Pr(T \le t) = \kappa(t)$,
independently of the others; $x^t$ is the target plus the insertions still present. The schedule has the hazard
$h(t) = \dot\kappa/(1-\kappa) = 3e^{1.5t}$, so $\kappa(t) = 1 - e^{-\Lambda(t)}$ with
$\Lambda(t) = 2(e^{1.5t}-1)$ and $\kappa(1) = 0.9991$.

**Model and sampler.** The edit flow learns the rate at which letter $i$ of the current sequence is deleted. The
rate that generates the path is

$$\lambda_t(i \mid x^t) = h(t)\, q_t(i), \qquad q_t(i) = \Pr(m_i = 1 \mid x^t),$$

the hazard times the probability that the letter is a leftover insertion. Dividing the model's rate by the
hazard gives the model's own probability $\hat q_t(i)$; at $t = 0$ this is its **first reading** $\hat q_0$ of
the source. The sampler takes $N = 100$ Euler steps of size $\Delta = 1/N$; in step $k$ every letter still
present is deleted **independently** with probability $\Delta\, h(t_k)\, \hat q_{t_k}(i)$. Insert and substitute
rates are trained towards zero, so the flow can only delete: **a letter that is gone never comes back.**

**Verdicts and clusters.** A source letter is `.` (original, kept), `+` (inserted, deleted), `x` (original,
deleted: wrong deletion) or `_` (inserted, kept: missed insertion). A *cluster* is a maximal group of errors
(`x`, `_`) with at most two kept originals between neighbours, counted in the output; two is the range of the
grammar. For a cluster, $n_x$ and $n_\_$ are its numbers of wrong deletions and missed insertions and
$\Delta n = n_x - n_\_$ is the number of letters the output is shorter than the target.

## 3. What a perfectly informed model does

### 3.1 A perfect flow draws from the posterior

Let $q_i = \Pr(m_i = 1 \mid x^0)$ be the exact probability that source letter $i$ is an insertion, and
$p(m \mid x^0)$ the exact joint distribution of all marks (the *posterior*).

> **Proposition 1.** Suppose that, given the current sequence $x^t$, the marks of its letters do not depend on
> the letters that have already been removed. Then the jump process with the exact rates $h(t)\,q_t(i)$, started
> at $x^0$, deletes a set of letters distributed as a draw from the posterior $p(m \mid x^0)$ (each drawn
> insertion being deleted with probability $\kappa(1)$).

*Proof.* Under the assumption, the true process $(x^t)$ that produced the data is a Markov jump process given
$x^0$: the future depends on the past only through the current sequence and the independent removal times. Its
jump rates are exactly $h(t)\,\Pr(m_i = 1 \mid x^t)$. A Markov jump process is determined by its rates and its
starting point, so simulating these rates from $x^0$ reproduces the law of the true process given $x^0$, whose
end point is "the true insertions removed" with the marks distributed as $p(m \mid x^0)$. $\square$

The assumption holds exactly when the number of insertions between two originals is Poisson: thinning a
Poisson number gives two independent parts, so what has already been removed from a gap says nothing about what
is still in it. This is the coupling used here, up to two details: the total $K$ is fixed, and the model is not
told the noise level, so the number of letters already removed tells it a little. The proposition is therefore
*measured* as well (§5.2): a sampler with exact rates and shrinking step size against the exact posterior
sample.

### 3.2 The error law $2q(1-q)$

A posterior sample $\hat m$ and the truth $m$ are two independent draws from the same distribution
$p(\cdot \mid x^0)$. For every letter this gives

$$\Pr(\texttt{x}) = (1-q_i)\,q_i, \qquad \Pr(\texttt{\_}) = q_i\,(1-q_i), \qquad
\Pr(\text{wrong label}) = 2\,q_i(1-q_i). \tag{1}$$

> **Corollary 2 (the floor).** A perfectly informed *sampler* mislabels $\sum_i 2q_i(1-q_i)$ letters in
> expectation, half of them wrong deletions and half missed insertions; its precision and recall are both
> $\sum q_i^2 / \sum q_i$. A perfectly informed *decision* (delete iff $q_i > 1/2$) mislabels
> $\sum_i \min(q_i, 1-q_i)$, between half of and all of the sampler's number.

Two further consequences are used below. First, the same exchangeability holds jointly: the pattern of errors of
a perfect sampler in a neighbourhood is the pattern of differences between two posterior draws, so **errors of a
perfect sampler are clustered wherever the posterior correlates neighbouring marks**. Clustering alone is not
evidence of a cascade. Second, for a perfect sampler "sample against truth" and "sample against another sample"
have the same distribution, which can be tested without knowing the grammar (§8).

### 3.3 Which answers are possible at all: the odds of an alternative reading

A *reading* is a choice of marks: which letters of the source are taken to be insertions. Its posterior
weight is (prior of the gap counts) × $20^{-\#\text{insertions}}$ × (chain probability of what is left). For a
reading $m'$ compared with the true reading $m$, when every gap holds at most one insertion in both:

$$\frac{p(m' \mid x^0)}{p(m \mid x^0)} \;=\; \Big(\frac{r}{20}\Big)^{\Delta n}\;
\frac{P_{\text{chain}}(\text{output of } m')}{P_{\text{chain}}(\text{target})}, \qquad \Delta n = n_x - n_\_ . \tag{2}$$

(The $j$-th insertion in the same gap costs $r/j$ instead of $r$: several insertions in one gap are rarer than
independent marks would make them. The exact posterior used below, `q_gap`, takes this into account.)
Only the windows that touch the cluster differ between numerator and denominator. Three things follow.

1. **A reading whose output breaks a rule has weight zero.** A perfect sampler never returns a sequence with a
   forbidden window, whatever else it gets wrong.
2. **A reading that produces the same string as the target has odds exactly 1** ($\Delta n = 0$, same chain
   probability). The typical case is a *twin*: an inserted letter next to an identical original. Both copies
   have $q = 1/2$, and any sampler deletes the "wrong" copy half of the time. The output is correct; only the
   labels disagree. This is kind **Z**.
3. **Every further original that an alternative deletes costs a factor $r/20$ times a ratio of chain
   probabilities.** Averaged over the data, a single original whose removal leaves a valid sequence has odds of
   about $r/7$ of being read as an insertion. So alternatives that remove one original and leave a valid
   sequence (kind **V**, single `x`) have small but non-zero probability, and alternatives that remove two or
   three (a *hole*, kind **R**) are rarer by such a factor each. The reverse case, an inserted letter that
   happens to fit the grammar ($\Delta n = -1$), is kept about as often as it is deleted (kind **V**, single
   `_`). All of these grow with the noise level through $r$.

Equation (2) is the whole "static" theory of error clusters: a perfect sampler produces exactly the clusters
that are alternative valid readings, with frequencies given by (2).

### 3.4 How a letter-by-letter sampler produces a joint answer: the cascade

The sampler decides letter by letter, yet a reading such as "these two adjacent letters are both insertions" is
a joint statement. In the exact flow this is resolved in time. While both letters are present, each has a small
probability $q_t$ of being an insertion (the probability of the joint reading). The moment one of them is
deleted, the sequence can only be completed to a valid one by deleting the other as well: its $q_t$ jumps to
almost 1 and it follows. **The jump of the neighbours' rates after a deletion is the mechanism by which
independent draws realise a correlated answer.** In the exact flow in continuous time it produces precisely the
holes that (2) allows, no more.

The same mechanism turns any *unwarranted* deletion into several. Suppose an original is removed that belongs
to no valid alternative reading (a **seed**: from a double deletion within one Euler step, from a small
spurious rate of the trained network, or from a misjudged letter). Then:

- The two windows across the gap are both allowed only with probability about $v^2 = 1/16$. Otherwise the
  current sequence contains a forbidden window: it is no longer "target plus insertions" for any target.
- The only way a delete-only flow can make it valid again is to delete more. The posterior over "which letters
  are leftover insertions", applied to the broken sequence, puts its weight on the cheapest sets of letters
  whose removal restores validity, the **minimal repairs**, by the same factor $r/20$ per letter as in (2).
- Each letter of a minimal repair is then deleted at rate close to $h(t)$. If time remains, the hole is closed
  and the sequence is valid but shorter (kind **R**); if sampling ends first, a forbidden window is left
  (kind **U**).

**The size of the repair is a property of the grammar.** For a contiguous hole of $\ell$ letters containing the
seed there are $\ell$ placements, each valid with probability about $v^2$, so

$$\Pr(\text{hole} > L \text{ letters}) \approx (1 - v^2)^{L(L+1)/2}, \tag{3}$$

with median 5 and mean 5.0 for $v = 1/4$; deleting on one side only would instead give a geometric law with
mean 16. Repairs need not be contiguous, which makes them a little cheaper. Evaluated exactly on 120 000 random
removals from the held-out targets (`scripts/errors/repair_law.py`): the gap is visible in 92.2 % of removals
(prediction $1 - v^2 = 93.8$ %), the smallest repair leaves a hole of **4.1 letters on average (median 4), the
seed included**, 72 % of the smallest repairs are contiguous, and repairs restricted to contiguous holes follow
(3) (mean 4.9).

![errors-repair-law](figures/errors-repair-law.png)

*The grammar alone. Left: after one letter is removed from a correct sequence, how many of the two windows across the gap are forbidden. Right: how many letters are missing in the end if the damage is repaired with the fewest deletions; the smallest repair in the real grammar, the same restricted to contiguous holes, the closed form (3), and one-sided deletion.*

**Predictions that can fail.** (i) Removing an original raises the model's suspicion of its neighbours if and
only if the removal breaks a rule. (ii) The extra deletions equal a minimal repair in most cases, so one seed
costs about three further letters. (iii) A model with exact rates reacts the same way: the cascade is the
correct reaction of a delete-only flow to an earlier mistake, not a defect of the network. (iv) What differs
between a perfect and a trained model is the number of seeds, not the reaction to them. These are tested in §6.

## 4. Data, samplers and instruments

**Sources.** 6 000 held-out targets of `data/synthetic/targets-60k.txt` (3 000 validation, 3 000 test), each
with fresh insertions from the coupling: 2.52 million source letters, 28.2 % of them inserted
(`runs/error-study/sources.npz`). Tuned quantities were tuned on sources 0 – 2999 and are reported on
3000 – 5999. Intervals are 95 % bootstrap intervals over sources (1 000 resamples), because the letters of one
source are dependent. Unit, unless stated otherwise: **wrongly labelled letters (wrong deletions + missed
insertions) per 1 000 source letters**.

**Samplers compared on these sources.**

| name | what it is | file |
|---|---|---|
| perfect sampler | one exact draw from the posterior $p(m \mid x^0)$ under the true grammar and the coupling's own way of placing insertions; no time axis | `g.npz` |
| perfect sampler, simpler prior | the same with every letter an insertion independently (the hidden-Markov model of `editflows/exact.py`) | `ffbs.npz` |
| exact rates, $N$ steps | the Euler sampler of the edit flow with exact rates $h(t)\,q_t$ instead of learned ones (simpler prior, noise level known) | `i2-<N>.npz` |
| exact rates, noise level estimated | the same, the noise level estimated from the source | `i3-100.npz` |
| exact rates with a leak | the same with a deliberate defect: no $q$ is taken below a small constant | `i2-leak<c>.npz` |
| trained model | the network, standard sampler, 100 steps | `runs/<run>/errors/m100.npz` |

The perfect sampler never looks at a trained model. Its posterior predicts the insertion labels with log loss
0.066 (the simpler prior: 0.074, the trained model's first reading: 0.123) and is calibrated in every probability
bin, which is the direct evidence that it is the right reference.

**Instruments** (new files, the edit flow itself is untouched): `editflows/errors.py` (verdicts, clusters and
their kinds, break size, minimal repair, string-level comparison, a deletion-only Euler loop that records the
step of every deletion and the model's probability for every letter, with common random numbers and
interventions), `editflows/exact.py` (exact posterior, exact joint sample, exact-rate Euler sampler on the GPU),
`scripts/build_error_corpus.py`, and the analyses in `scripts/errors/`. The recording loop reproduces the
repository's `EditFlow.sample_euler` within sampling error (precision 0.845 – 0.846 against 0.849 – 0.851 on 192
sources; insert and substitute events: 1 in 192 sources).

**Kinds of clusters, from ground truth.** With O the output and T the target around a cluster:

| kind | definition | is the output wrong? |
|---|---|---|
| **Z** same string, other label | O equals T letter for letter | no |
| **V** other valid reading | O differs from T, no rule broken, not a hole | yes, undetectably |
| **R** repaired hole | no rule broken, at least two wrong deletions and more wrong deletions than missed insertions | yes |
| **U** left broken | a forbidden window of the output touches the cluster | yes, visibly |

The results below are stable when the gap that defines a cluster is varied from 1 to 3 (model: R 22.0 – 23.0,
U 16.2 – 18.6).

## 5. Hypothesis C: errors that a perfectly informed model makes too

### 5.1 The floor

The exact posterior alone fixes what no sampler and no decision rule can beat on these sources:

| | wrongly labelled letters per 1 000 | label F1 |
|---|---|---|
| perfect *sampler*: $\sum 2q(1-q)$ | **42.3** | **0.925** |
| perfect *decision* (delete iff $q > 1/2$): $\sum \min(q, 1-q)$ | 32.6 | 0.942 |

The realised perfect sampler makes 42.3 [41.6, 43.0], i.e. 1.000 [0.993, 1.008] times the law (1), and follows
it bin by bin: an original with posterior $q$ is deleted with frequency $q$ over six orders of magnitude
(figure below). **Hypothesis C is true: the errors cannot be fully erased, and the amount is known
exactly.**

![errors-law-lap-01](figures/errors-law-lap-01.png)

*The law (1). Originals (left) and insertions (right) grouped by their exact probability q; y-axis: how often they were deleted or kept. The perfect sampler lies on the diagonal; the trained model deletes originals that are certainly original.*

### 5.2 Step-by-step sampling and the unknown noise level cost almost nothing

On common sources, each step relative to the line above:

| step | sources | all | Z | V | R | U |
|---|---|---|---|---|---|---|
| perfect sampler | 6 000 | 42.3 [41.6, 43.0] | 21.3 | 15.4 | 5.6 | 0 |
| + simpler prior | 6 000 | +6.3 [5.8, 6.7] | +1.1 | +0.9 | +4.4 | 0 |
| + 100 Euler steps with exact rates | 2 000 | +0.8 [0.0, 1.5] | −0.5 | −0.9 | +1.8 [1.1, 2.5] | +0.5 |
| + noise level estimated | 1 000 | +0.2 [−0.9, 1.2] | 0.0 | 0.0 | +0.4 | −0.2 |
| + learned instead of exact rates (`lap-01`) | 1 000 | +22.9 [20.9, 24.8] | −2.7 | −2.0 | +10.7 [9.2, 12.1] | +16.9 [15.5, 18.3] |

With the step size going to zero the exact-rate sampler converges to the exact sample of its own prior
(difference −0.1 [−1.4, +1.3] at $h \to 0$): Proposition 1 holds within the measurement error. (Both
samplers of this test use the simpler prior, under which the assumption of the proposition is violated more
than under the coupling's Poisson-like gaps, so the test is conservative.) One hundred Euler
steps cost about one letter in a thousand, mostly through *double deletions* (both copies of a twin deleted in
the same step, probability about $\Delta \cdot \mathbb E[h]/4 \approx 1.1$ % per twin pair), each of which
starts a hole.

![errors-budget-lap-01](figures/errors-budget-lap-01.png)

*The error budget by kind of cluster for the ladder of samplers on common sources.*

### 5.3 What the floor consists of

| kind | perfect sampler | 60-epoch model `lap-01` | model − perfect |
|---|---|---|---|
| Z same string, other label | 21.3 | 18.9 | −2.4 |
| V other valid reading | 15.4 | 13.7 | −1.7 |
| R repaired hole | 5.6 | 22.5 | +16.9 [16.2, 17.5] |
| U left broken | 0 | 17.9 | +17.9 [17.3, 18.5] |
| **all** | **42.3** | **72.9** [71.6, 74.5] | **+30.7** [29.7, 31.6] |

- **Half of the floor is not an error of the output (kind Z).** 9.7 % of the insertions equal the nearest
  original letter (7.5 % directly adjacent, 2.3 % behind other insertions); prediction for "equal to a
  neighbour" $1 - (19/20)^2 = 9.75$ %. Both copies then have posterior close to 1/2 and every sampler deletes
  the "wrong" one about half of the time (45 – 52 % for the perfect sampler and for the model alike). In `x_` and
  `_x` clusters of the model the two letters are identical in 89.5 % [88.9, 90.0].
- **V** is the lone `_` (an inserted letter that fits the grammar where it stands) and the lone `x` (an original
  whose removal leaves a valid sequence), plus swaps of different letters. The 2q(1−q) law makes the two equally
  frequent, as observed.
- **R in the perfect sampler** (5.6) are holes that happen to be valid readings; by (2) they become rarer by a
  roughly constant factor with every further original (0.40 per letter, mean hole 2.7 letters).
- **U never occurs** in a perfect sampler.

A perfect sampler therefore makes 58 % of the model's label errors (78 %, 76 %, 65 % and 53 % at less than
10 %, 10 – 20 %, 20 – 35 % and 35 – 50 % insertions), and the model has **no** excess in Z and V: everything it
adds is holes. The model's surplus over the perfect sampler grows from +2.2 per 1 000 letters below 10 % noise
to +58.6 at 35 – 50 %, and it is in kinds R and U at every cluster gap from 1 to 4.

### 5.4 Counting the output instead of the labels

If the output is compared with the target as a string (how many letters must be removed or added: an LCS
alignment, which needs neither labels nor grammar), kind Z disappears:

| | label F1 | string F1 | output exactly right |
|---|---|---|---|
| perfect sampler | 0.925 | 0.969 | 15.3 % |
| perfect decision, each letter | 0.942 | 0.965 | |
| 60-epoch model `lap-01` | 0.875 | 0.919 | 10.0 % |

Scored on the string, a perfect sampler makes 17.7 errors per 1 000 letters and the model 47.0: the perfect
sampler accounts for 38 % of the model's *real* errors, not 58 %. The label-level floor overstates how close the
model is.

## 6. Hypothesis A: does a wrong deletion trigger a local cascade?

Clustering alone does not answer this: in the perfect sampler, which has no dynamics at all, two originals next
to each other in the target are already wrongly deleted together 2.8 times more often than independence would
give (odds ratio at distance 1, source held fixed). A cascade is a statement about cause: a deletion changes what
happens to its neighbours afterwards.

### 6.1 Intervention: remove one original by hand

*Design.* Take the state the flow would be in at time $t_0$ (the source with each insertion removed with
probability $\kappa(t_0)$), remove one original letter, and compare with the untouched state. Sites are
stratified by **break size** $b \in \{0,1,2\}$: the number of the two windows across the gap that become
forbidden. $b = 0$ is the placebo: a letter is missing and all positions have shifted, but no rule is broken.
Sites have no leftover insertion within three letters. Sampling after the removal uses common random numbers, so
the two runs differ only through the removal (without an intervention, 0 letters differ).

*One forward pass* (800 sites per cell, `lap-01`). Sum over the 20 neighbours of the change of the model's
probability $\hat q$, in letters:

| $t_0$ | $b = 0$ (placebo) | $b = 1$ | $b = 2$ | ideal model, $b = 1$ / $b = 2$ |
|---|---|---|---|---|
| 0 | +0.014 [0.004, 0.024] | +1.19 [1.15, 1.23] | +1.75 [1.72, 1.79] | +3.2 / +3.6 |
| 0.9 | +0.002 | +0.66 [0.62, 0.69] | +1.21 [1.17, 1.24] | +3.2 / +3.4 |

*Continued sampling* (200 sites per cell). Further wrong deletions within ten letters of the forced one:

| $t_0$ | $b = 0$ | $b = 1$ | $b = 2$ |
|---|---|---|---|
| 0 | 0.03 [−0.03, 0.11] | 2.56 [2.24, 2.92] | 3.02 [2.79, 3.25] |
| 0.3 | 0.02 | 2.44 | 2.98 |
| 0.6 | 0.01 | 1.64 [1.44, 1.84] | 2.23 [2.06, 2.42] |
| 0.9 | 0.00 | 0.53 [0.42, 0.63] | 1.14 [1.02, 1.26] |

At $t_0 = 0$ at least one further wrong deletion follows in 4 % / 88 % / 100 % of the cases. The effect is
local (96 – 100 % of the new deletions lie within five letters; 62 – 81 % of the cascades are one contiguous
hole) and of the same size in thirds of noise level, sequence length and position. Over all sites, including
those next to leftover insertions, one forced wrong deletion adds 2.39 [2.13, 2.68] wrong deletions. Next to a
leftover insertion the break has to be counted among the originals alone: a removal that leaves a valid
sequence only because an insertion stands in for the missing letter is no placebo (1.29 [0.79, 1.82] further
wrong deletions), one that leaves the originals valid is (0.09 [0.00, 0.19], n = 221).

**A removal that breaks the grammar causes two to three further wrong deletions; the same removal without a
broken rule causes none. Hypothesis A is confirmed, and its stated reason, the pattern break, is the cause.**

![errors-suspicion](figures/errors-suspicion.png)

*One forward pass after removing an original: change of the probability 'this letter is an insertion' for the ten letters on each side, by break size. Top: trained model. Bottom: ideal model (exact posterior). Columns: time of the removal.*

### 6.2 The cascade is the correct reaction, and the trained model under-reacts

The same forced removals were given to the sampler with exact rates (150 sites per cell):

| $t_0$ | further wrong deletions, exact rates ($b=1$ / $b=2$) | trained model | neighbourhood valid at the end, exact | trained model |
|---|---|---|---|---|
| 0 | 3.45 / 3.55 | 2.58 / 3.12 | 99 – 100 % | 55 – 61 % |
| 0.6 | 3.33 / 3.37 | 1.66 / 2.25 | 93 – 95 % | 36 – 52 % |
| 0.9 | 2.21 / 2.65 | 0.55 / 1.15 | 33 – 44 % | 17 – 19 % |

A perfectly informed delete-only flow cascades **more**: its one-pass reaction equals the minimal repair
(1.0, 2.0, 3.0, 4.0 letters of summed probability where 1, 2, 3, 4 deletions are needed), and its sampled
cascade is exactly a minimal repair in 98 % of the cases at $t_0 = 0$ and 92 % at $t_0 = 0.6$. The trained model
adds 0.9 – 1.5 letters of suspicion whatever the repair needs, completes exactly the minimal repair in about
half of the cases with time left (51 % at $t_0 = 0$, 45 % at 0.6), makes fewer deletions in 33 – 51 % and more
in 4 – 16 %, and leaves 42 % ($t_0 = 0$) to 82 % ($t_0 = 0.9$) of the damaged neighbourhoods with a forbidden
window. These are the clusters of kind U. States with a missing original never occur in training; the network's
reaction to them is an extrapolation that goes in the right direction and stops short. Prediction (iv) of §3.4
therefore fails: a trained and a perfect model differ not only in the number of seeds but also in the reaction
to them.

![errors-interventions](figures/errors-interventions.png)

*Continued sampling after the forced removal, with common random numbers. Top: further wrong deletions within ten letters. Bottom: share of neighbourhoods that are valid at the end. Blue: trained model; orange: exact rates.*

*The time scale.* A letter of a repair is deleted at rate about $h(t)$, i.e. after about $1/h$ = 8 to 33 Euler
steps. The first further deletion comes after a median of 15 / 6 / 3 steps for $t_0$ = 0 / 0.6 / 0.9, and
neighbouring wrong deletions of a hole lie about 24 steps apart and share a step in only 1 % of the cases. The
cascade is a slow repair, not a domino; a seed that comes late cannot be repaired in the time that is left.

### 6.3 The mirror: a missed insertion does not start a cascade

Hypothesis A also names the missed insertion as a possible trigger. The mirror experiment forces an inserted
letter to stay for the whole run (100 sites per stratum, from $t_0 = 0$, common random numbers) and counts the
change in wrong deletions within ten letters:

| exact probability of the insertion | further wrong deletions | wrong deletion directly beside it, free run → forced |
|---|---|---|
| evident, $q \ge 0.95$ | +0.14 [−0.02, 0.29] | 12 % → 14 % |
| $0.6 \le q < 0.95$ | +0.29 [0.09, 0.52] | 41 % → 52 % |
| ambiguous, $q < 0.6$ | +0.11 [−0.04, 0.27] | 55 % → 77 % |

In the natural mix of insertions the effect is +0.15 [0.01, 0.27] wrong deletions, and what is added is the
letter directly beside the forced one: the exchange partner of an ambiguous insertion (`x_`, `_x`), not a hole.
**A missed insertion does not trigger a cascade.** The asymmetry has a simple reason: a sequence with an extra
letter is "target plus a leftover insertion", exactly the kind of state the flow is trained on, and it calls for
nothing but the deletion of that letter. A sequence with a missing letter is not such a state for any target,
and can only be explained by declaring further letters to be insertions.

### 6.4 The amplification, measured on a perfect model with a known defect

The exact-rate sampler was run with a *leak*: no letter's $q$ is taken below a constant $c$, which deletes
letters without reason at a known rate while the reaction to a broken sequence stays exact. Against the same
sampler without the leak (500 sources):

| leak $c$ | letters the leak itself deletes, per 1 000 | additional wrong deletions, per 1 000 | wrong deletions per seed |
|---|---|---|---|
| 0.0003 | 1.5 | 5.0 | 3.36 [2.55, 4.12] |
| 0.001 | 5.0 | 16.6 | 3.35 [3.04, 3.64] |
| 0.003 | 14.8 | 49.7 | 3.37 [3.24, 3.50] |

**Every unwarranted deletion costs about three and a half letters, independently of how many there are**: 3.36
per seed if the seeds are taken as the expected number of leak deletions (the table), 3.71 [3.58, 3.84] if the
leak deletions that actually happened are counted (the leak acts only while a letter is present; 90 % of the
expected number). That is close to the 4.1 letters of a complete minimal repair; the difference is seeds that
come too late to be repaired (the leak's seeds fall at a median step of 67 – 70) and remain as kind U
(0.7 → 1.7 → 4.7 → 13.7 per 1 000). The forced removals of §6.2 predict 3.6 for seeds at these times. (The
three leak runs share their random numbers, so the agreement between the three sizes is not three independent
confirmations.) A delete-only flow multiplies its mistakes by more than three however good it is otherwise.

![errors-leak](figures/errors-leak.png)

*A perfect model with a known defect. Left: additional wrong deletions against the letters the leak itself deletes. Right: errors by kind for the three leak sizes.*

### 6.5 The same in ordinary sampling runs

Without any intervention, from the model's own runs with the probability of every letter logged at every step
(1 000 sources), comparing with matched letters at the same step that had no deletion nearby: in the step after
an isolated wrong deletion the direct original neighbour's $\hat q$ changes by +0.22 [0.20, 0.24] ($b = 2$,
n = 1 365), +0.10 [0.09, 0.11] ($b = 1$, n = 1 776) and −0.012 [−0.016, −0.008] ($b = 0$, n = 2 531); after a
correct deletion by −0.015. The contrast survives stratification by the time of the event, the probability of
the deleted letter, the probability of the neighbour and the presence of insertions nearby (+0.104
[0.086, 0.123] and +0.230 [0.204, 0.257] against $b = 0$), and nothing happens one step *before* the event. For
neighbours that were unsuspected before ($\hat q < 0.03$) the rise is +0.25 ($b = 1$) and +0.40 ($b = 2$);
after a forced removal of a random original it is +0.35 and +0.57, for the exact posterior +0.55 and +0.67. At
distance 2, 3 and 6 the rise is +0.08, +0.045 and +0.012: the reach of a grammar that looks two letters back.
The rise does not fade (+0.24 after 20 steps).

![errors-event-study](figures/errors-event-study.png)

*Ordinary sampling runs: change of a neighbour's probability in the step after a deletion, relative to matched letters without a deletion nearby, by distance and by what was deleted.*

With the source held fixed and several sampling runs per source (Mantel–Haenszel odds ratio across runs,
stratified by source and letter pair, so that everything fixed by the source cancels), the odds ratio for two
originals adjacent in the target to be wrongly deleted in the same run is

| | odds ratio, distance 1 | distance 2 |
|---|---|---|
| perfect sampler | 2.78 [2.55, 3.03] | 2.94 [2.65, 3.24] |
| exact rates, 100 steps | 4.82 [4.50, 5.14] | 4.34 [4.04, 4.65] |
| trained model `lap-01` | 9.40 [9.00, 9.81] | 7.48 [7.19, 7.79] |

The pooled value is higher for the model up to distance 8. It must be read with care: among originals of equal
ambiguity the coupling is *not* stronger in the model (two ambiguous originals: model / perfect sampler 0.99
[0.90, 1.08]; two clear originals: odds ratios of 27 to 750 in all three samplers, because a clear original is
wrongly deleted only as part of a group). The pooled excess reflects that the model wrongly deletes clear
originals 7.2 times per source where the perfect sampler does so 0.13 times.

![errors-odds-ratio](figures/errors-odds-ratio.png)

*How strongly the wrong deletions of two originals come together in one sampling run, source held fixed (left), and relative to the perfect sampler (right).*

### 6.6 How much of the trained model's errors is cascade

Wrong deletions per 1 000 letters of `lap-01`, in three layers:

| | wrong deletions | missed insertions | both |
|---|---|---|---|
| a perfect sampler (sum of the exact $q$) | 21.1 | 21.1 | 42.2 |
| what the model's first reading asks for ($\kappa(1)\sum \hat q_0$) | 36.3 | 36.6 | 72.9 |
| what the sampler does | 45.8 | 27.2 | 72.9 |

- **62 % [61, 63] of the model's surplus of wrong deletions is already in its first reading** of the untouched
  source: originals it misjudges before any dynamics.
- **Sampling adds 9.4 [9.0, 9.9] wrong deletions per 1 000 letters**: 21 % of all wrong deletions, 38 % of the
  surplus. It removes the same number of missed insertions (as the sequence gets cleaner the model finds
  insertions it missed at first), so the label errors in total do not change.
- What sampling adds is long holes. An independent draw from the first reading would put 1.4 wrong deletions
  per 1 000 letters into runs of four or more consecutive originals; the sampler puts 15.3 there.
- The belief added to originals in the step right after a wrong deletion within 2 (10) letters sums to 6.8 (9.8)
  per 1 000 letters, 15 % (21 %) of the wrong deletions. By the strictest count, 11.9 % [11.3, 12.4] of the wrong
  deletions hit a letter that became suspicious in one step ($\hat q$ from 0.04 to 0.72) right after a wrong
  deletion within two letters, and was deleted a median of 12 steps later; 7.5 % hit letters that were never
  suspicious.
- The model goes wrong in about as many *places* as a perfect sampler, but loses more letters per place:

| | places with a wrong deletion, per 1 000 letters | wrong deletions per place |
|---|---|---|
| perfect sampler | 12.1 | 1.75 |
| exact rates, 100 steps | 12.5 | 2.09 |
| an independent draw from the model's first reading | 14.0 | 2.60 |
| trained model, sampled | 13.3 | 3.45 |

![errors-first-reading](figures/errors-first-reading.png)

*Perfect sampler, the model's first reading (letters drawn independently) and the model after 100 steps. Left: wrongly labelled letters. Right: wrong deletions split into the first one of a neighbourhood and further ones.*

In ordinary runs one wrong deletion is followed by 0.47 [0.42, 0.51] further ones on average, much less than
after the forced removals of §6.1. The main reason is the mix of sites: 36 % of the model's own wrong deletions
leave a valid sequence (they are the alternative readings and twin swaps of §5, with nothing to repair), against
8 % of random removals; for $b = 2$ the follow-up is 0.95, and the reaction is somewhat weaker than after a
forced removal (previous section).

![errors-origin](figures/errors-origin.png)

*Where the model's wrong deletions come from: by how the letter became suspicious (left) and by the model's first reading (right).*

The sampler is nevertheless worth its cost. Compared with an independent draw from the first reading it makes
far fewer *string* errors (47.0 against 59.4 per 1 000 letters), because it decides coherently (of two identical
neighbours it deletes exactly one) and repairs what it breaks (kind U: 17.9 against 57.4).

**Summary for A.** The cascade exists, is caused by the broken grammar, is local (five letters), slow (tens of
steps) and is what an ideal delete-only flow must do. A missed insertion does not start one. In the 60-epoch
model the dynamics add about one fifth of the wrong deletions and 38 % of the surplus over the perfect sampler,
and they are what turns isolated mistakes into long holes; the larger part of the surplus is originals that the
model misjudges in its first reading.

## 7. Hypothesis B: can the clusters be categorised and explained from elemental sources?

### 7.1 A bottom-up description agrees with the theory

An analysis that was not allowed to use the grammar (`scripts/errors/patterns.py`; only verdicts, letters,
labels) searched for the simplest description of the clusters. It arrived at eight categories defined by two
numbers, the wrong deletions $n_x$ and missed insertions $n_\_$ of a cluster, and by whether output and target
are the same string. That is the quantity $\Delta n = n_x - n_\_$ of equation (2). Clusters per 1 000 source
letters on the reporting half (3 000 sources):

| category | $\Delta n$ | typical strings | model `lap-01` | perfect sampler | ratio |
|---|---|---|---|---|---|
| relabelling, same string | 0 | `x_`, `_x`, `x+_` | 8.73 | 9.87 | 0.89 |
| exchange 1 : 1, strings differ | 0 | `x_`, `_x` | 1.14 | 1.17 | 0.98 |
| exchange k : k | 0 | `x_x_`, `_xx_` | 0.80 | 0.59 | 1.35 |
| lone missed insertion | −1 | `_` | 2.20 | 2.18 | 1.01 |
| more `_` than `x` | ≤ −1 | `__`, `_x_` | 1.45 | 1.43 | 1.01 |
| lone wrong deletion | +1 | `x` | 2.22 | 2.16 | 1.03 |
| one net hole with company | +1 | `x_x`, `xx_` | 1.52 | 0.95 | 1.60 |
| **hole run** | ≥ +2 | `xx`, `xxxx`, `x+x+x`, the large mixed clusters | **4.84** [4.67, 5.00] | **0.50** [0.46, 0.55] | **9.6** |

(The exact-rate sampler makes 1.40 [1.31, 1.50] hole runs.) The cross-tabulation with the kinds of §4 is clean:
"same string" is exactly Z; the lone and exchange categories are V (75 – 95 %, the rest U); the hole categories
are R (63 – 79 %) and U.

![errors-categories](figures/errors-categories.png)

*The eight grammar-free categories: error letters per 1 000 source letters for the trained model and the perfect sampler. Dark: wrong deletions; light: missed insertions.*

The five patterns seen in the verdict strings, in this light:

| pattern | what it is | per 1 000 letters: model / perfect sampler |
|---|---|---|
| 1 `x_`, 2 `_x` | in 9 of 10 cases a twin: an inserted letter next to an identical original, the "wrong" copy deleted; the output is right | 3.5 – 3.7 / 4.0 – 4.1 (0.9×) |
| 3 `xxxx…` | a hole: a stretch of the target that is gone | `xxx` or longer: 1.31 / 0.06 (22×) |
| 4 `x+x+x…` | the same hole, with correctly deleted insertions between the originals; in target coordinates it is `xxx` | 1.50 / 0.005 (300×); three or more consecutive originals in target coordinates: 4.26 / 0.45 (9.5×) |
| 5 mixed, e.g. `+x+x+xxxx++x+x_+x+` | a hole in a stretch with many insertions, with kept insertions standing in for deleted originals | clusters with `x`, `_` and `+`: 7.41 / 4.38 (1.7×) |

### 7.2 The elements

Every cluster is produced by one of three mechanisms:

1. **Relabelling** ($\Delta n = 0$, same string): two deletion sets give the same output. Element `x_` / `_x`.
   Probability 1/2 by symmetry; frequency fixed by how often an inserted letter equals a neighbour. Not an
   error of the output. Irreducible for any sampler; removed by counting strings.
2. **Another valid reading** (strings differ, no rule broken): elements `_` (an insertion that fits), `x` (an
   original that can be left out), and their exchanges. Probabilities given by (2). Irreducible; a perfect
   sampler makes exactly as many as the model.
3. **A hole** ($\Delta n \ge 2$): a seed (an original deleted without the grammar allowing it) followed by the
   repair cascade of §6. This is the only mechanism that the trained model has in excess (95 % [94, 97] of its
   surplus of wrong deletions lies in hole runs).

So B holds in the following sense: the *mechanisms* are few and each has an elemental pattern (`x_`/`_x`, `x`,
`_`, and seed + repair); five of the eight categories occur at the rate a perfect sampler predicts (0.89 – 1.03),
two are moderately more frequent (exchanges of several letters 1.35, single net holes 1.6), and hole runs are
ten times more frequent. It fails in one respect: the verdict *strings* of holes are not a closed alphabet.
Twelve shapes describe 89 % of the model's clusters as at most two shapes, but only 68 % of its error letters;
a hole behaves like a process, continuing by one more original with a roughly constant probability (0.57 – 0.62
in the model at every length).

### 7.3 How long holes are

Number of wrongly deleted originals per hole: geometric at every rung, with a factor per further original of
0.40 (perfect sampler), 0.55 (exact rates) and 0.69 (model; mean hole 2.7, 3.2 and 4.2 letters). For the perfect
sampler the factor grows with the noise odds as $r^{0.75}$ [0.58, 1.03], as (2) says for a static alternative
reading; for the model and for the exact-rate sampler it is almost independent of the noise level ($r^{0.18}$,
$r^{0.23}$): their holes grow by repair, not by prior odds.

![errors-run-lengths](figures/errors-run-lengths.png)

*Runs of consecutive originals that were all deleted (target coordinates), by length; dotted: the same number of wrong deletions scattered at random within each source.*

The closed form (3) for contiguous repairs does **not** describe the holes of the trained model, which are
smaller (mean 3.2 letters after a forced removal at $t_0 = 0$, 2.5 at 0.6, 1.7 at 0.9, against 4.1 for the
minimal repair), because the model stops repairing early (§6.2). It describes what the grammar demands, and the
exact-rate sampler delivers it (98 % exact minimal repairs).

## 8. A solution for C when the grammar is not known

On real data the posterior cannot be computed and clusters cannot be typed. What exists for any data under this
coupling is: the source, the target, the insertion labels, the model's first reading $\hat q_0$ (one forward
pass) and samples. The four steps below use only these; the grammar was used only to check them
(`scripts/errors/solutions.py`). Numbers are for the 60-epoch model `lap-01`; where something was tuned it was
tuned on sources 0 – 2999 and is reported on 3000 – 5999.

### 8.1 Count the string, not the labels

Compare output and target by their longest common subsequence: the letters of the target that are missing from
the output are wrong deletions, the letters the output has too many are missed insertions. Any deletion set that
yields the same output is then the same answer, and the relabellings (kind Z) vanish: 36 % of the model's and
58 % of the perfect sampler's label errors leave the right string. F1 rises from 0.875 to 0.919 for the model
and from 0.925 to 0.969 for the perfect sampler. This is the number to report; the label-level number mixes
real errors with coin flips between identical letters.

### 8.2 Bracket the unavoidable part

Let $I = \sum_i 2q_i(1-q_i)$ be the label errors of a perfect sampler (unknown without the grammar).

- **Lower bound, from the labels alone.** Count the letters for which another deletion set produces the same
  target (in the simplest case an inserted letter next to an identical original). Each such letter is a coin
  flip for every sampler. Here: 21.5 per 1 000 from identical neighbours, 25.6 from all deletion sets that give
  the target.
- **Upper bound from the first reading.** With $y_i$ the label,
  $\mathbb E(\hat q_0 - y)^2 = \mathbb E(\hat q_0 - q)^2 + \mathbb E\,q(1-q)$:
  the Brier score of the model's first reading is the unavoidable part plus the model's distance to the truth.
  So $2 \sum_i (\hat q_{0,i} - y_i)^2$, or equivalently $\sum 2\hat q_0(1-\hat q_0)$ after calibrating
  $\hat q_0$ on held-out labels, is an upper bound on $I$. Here: 74.8 [72.7, 77.0].
- **Upper bound from two samples.** Draw two samples per source. With $E$ the error of a sample against the
  labels and $D$ the disagreement between the two samples, $2E - D = I + 2\sum_i (s_i - q_i)^2 \ge I$, where
  $s_i$ is the sampler's deletion frequency of letter $i$. Here: 61.4 [57.3, 65.4].

The truth, 42.4, lies inside the bracket [25.6, 61.4]. The upper bounds are loose by exactly the model's
imperfection: at less than 10 % noise they are tight (truth 7.8, bound 8.9), at 40 – 50 % loose (71 against
145). As the model improves they close in from above.

![errors-bracket](figures/errors-bracket.png)

*The bracket for the unavoidable error on held-out sources: lower bounds, the truth (known only through the grammar), upper bounds, and the model's sampler; right: by noise level.*

For a perfect sampler the truth behaves like one more sample, so three numbers coincide: disagreement of two
samples (42.4), error of a sample (42.5) and the first reading's $\sum 2q(1-q)$ (42.4). For the model they are
83.2, 72.3 and 71.2: its samples differ from each other *more* than from the truth. That is the signature of
errors that are made at random during sampling (holes), as opposed to a systematic bias.

### 8.3 Measure the deletions that the first reading did not ask for

For a consistent flow the probability that a letter is deleted during the whole path is
$\kappa(1)\,\hat q_0$. Plot, per bin of $\hat q_0$, the frequency with which letters are actually deleted (from several samples
per source, or from one run by summing the deletion probabilities a letter was exposed to). Deletions above the
diagonal are deletions the model's own first reading did not ask for. This needs neither grammar nor labels.

Here: among letters first read as original ($\hat q_0 < 1/2$) the standard sampler makes +17.9 [17.3, 18.4]
deletions per 1 000 letters beyond $\kappa(1)\hat q_0$, 11.5 [11.1, 11.9] of them wrong; the perfect sampler
0.0, the exact-rate sampler +1.4. Checked against the truth, this surplus is close to the model's wrong
deletions in repaired holes (13.3). For single outputs the same idea is a detector: 90 % of the deletions of
letters with $\hat q_0 < 0.1$ are wrong.

![errors-self-consistency](figures/errors-self-consistency.png)

*Deletion frequency of a letter against its first reading. On the diagonal the sampler does what the first reading asks for. Right: the surplus deletions by first reading.*

### 8.4 Sample differently

The first state is the only one that is guaranteed to look like the training data; states with a hole are
outside it, and the model's reaction to them is the weak point (§6.2). String-level F1 on held-out sources
(standard sampler 0.918, perfect sampler 0.969):

| sampler | forward passes | string F1 | gain (paired) | what it gives up |
|---|---|---|---|---|
| more steps (200, 400), at most one deletion per neighbourhood and step | 200 – 400 | 0.92 | none | — |
| floor 0.1 (rates below it set to zero) / sharpen 2 (tuning half) | 100 | | +0.014 / +0.021 | exact marginals |
| **one pass, identical neighbours decided together** | **1** | **0.938** | **+0.0195 [0.0184, 0.0206]** | sampling; cannot choose among non-identical alternatives |
| veto 0.25: standard sample, then undo deletions of letters with $\hat q_0 < 0.25$ | 100 | 0.938 | +0.0196 [0.0189, 0.0203] | — (free, after the fact) |
| **anchoring 0.2**: letters with $\hat q_0 < 0.2$ are protected for the whole run | 100 | **0.945** | **+0.0265 [0.0254, 0.0277]** | 0.006 recall; diversity among letters first read as original |
| consensus of 8 samples, identical neighbours together (tuning half) | 800 | | +0.033 [0.030, 0.035] | 8× compute |

- More Euler steps and forbidding simultaneous neighbouring deletions do nothing: the holes are not an artefact
  of the step size (the exact-rate sampler loses only one letter in a thousand to it, §5.2).
- **Anchoring** removes the mechanism: a letter the model was sure about at the start cannot become a victim of
  a later hole. Wrong deletions fall from 46.3 to 27.3 per 1 000 letters (missed insertions 27.4 → 28.3), wrong
  deletions in repaired holes from 17.8 to 2.9, exact outputs rise from 10.6 % to 15.2 %, and the gain holds at
  every noise level (+0.017 to +0.030). The optimum in $c$ is flat (0.1, 0.2, 0.4 give +0.020, +0.024, +0.023 on
  the tuning half).
- **Deciding each letter by $\hat q_0 > 1/2$ is not enough** (+0.008, and fewer exact outputs): two identical
  neighbours both have $\hat q_0 \approx 1/2$ and a per-letter threshold deletes both or neither. Deciding a run
  of identical neighbours as one unit (delete as many of them as their summed probability says) fixes this and
  needs only the string. It is the reason a *sampler* is useful at all: it resolves such ties coherently.

![errors-samplers](figures/errors-samplers.png)

*Sampler variants on held-out sources: F1 counted on labels (pale) and on strings (full). Variants marked * need the grammar.*

### 8.5 Recommendation, in order

1. Report string-level precision, recall and F1, and next to them the label-ambiguity floor (the lower bound of
   §8.2).
2. Draw two samples per source on a validation set and report $2E - D$ as the upper bound on the unavoidable
   error; the gap between the model's error and this bound is what is certainly avoidable.
3. From one sampling run, plot deletion frequency against $\kappa(1)\hat q_0$. A surplus at small $\hat q_0$ is
   the footprint of holes.
4. Sample with anchoring, the threshold tuned on string-level F1 of held-out data (labels are enough). If no
   second pass over the data is wanted, apply the veto to existing samples; if speed matters, use one forward
   pass with identical neighbours decided together.

What remains after step 4 is mostly single originals that the model misjudges in its first reading. No way of
sampling repairs those; they shrink with training (§9) and, in a flow that could re-insert, could be undone.
Training the flow on states with re-insertions would change the coupling and was outside the rules of this
study.

## 9. The longer-trained model: `lap-long`

Sections 5 to 8 report `lap-01` (the best checkpoint of the 60-epoch run, reached after 59 epochs), on which
every analysis was developed and whose headline numbers were recomputed independently
(`scripts/errors/sceptic.py`: 59 of 60 reproduced, the one difference being a number quoted for the wrong
reference). While that was done, the same run was continued as `lap-long`: from `lap-01`'s checkpoint, at the
constant learning rate 1e-4 at which `lap-01`'s cosine had ended, nothing else changed. It trained for 5 h 01 min:
115 further epochs, 2.9 M further sequences, 4.35 M in all, three times the training of `lap-01`. (For the first
three hours it shared the GPU with the analyses of this study, which is why 115 and not the planned 150 epochs
fitted into the time.) Its validation F1, averaged over blocks of 16 epochs, rose 0.871, 0.875, 0.878, 0.880,
0.880, 0.880, 0.882; single epochs scatter by ±0.003 around this trend. The checkpoint analysed is the **last
saved state** (174 epochs counted from the start of `lap-01`); the epoch with the best single validation value is
a peak of that scatter and is only kept beside it. All scripts were then run unchanged on `lap-long`, with the
same sources and the same random numbers as for `lap-01`.

![errors-training-curve](figures/errors-training-curve.png)

*Validation F1 of `lap-01` and of its continuation `lap-long` (thin: single epochs; thick: mean over nine epochs; the continuation was validated on a smaller sample). Dashed: the perfect sampler.*

### 9.1 The error budget along training

Checkpoints of the same recipe (the first two on their first 2 000 sources):

| checkpoint | epochs | all | Z | V | R | U | label F1 / string F1 |
|---|---|---|---|---|---|---|---|
| `lap-s15` | 10 | 143.9 [139.8, 148.3] | 11.7 | 8.1 | 21.4 | 102.8 | 0.769 / 0.813 |
| `lap-s14` | 21 | 94.4 [91.5, 97.5] | 16.4 | 11.2 | 21.2 | 45.6 | 0.841 / 0.884 |
| `lap-01` | 59 | 72.9 [71.6, 74.5] | 18.9 | 13.7 | 22.5 | 17.9 | 0.875 / 0.919 |
| `lap-long` | 174 | 65.7 [64.5, 67.1] | 19.7 | 14.7 | 21.0 | 10.4 | 0.886 / 0.931 |
| perfect sampler | | 42.3 | 21.3 | 15.4 | 5.6 | 0 | 0.925 / 0.969 |

![errors-trend](figures/errors-trend.png)

*The error budget by kind of cluster for four checkpoints of the same recipe and for the perfect sampler.*

Read from top to bottom, one kind falls, two rise to the floor and one does not move.

- **U, the sequences left broken, is what training removes:** 102.8, 45.6, 17.9, 10.4.
- **Z and V rise towards the perfect sampler's values** (Z 11.7 → 19.7 of 21.3, V 8.1 → 14.7 of 15.4). They are
  the floor; in the early checkpoints many of these places lie inside larger broken clusters and are counted
  there.
- **R, the repaired holes, has not moved:** 21.4, 21.2, 22.5, 21.0, against 5.6 in the perfect sampler. Two
  trends cancel in it:

| | `lap-s15` | `lap-s14` | `lap-01` | `lap-long` | perfect sampler |
|---|---|---|---|---|---|
| holes started: clusters with $\Delta n \ge 2$ per 1 000 letters | 14.0 | 7.6 | 4.8 | 3.6 | 0.5 |
| share of them left broken | 75 % | 59 % | 38 % | 28 % | 0 |
| wrongly deleted originals per hole | 5.6 | 5.1 | 5.2 | 5.3 | 3.0 |

Training makes the model start fewer holes and finish more of its repairs; a finished repair moves from U to R.
The size of a hole hardly changes, as it should if the size is set by the repair the grammar demands (§3.4) and
not by the model. R can only fall once the second trend is exhausted; 72 % of the holes are repaired now.

The surplus over the perfect sampler went from 30.7 [29.7, 31.6] to 23.5 [22.7, 24.3] letters per 1 000: three
times the training removed 23 % of it (label F1 0.875 → 0.886, string F1 0.919 → 0.931, each 23 % of the
distance to the perfect sampler). Taken at face value that is a surplus falling like (sequences)$^{-0.25}$:
halving it by training alone would take about sixteen times the sequences. Two checkpoints at a constant
learning rate do not make a law, but the direction is clear: **the late phase is slow, and it removes the first
reading's mistakes faster than the holes.** Of the surplus of wrong deletions, the part that is already in the
first reading fell from 15.2 to 10.5 per 1 000 letters (−31 %); the part that sampling adds fell from 9.4 to
8.5 (−10 %), so the share of the surplus added during sampling rose from 38 % to 45 %. The flow is never trained
on a state with a missing original (§3.4); its behaviour there improves only as a by-product of knowing the
grammar better.

### 9.2 The key numbers of both checkpoints

C, A, B: the hypotheses; S: the solution of §8. Produced by `scripts/errors/compare_checkpoints.py`. The first
row counts the epochs of training behind each checkpoint.

| | `lap-01` | `lap-long` |
|---|---|---|
| epochs of training behind the checkpoint | 59 | 174 (59 + 115) |
| C  wrongly labelled letters per 1 000 | 72.9 [71.6, 74.5] | 65.7 [64.5, 67.1] |
| C  … of kind Z same string, other label | 18.9 | 19.7 |
| C  … of kind V other valid reading | 13.7 | 14.7 |
| C  … of kind R repaired hole | 22.5 | 21.0 |
| C  … of kind U left broken | 17.9 | 10.4 |
| C  surplus over the perfect sampler | 30.7 [29.7, 31.6] | 23.5 [22.7, 24.3] |
| C  share of the model's label errors a perfect sampler makes too | 58 % | 64 % |
| C  label precision / recall / F1 | 0.848 / 0.904 / 0.875 | 0.865 / 0.909 / 0.886 |
| C  string F1; outputs exactly right | 0.919; 10.0 % | 0.931; 10.4 % |
| C  wrong deletions per 1 000: first reading asks for / observed (perfect sampler 21.1) | 36.3 / 45.8 | 31.6 / 40.1 |
| C  missed insertions per 1 000: first reading leaves / observed (perfect sampler 21.1) | 36.5 / 27.2 | 32.0 / 25.7 |
| C  originals with exact probability below 0.01 % that are deleted | 1.61 % | 1.10 % |
| A  forced removal at t0 = 0: further wrong deletions, break size 0 / 1 / 2 | 0.03 / 2.56 / 3.02 | -0.01 / 3.21 / 3.54 |
| A  … with exact rates, break size 1 / 2 | 3.45 / 3.55 | 3.45 / 3.55 |
| A  forced removal at t0 = 0.6: further wrong deletions, break size 0 / 1 / 2 | 0.01 / 1.64 / 2.23 | -0.01 / 2.33 / 2.54 |
| A  forced removal at t0 = 0.9: further wrong deletions, break size 0 / 1 / 2 | 0.00 / 0.53 / 1.14 | 0.01 / 0.78 / 1.32 |
| A  one forward pass at t0 = 0: summed rise of the neighbours' probability, break size 0 / 1 / 2 (ideal 0.0 / 3.2 / 3.6) | 0.01 / 1.19 / 1.75 | 0.01 / 1.37 / 1.91 |
| A  neighbourhood valid at the end after a removal at t0 = 0, break size 1 / 2 (exact rates 100 % / 99 %) | 53 % / 61 % | 64 % / 69 % |
| A  an insertion forced to stay: further wrong deletions (natural mix of insertions) | 0.15 [0.01, 0.27] | -0.03 [-0.17, 0.09] |
| A  odds ratio, two adjacent originals wrongly deleted in one run (perfect sampler 2.8, exact rates 4.8) | 9.40 [9.00, 9.81] | 9.07 [8.61, 9.57] |
| A  ordinary runs: rise of the neighbour's probability after a wrong deletion, break size 0 / 1 / 2 | -0.012 / +0.099 / +0.219 | -0.013 / +0.091 / +0.198 |
| A  wrong deletions that hit a letter suspected in the first reading / suspicious later / never | 70 % / 23 % / 7 % | 70 % / 22 % / 8 % |
| A  surplus of wrong deletions over the perfect sampler: already in the first reading / added by sampling | 62 % / 38 % | 55 % / 45 % |
| A  wrong deletions that sampling adds to the first reading, per 1 000 | 9.4 [9.0, 9.9] | 8.5 [8.1, 8.9] |
| A  places with a wrong deletion per 1 000 letters; wrong deletions per place (perfect sampler 12.1; 1.75) | 13.3; 3.45 | 13.1; 3.07 |
| A  wrong deletions in runs of 4+ originals per 1 000: first reading alone / sampler | 1.4 / 15.3 | 1.0 / 12.2 |
| B  hole runs per 1 000 letters (perfect sampler 0.50, exact rates 1.40) | 4.84 [4.67, 5.00] | 3.66 [3.50, 3.82] |
| B  twin swaps (same string) per 1 000 letters (perfect sampler 9.87) | 8.73 | 9.20 |
| B  lone `x` / lone `_` per 1 000 letters (perfect sampler 2.16 / 2.18) | 2.22 / 2.20 | 2.38 / 2.21 |
| S  held-out sources: string F1, standard sampler | 0.918 | 0.931 |
| S  … anchoring 0.2 (gain) | 0.945 (+0.0265 [+0.0254, +0.0277]) | 0.954 (+0.0237 [+0.0226, +0.0247]) |
| S  … veto 0.25 | 0.938 | 0.948 |
| S  … one pass, identical neighbours together | 0.938 | 0.950 |
| S  wrong deletions in repaired holes per 1 000: standard / anchoring 0.2 | 17.8 / 2.9 | 16.0 / 2.5 |
| S  bracket for the unavoidable label errors per 1 000: lower bound / truth / upper bound (first reading) | 25.6 / 42.4 / 74.8 | 25.6 / 42.4 / 65.2 |
| S  deletions beyond the first reading among letters read as original, per 1 000 (of them wrong) | +17.9 (+11.6) | +14.6 (+10.0) |

**Every conclusion of §§5 – 8 is found again in `lap-long`**, and where the numbers moved they moved the way the
theory says.

- **C.** Kinds Z and V are at the floor; a perfect sampler now makes 64 % of the model's label errors. The
  surplus, 23.5 [22.7, 24.3], is holes only (R +15.4 [14.8, 16.1], U +10.4 [9.9, 10.9]).
- **A: more training makes the cascade stronger, not weaker.** A forced removal that breaks a rule is now
  followed by 3.2 / 3.5 further wrong deletions (2.6 / 3.0 in `lap-01`), which is the reaction of the exact rates
  (3.45 / 3.55; on common sites 3.27 / 3.65 against 3.45 / 3.55), and the damaged neighbourhood is valid at the
  end in 64 – 69 % of the cases instead of 53 – 61 % (exact rates 99 – 100 %). The placebo still causes nothing
  (−0.01), and an insertion forced to stay still starts no cascade (−0.03 [−0.17, 0.09]). The better the model,
  the more it behaves like the ideal delete-only flow, and the ideal flow cascades. What training reduces is how
  often a cascade is started: hole runs fell from 4.84 to 3.66 per 1 000 letters, wrong deletions in runs of
  four or more originals from 15.3 to 12.2. A cascade that is started still costs the same (§9.1).
- **B.** The same categories at the same rates: twin swaps 9.2 (perfect sampler 9.9), lone `x` and lone `_`
  2.4 and 2.2 (2.2 and 2.2). Only the hole runs differ from the perfect sampler, by a factor 7 instead of 10.
- **Solution.** Anchoring gains almost as much on the better model as on the weaker one: string F1 0.931 →
  0.954 (+0.0237 [0.0226, 0.0247]; perfect sampler 0.969), wrong deletions in repaired holes 16.0 → 2.5 per
  1 000 letters; one forward pass with identical neighbours decided together reaches 0.950. **Changing the
  sampler of the 59-epoch model (0.918 → 0.945) gains more than tripling its training does with the standard
  sampler (0.918 → 0.931), and the two gains largely add up (0.954).** Counted on the labels, anchoring lifts
  `lap-long` from F1 0.886 to 0.911 (perfect sampler 0.925). With anchoring, few Euler steps are enough: 20
  steps give 0.952 and 10 steps 0.950 where 100 give 0.956 (tuning half). The grammar-free diagnostics follow the improvement: the upper bound on the unavoidable
  error tightens from 74.8 to 65.2 (truth 42.4), and the deletions beyond the first reading fall from +17.9 to
  +14.6 per 1 000 letters.

Two checks were repeated for this checkpoint. The independent recomputation (`scripts/errors/sceptic.py`, its
own code for clusters, kinds and scores) gives the same values as the tables above: 65.75 errors per 1 000
letters, kinds 19.72 / 14.68 / 20.98 / 10.37, F1 0.8863 / 0.9310, 3.66 hole runs, 31.6 wrong deletions asked for
by the first reading. And the repository's own sampler agrees with the recording loop (precision 0.862 – 0.865
against 0.866 – 0.868, recall 0.907 – 0.909 for both, 192 sources). The interventions and the replicate runs of
`lap-long` use the same sites, sources and random numbers as those of `lap-01` (8 replicates of 500 sources).

## 10. Limits

- **One grammar.** The synthetic grammar has hard zeros (15 of 20 letters are impossible after every pair). That
  makes a missing letter visible in 92 % of the cases and is the reason every seed costs three further letters.
  Real data will have softer rules: breaks will be less visible, repairs cheaper, holes shorter and more of them
  will look like valid readings (V instead of R and U). Twins will be at least as frequent, and more so if the
  data has repeats.
- **The interventions use ideal states.** The forced removals of §6.1 are applied to states "target plus
  leftover insertions" at a given time, not to states from the model's own trajectories, and to random originals,
  not to the ones the model itself tends to delete. §6.6 shows that the model's own wrong deletions are followed
  by fewer further ones than random forced removals are.
- **The perfect sampler treats the gaps as independent** and ignores that the total number of insertions is
  fixed. Its calibration and the agreement with the law (1.000 [0.993, 1.008]) bound the effect at about 1 %.
  The exact-rate samplers and the "ideal model" of the interventions use the simpler prior (every letter an
  insertion independently); for the reaction to a broken rule the prior is immaterial, for the comparison with
  the floor it matters (6.3 letters per 1 000), which is why the ladder of §5.2 lists the priors separately.
- **Why the network suspects clear originals in its first reading** (the larger part of its surplus) was not
  examined beyond the observation that it shrinks with training; the 400-rule probe of
  `scripts/eval_grammar.py` is the natural next instrument.
- **One seed per checkpoint.** All intervals are over sources, not over training runs. The rate at which
  training removes the surplus (§9) rests on two checkpoints of one run, the second trained at a constant
  learning rate without a final decay.
- **The sampler variants of §8 give up something**: none of them is a sampler of the flow's own distribution any
  more, and they were tuned on this grammar. The ranking of the variants should carry over, the thresholds need
  to be re-tuned on held-out data (which needs labels only).

## 11. Reproducing the numbers

All commands from the repository root with the project's Python. Nothing here modifies the edit flow; `git diff`
shows no change in `editflows/editflows.py`, `editflows/edit_head.py` and `editflows/coupling.py`.

```
# sources, exact posterior and the reference samplers (no trained model needed)
python scripts/build_error_corpus.py sources
python scripts/build_error_corpus.py ffbs                       # + --first 500 --seed 100+k --tag ffbs-rep<k>
python scripts/build_error_corpus.py exact --first 2000         # i2-100; --steps 50/200/400, --prior estimated, --leak c
python scripts/errors/gap_reference.py                          # perfect sampler: g.npz, g-rep<k>.npz, posterior.npz: q_gap
python scripts/errors/repair_law.py                             # what the grammar alone says about a removed letter
python scripts/errors/leak_experiment.py                        # after the three --leak corpora

# one trained model
python scripts/build_error_corpus.py model runs/<run>                                   # m100.npz
python scripts/build_error_corpus.py model runs/<run> --first 1000 --log-q --tag qlog
python scripts/build_error_corpus.py model runs/<run> --first 500 --seed k --tag rep<k>   # k = 0 .. 7
python scripts/build_error_corpus.py model runs/<run> --first 500 --steps 50 --tag m50    # and 200, 400
python scripts/errors/cluster_tables.py --run runs/<run>
python scripts/errors/headline.py --run runs/<run>         # every number of the tables in sections 5 and 8.1
python scripts/errors/patterns.py --run runs/<run>         # section 7
python scripts/errors/references.py --run runs/<run>       # section 5
python scripts/errors/dependence.py --run runs/<run>       # sections 6.5, 6.6
python scripts/errors/interventions.py --run runs/<run>    # sections 6.1, 6.2 (GPU for the sampled runs)
python scripts/errors/solutions.py --run runs/<run>        # section 8 (GPU only for --stage sample)
python scripts/errors/sceptic.py --run runs/<run>          # independent recomputation of the headline numbers
python scripts/errors/compare_checkpoints.py runs/lap-01 runs/lap-long     # the table of section 9.2

# the continuation of section 9 (stopped by hand after 115 epochs; its last saved state was copied to last.ckpt)
python train.py experiment=deletion-laptop name=lap-long trainer.max_epochs=150 +trainer.limit_val_batches=12 \
    task.init.checkpoint=runs/lap-01/checkpoints/last.ckpt task.optimizer.lr=1e-4 task.lr_scheduler.end_lr=1e-4
```

`scripts/errors/README.md` describes every file. The notebook `notebooks/error-clusters.ipynb` shows the figures
for `lap-long` (set `RUN_NAME` in its first code cell for another checkpoint) with plain-language captions and
examples of every kind of cluster with the order of events; it reads the files written by the commands above
and needs no GPU. Tests: `python -m pytest -q tests/test_errors.py`.

## Appendix: the best possible score, corrected

The exact reference used in `docs/TRAINING.md`, `docs/training-search-log.md`, `notebooks/run-analysis.ipynb`
and `scripts/eval_grammar.py` (`editflows/grammar.py`) is a hidden-Markov model in which **every source letter
is an insertion independently** with probability $\rho$. Then the number of insertions between two originals is
geometric. The coupling does something slightly different: it draws a gap for each of the $K$ letters uniformly
and independently (`ExtendedCoupling.couple`), which makes that number binomial, close to Poisson. After an
insertion, a further insertion is *less* likely than after an original:

| share of insertions | P(next letter inserted \| this one inserted), data | independent marks | Poisson gaps |
|---|---|---|---|
| 0.10 | 0.058 | 0.101 | 0.055 |
| 0.30 | 0.189 | 0.301 | 0.200 |
| 0.47 | 0.342 | 0.474 | 0.384 |

A posterior that counts the insertions of the current gap (`scripts/errors/references.py`, stored as `q_gap` by
`scripts/errors/gap_reference.py`) predicts the insertion labels of the 6 000 sources better (log loss 0.0664
against 0.0738, in both halves of the sources) and is calibrated in every probability bin, where the simpler
posterior is off by up to three points. It is therefore the correct "perfectly informed model", and the best
possible scores are higher than quoted so far:

| on the 6 000 sources of this study | independent marks (quoted so far) | coupling's own prior (correct) |
|---|---|---|
| sampler: precision = recall = F1 | 0.912 | **0.925** |
| single decision per letter: F1 | 0.933 | **0.942** |
| `rank_p_at_k` | 0.932 | **0.942** |
| wrongly labelled letters per 1 000, sampler / decision | 49.8 / 40.0 | **42.3 / 32.6** |
| sampler F1 at original fraction 0.50 – 0.55 / 0.80 – 0.99 | 0.897 / 0.928 | **0.919 / 0.931** |

Consequences for the earlier documents:

- The distance of the sampled F1 to the optimum is about 0.012 larger than stated (for `lap-01`: 0.050 instead
  of 0.038); the correction is largest at high noise and negligible below 20 % insertions.
- Rankings of training runs and the recipe are not affected: all runs were measured against the same
  reference. The exponent of the late-phase law is: with every gap 0.012 larger, the gap of `lap-01` shrinks
  like (sequences)^(−0.46) between 16 and 60 epochs instead of −0.55, and more slowly in the continuation (§9).
- The "share of the loss distance to the Bayes model" of `scripts/eval_grammar.py` is measured against a Bayes
  loss that is slightly too high; the true shares are a little lower. `editflows/grammar.py` has not been
  changed in this study.
- The trained network itself has learned the gap statistics: its first reading is calibrated after an insertion,
  where the simpler posterior is not.
