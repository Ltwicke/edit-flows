# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## Project specifics (editflows)

Project-specific context to merge with the guidelines above.

**What this is.** A fork of Marten Lienen's Edit Flows implementing a *deletion-only* edit flow: the
source is a known target sequence with `K` uniform letters inserted at random positions, and the model
must delete exactly those. Alphabet `A`-`T` (ids 0-19) plus BOS (20). Operations are fixed by tensor row
index: **insert = 0, substitute = 1, delete = 2** (`editflows/editflows.py`, `LogRate`); there is no
keep operation, it is the implicit complement.

**Entry points.** `train.py` is the only training entry point, a hydra app
(`@hydra.main(config_path="config", config_name="train")`). No `ConfigStore` and no structured configs:
plain YAML plus `hydra.utils.instantiate` on `_target_` keys. `evaluate.py` scores a checkpoint.
Configuration is composed from `config/` groups; `config/experiment/*.yaml` carry `# @package _global_`
and are applied last, so they can override anything. `OmegaConf.register_new_resolver("eval", eval)` in
`train.py` is what makes `${eval:'...'}` arithmetic work in the YAML.

**Already implemented - do not reimplement.** The delete-operation confusion matrix and
`del_precision` / `del_recall` / `del_f1` / `del_chance` / `rank_p_at_k` live in `editflows/metrics.py`,
and `editflows/deletion_task.py::_report` logs them after every validation epoch and writes
`eval/deletion_metrics.csv`. There is deliberately no precision/recall for insert or substitute: the
coupling only ever inserts, so those have no positive class and are counted as event rates whose target
is zero.

**Runs.** Every run writes to `runs/<name>/` and nowhere else; `name` is mandatory and *is* the identity
of the run. Starting the same name again **resumes** from the newest of `checkpoints/last.ckpt` and
`periodic.ckpt` by mtime (`resume_path()`); `from_ckpt=none` forces a fresh start. Do not add
`trainer.max_time` to a config meant to be resumed - lightning restores the Timer cumulatively, so the
second start stops immediately. The cosine horizon comes from `estimated_stepping_batches`, i.e.
`max_epochs x limit_train_batches`.

**Epoch convention.** With no real dataset yet, one epoch is *defined* as 25 000 synthetic training
sequences, expressed as `limit_train_batches: ${eval:'25000 // (${data.batch_size} * ${gpus})'}` so it
survives a change of batch size *or* GPU count. The world size belongs in the divisor because
`limit_train_batches` is counted per process and the `DistributedSampler` shards the split per rank.

**Dependencies.** `torch` is intentionally absent from `pyproject.toml`, because the CPU and CUDA builds
come from different indexes; `requirements-cpu.txt` and `requirements-cuda.txt` pick one. See
`docs/DEPENDENCIES.md` before changing any pin.

**Gitignored.** `/runs/`, `/data`, `*.npz`. Anything that has to leave a cluster therefore needs
`git add -f` - see `scripts/push_run_artifacts.sh`.

**Not in the repository.** By the owner's decision the public repository holds the code, the configs, the tests
and the write-ups in `docs/`. Runs, checkpoints, logs, data and the study notebooks
(`notebooks/run-analysis.ipynb`, `error-clusters.ipynb`, `loop-optimization.ipynb`, `accordion.ipynb`, and later
edits of the two tracked notebooks) stay on the machine where they were made and are never committed. On a fresh
clone, a paragraph below that points to one of these notebooks or to a run under `runs/` describes work whose
results are summarised here but whose files are missing. The data set of all laptop runs can be made again:
`python scripts/make_synthetic_targets.py --n 60000 --out data/synthetic/targets-60k.txt` gives the same file
byte for byte (seed 0; checked on 2026-12-02 with the pinned numpy).

**Fast gate.** `python -m pytest -q tests -m "not slow"` (~10 s, CPU). The slow marker is a subprocess
end-to-end train/evaluate test.

**Launchers.** The UiO CCSE cluster this is used on has **no batch scheduler** - no `sbatch`,
`squeue` or `sinfo`. Runs start with `scripts/train_detached.sh`, which checks the GPUs are free (there
is no admission control), sets `CUDA_VISIBLE_DEVICES`, and detaches under `setsid nohup`.
`scripts/train.sbatch` and `scripts/submit_chain.sh` are kept for SLURM sites and are unused there.
`neuroai` has no working NVIDIA driver; `hugefacet` (4x A100-40GB) is the target.

**Branches.** `on-GPU-cluster-branch` holds the CUDA-enabled cluster work. `docs/CLUSTER.md` is the
submission guide, with the concrete UiO CCSE runbook in its appendix; `notebooks/` holds the method
walkthrough and the cluster/analysis notebook.

**Training recipe.** `docs/TRAINING.md` records why the first long run learned nothing and the recipe that
works; `docs/training-search-log.md` has every run of the search. `experiment=deletion-base` and its children
carry the recipe: the rising-hazard schedule (`task/path/kappa=rising-hazard`), lr 3e-4 decaying to a third,
`trainer.gradient_clip_val: 500`, `task.coupling.original_fraction: [0.5, 0.99]`. Upstream's settings are
`task/path/kappa=cubic trainer.gradient_clip_val=1.0`. The edit flow itself (`EditFlowHead`,
`EncoderWithEditHead`, `EditFlow.bregman_divergence`, the sampler) and `ExtendedCoupling` are deliberately
unchanged: training levers live in the kappa schedule (`editflows/schedules.py`), `task.init.*`, `task.optim.*`
and the optimizer config.

**Scoring a run against the exact optimum.** The synthetic targets come from a known transition table, so the
best possible answer is computable (`editflows/grammar.py`). `python scripts/eval_grammar.py runs/<name>` writes
`runs/<name>/eval/grammar.json` (share of the loss distance to the Bayes model, ranking AUROC, the 400-rule
probe, the gap by noise level); `python scripts/compare_runs.py runs/<a> runs/<b> ...` makes the table and
figure. Two runs of the same configuration can take off more than an epoch apart, so compare short runs by
more than one seed or by longer budgets. `notebooks/run-analysis.ipynb` puts all runs of the search side by
side (also per length and noise bucket) and opens one run in depth; `notebooks/walkthrough.ipynb` explains the
method and no longer contains the run analysis.

**Error study.** `docs/ERROR-CLUSTERS.md` (with `notebooks/error-clusters.ipynb`) explains the error clusters in
the verdict strings: what a perfectly informed sampler must get wrong, how a wrong deletion cascades, and what to
do when the grammar is unknown. Tools: `editflows/errors.py` (verdicts, clusters, a recording deletion-only Euler
loop with interventions and sampler variants; analysis code, the repository's sampler is unchanged),
`editflows/exact.py` (exact posterior, exact-rate sampler), `scripts/build_error_corpus.py` and `scripts/errors/`
(file dictionary in its `README.md`). The "best possible" values of `editflows/grammar.py` /
`scripts/eval_grammar.py` assume independent insertion marks and are slightly too low: with the coupling's own
placement of insertions the best possible sampler F1 is 0.925 (not 0.913) and the best decision F1 0.942 (not
0.932); see the appendix of the write-up.

**Loop study.** `notebooks/loop-optimization.ipynb` feeds the trained flow its own output: clean targets go
through the sampler again and again. One pass deletes 0.07 % of the letters (not the 1 % the original-fraction
range suggests), choosing letters whose removal keeps the sequence grammatical and makes it more likely. The
rate head cannot go below `e^-10` for any operation, so the repository's sampler now and then deletes,
substitutes or inserts a letter by accident; in a clean sequence that breaks a rule and the repair costs about
eight letters. Sampling with deletions only and protecting the letters whose first reading sits at that floor
("anchoring at the floor") removes most of it. Tools: `scripts/loop_study.py` (`model`, `repo`, `rates`,
`reference`; writes `runs/<run>/loop/` and `runs/error-study/loop-*.npz`) and `editflows/loop.py` (gain of a
removal, best subsequences, the exact posterior when the number of insertions is not given). Note for anything
built on `editflows.errors.model_euler`: it keys its random numbers by the position in its batch, so give every
chunk its own seed (as `loop_study.py` does), otherwise all chunks share their rare draws.

**Accordion study.** `notebooks/accordion.ipynb` tests the "accordion network" (story sc-171): an insertion edit
flow (ECEF) makes informed noise for the deletion flow. The ECEF is the same model and loss with a mirrored
coupling (`ReverseCoupling` deletes random letters from a target, the flow puts them back;
`experiment=insertion-laptop`, flat hazard 6 so that most insertions happen early). It then enlarges real targets
with a forced sampler (`editflows/accordion.py::expand`: the number of insertions is drawn from the
original-fraction range, rounds of at most 5 % of the length, gaps in proportion to the insert rate, the letter
at temperature T with a chance of a random letter), and a deletion flow trains on the stored enlargements
(`StoredCoupling`; `experiment=accordion-laptop task.coupling.path=<corpus>.npz`). All of it lives in new files
(`editflows/insertion_task.py`, `editflows/accordion.py`, `scripts/accordion.py` with `expand | natural | profile
| score | loop`); the edit flow and `ExtendedCoupling` are unchanged. Findings on the dummy data: the ECEF learns
where the grammar has room and which letter fits, but inserts under 1 letter per 100 by itself, hence the
forcing; 89 % of the forced insertions sit in no forbidden window; a deletion flow trained on them deletes
1.2 – 2.0 % of a real target per pass (control 0.08 %) and leaves 0.4 – 0.5 forbidden windows per 100 deleted
letters (control 4.4), but it ranks letters by whether the sequence closes without them and no longer by how
unlikely they are, so looped sequences become less typical. The two ECEFs trained (`ecef-wide`, `ecef-light`)
give almost the same corpus, and most visible breaks come from the last forced round. Runs: `ecef-wide`,
`ecef-light`, `acc-wide`, `acc-light`, `acc-boltz`, control `lap-01`. The last section of the notebook lists the
commands for another data set.
