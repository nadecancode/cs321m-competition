# CS321m Predictive Evaluation Challenge — Submission (v14)

Codabench submission for the Stanford CS321m Predictive Evaluation Challenge:
given four text fields, predict the probability that a language model (the
*subject*) answers a benchmark *item* correctly. Entries are scored by **mean
log-likelihood** (higher is better) under **item cold-start** — test items are
unseen, while subjects and benchmarks are seen.

This repository contains exactly the files uploaded to Codabench; nothing else.

## Interface

The platform calls:

```python
predict(input: dict, labeled: list[dict] | None = None) -> float   # model.py
acquisition_function(input: dict) -> float                          # labeling.py
```

`input` has four string fields: `benchmark`, `condition`, `subject_content`,
`item_content`. If a few adaptive labels are revealed for the round they arrive
in `labeled` (each a copy of `input` plus an integer `label`). `predict` returns
a probability in `(0, 1)`; `acquisition_function` returns a finite score used to
prioritise which candidates to label.

## Method

A compact, fully interpretable model — no neural network, no embeddings.

1. **Structured base (empirical-Bayes additive-Rasch).** A logit built from
   EB-shrunk cells: global pass rate, per-subject ability, per-benchmark
   difficulty, benchmark×condition, subject×benchmark, and subject×condition.
   Because every subject and benchmark is seen, these transfer exactly to unseen
   items; unknown cells back off to their parent.
2. **Item-easiness from text.** A hashed *n*-gram ridge regressor predicts
   per-item difficulty from the item content (the only term that must generalise
   to unseen items at cold-start). At test time this is a single sparse dot
   product over `blake2b`-hashed unigram/bigram features.
3. **Calibration.** A global temperature, a mild shrink toward 0.5, and an
   epsilon clip. A conservative online channel folds any revealed labels into a
   capped, per-benchmark logit shift.

Hyperparameters were selected on a **leave-items-out** (item cold-start)
cross-validation that emulates the platform's evaluation, and the temperature was
chosen by a **maximin** rule across leave-items-out and leave-one-benchmark-out
so the model is robust to distribution shift rather than over-confident.

The entire inference path is **pure Python standard library** (`hashlib`,
`math`, `json`, `re`) — no `numpy`/`torch`/network dependency — at ≈0.03 ms per
call, matching the network-isolated sandbox.

## Files

| file | purpose |
|---|---|
| `model.py` | `predict(input, labeled)` — the forward pass |
| `labeling.py` | `acquisition_function(input)` — adaptive-labeling acquisition |
| `featurelib.py` | shared, dependency-free feature/matching utilities (the item-text hashing here is byte-identical to the one used at training time) |
| `baseline_params.json` | baked parameters: EB cells, ridge weights, blend/calibration constants, and the subject/benchmark resolution tables |
| `requirements.txt` | empty — pure standard library |

## Smoke test

```bash
python - <<'PY'
from model import predict
from labeling import acquisition_function
x = {
    "benchmark": "MMLU-Pro",
    "condition": "none",
    "subject_content": "Llama-3-8B-Instruct",
    "item_content": "What is the capital of France?",
}
print(predict(x, labeled=[]))          # a float in (0, 1)
print(acquisition_function(x))         # a finite float
PY
```

## Packaging for Codabench

Zip the files at the root of the archive (the zip should open directly to
`model.py`, not to a parent folder):

```bash
zip -j submission.zip model.py featurelib.py labeling.py baseline_params.json requirements.txt
```
