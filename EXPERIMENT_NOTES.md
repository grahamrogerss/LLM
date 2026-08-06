# Experiment Notes

Complete this document while running and reviewing the experiment. The purpose
is to preserve your reasoning, including results that disagree with the initial
hypothesis.

## Hypotheses written before viewing results

1. Increasing temperature will generally increase distinct-1 and distinct-2.
2. Increasing temperature will generally reduce predictable repetition.
3. Coherence will deteriorate at sufficiently high temperatures, likely above
   approximately 1.0.
4. Continued training will make vocabulary and phrasing more similar to each
   adaptation corpus than the shared baseline.

## Controlled variables

- Shared GPT-2 124M base checkpoint:
- Prepared token budget:
- Train/validation split:
- Context length:
- Batch size:
- Optimizer, learning rate, and weight decay:
- Training steps and effective corpus passes:
- Evaluation prompts:
- Generation length:
- Top-k:
- Random seeds:

## Results

Record the final training and validation loss for each model:

| Model | Initial train loss | Final train loss | Initial validation loss | Final validation loss |
|---|---:|---:|---:|---:|
| Alice | 3.658 | 2.627 | 3.479 | 2.673 |
| Art of War | 3.754 | 2.656 | 3.725 | 2.986 |
| SMS | 5.828 | 4.293 | 5.927 | 4.520 |

All three held-out validation losses decreased. Alice had the lowest initial
validation loss, matching the pre-registered prediction. SMS had the largest
absolute validation-loss reduction (`1.408`) but retained the highest final
loss.

## Blind qualitative coherence rubric

Score each sampled continuation from 1 to 5 before examining its model and
temperature when possible.

- 1: incoherent token sequence with no sustained meaning;
- 2: isolated meaningful phrases, but major grammatical or logical failures;
- 3: locally understandable with noticeable drift or contradictions;
- 4: mostly coherent and relevant with minor defects;
- 5: coherent, grammatical, and meaningfully connected to the prompt.

## Observations

For each conclusion, cite the relevant CSV rows or aggregate measurement.

- How did diversity change with temperature?
- How did repetition change with temperature?
- At what temperature did coherence noticeably decline?
- Did the same pattern hold across all three prompts?
- Which outputs show the clearest evidence of domain adaptation?
- Did validation loss reveal overfitting?
- Which results surprised you?

Initial automated findings, to be supplemented by blind human ratings:

- Mean distinct-2 increased from `0.707` to `0.988` for the base model between
  temperatures `0.0` and `1.5`.
- The same distinct-2 increase occurred for Alice (`0.571` to `0.988`), Art of
  War (`0.510` to `0.985`), and SMS (`0.476` to `0.978`).
- Mean repeated-bigram rate fell sharply for every model as temperature rose.
- Low-temperature adapted generations frequently entered repetitive loops.
- High distinct-2 at high temperature must not be interpreted as coherence;
  the metric approaches saturation when nearly every short generated bigram is
  unique.

Cross-domain held-out losses:

| Checkpoint | Alice validation | Art of War validation | SMS validation |
|---|---:|---:|---:|
| Base | 3.479 | 3.725 | 5.927 |
| Alice-adapted | **2.673** | 3.289 | 5.836 |
| Art-of-War-adapted | 3.086 | **2.986** | 5.847 |
| SMS-adapted | 3.485 | 3.530 | **4.520** |

Each adapted checkpoint improved most strongly on its own held-out domain. The
short run did not show strong catastrophic forgetting: SMS adaptation changed
Alice validation loss only from `3.479` to `3.485`, while most other off-domain
losses also improved. These are single-seed results on small validation splits,
so they do not establish statistical significance.

For the human review, fill in
`results/temperature_sweep/blind_coherence_review.csv` before opening
`blind_coherence_key.csv`. The review contains one balanced sample from every
model-temperature combination.

### Completed blind human review

The project author scored all 24 samples before the model, temperature, and
seed labels were revealed. Mean coherence by temperature was:

| Temperature | Mean coherence (1–5) | Samples |
|---:|---:|---:|
| 0.0 | 1.75 | 4 |
| 0.3 | 3.00 | 4 |
| 0.7 | **3.75** | 4 |
| 1.0 | 2.75 | 4 |
| 1.3 | 3.50 | 4 |
| 1.5 | 2.25 | 4 |

The result was non-monotonic. Greedy decoding frequently entered repetitive
loops, intermediate temperatures often avoided those loops while retaining
coherence, and temperature `1.5` produced more diverse but less coherent text.
In this balanced subset, `0.7` had the highest average human score.

Mean coherence by checkpoint was base `3.67`, Alice `2.67`, Art of War `2.50`,
and SMS `2.50`. The adapted checkpoints displayed recognizable domain style,
but this short adaptation did not improve average human-rated coherence over
the base checkpoint.

Within these 24 samples, human coherence had a moderate correlation with
distinct-2 (`r = 0.47`; repeated-bigram rate `r = -0.47`). This supports using
lexical metrics and human ratings together rather than treating diversity as a
proxy for quality. These correlations are exploratory: one reviewer scored one
sample from each model-temperature cell, so no statistical-significance claim
is warranted.

## Limitations

- Small corpora and short adaptation runs.
- Lexical diversity does not guarantee semantic quality.
- Human coherence ratings are subjective.
- A few prompts cannot represent every possible generation context.
- Domain and document structure differ together, so domain is not perfectly
  isolated from all corpus characteristics.

## Interview summary in your own words

Write a 60-second explanation covering the question, controlled design,
measurements, principal result, and one limitation.
