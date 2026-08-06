# GPT From Scratch: Domain Adaptation and Decoding Study

[![tests](https://github.com/grahamrogerss/LLM/actions/workflows/tests.yml/badge.svg)](https://github.com/grahamrogerss/LLM/actions/workflows/tests.yml)

This repository began as a chapter-by-chapter implementation of a GPT-2-style
language model in PyTorch. The original `chapter*.py` and notebook files remain
as learning artifacts. The reusable experiment code lives in `src/`, and the
reproducible commands live in `scripts/`.

## Research question

How does continued next-token training on contrasting text domains change a
shared GPT-2 baseline, and how does decoding temperature affect the resulting
models' diversity and repetition?

The three domains are:

- imaginative narrative: *Alice's Adventures in Wonderland*;
- strategic prose: Lionel Giles's translation of *The Art of War*;
- informal conversation: the SMS Spam Collection, with labels omitted for the
  generative experiment.

Each adapted model starts from the same OpenAI GPT-2 124M checkpoint. The
corpus, rather than the initial weights, is therefore the independent variable
in the domain-adaptation comparison.

## Terminology

The generative experiment is **continued pretraining** or **domain-adaptive
pretraining** because it starts from pretrained weights and retains the
next-token objective. The existing spam/ham notebook is **task-specific
fine-tuning** because it trains a classifier using labels. Temperature sampling
is **inference**, not training.

## Project layout

```text
src/
  model.py          GPT architecture and OpenAI-weight mapping
  data.py           shifted-token dataset and corpus helpers
  training.py       device selection, loss, evaluation, optimization
  generation.py     greedy/temperature sampling and lexical metrics
  checkpoints.py    checkpoint conversion and loading
scripts/
  prepare_corpora.py
  convert_checkpoint.py
  run_domain_adaptation.py
  run_temperature_sweep.py
tests/
  test_pipeline.py
```

Generated corpora, checkpoints, and results are ignored by Git because they are
large or reproducible.

## Key results

- Continued pretraining reduced held-out domain loss for all three corpora:
  Alice `3.479 → 2.673`, Art of War `3.725 → 2.986`, and SMS `5.927 → 4.520`.
- A controlled sweep generated 312 samples across four checkpoints and six
  temperatures. Higher temperature increased lexical diversity and reduced
  repeated bigrams, but did not guarantee semantic quality.
- In a 24-sample blind human review, temperature `0.7` achieved the highest mean
  coherence score (`3.75/5`); greedy decoding scored lowest (`1.75/5`) because
  several outputs entered repetitive loops.
- Chapter 7 supervised instruction finetuning reduced held-out instruction loss
  to approximately `0.72`, but the 124M models did not generalize reliably to
  open-ended strategic advice. This negative result is documented rather than
  presented as a successful chatbot.

![Training and validation loss curves](artifacts/training_losses.png)

![Temperature diversity and repetition curves](artifacts/temperature_metrics.png)

## Setup

Python 3.12 was used for the recorded experiments.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the experiment

Use the repository's virtual environment:

```bash
.venv/bin/python scripts/prepare_corpora.py --token-budget 15000
.venv/bin/python scripts/prepare_instruction_data.py
.venv/bin/python scripts/convert_checkpoint.py
.venv/bin/python scripts/run_domain_adaptation.py
MPLBACKEND=Agg .venv/bin/python scripts/run_temperature_sweep.py
```

Run the fast tests with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The adaptation defaults hold the following settings constant:

- base checkpoint;
- 15,000-token prepared corpus budget (13,500 train and 1,500 validation);
- 256-token context length;
- batch size of 2;
- AdamW optimizer, learning rate `5e-5`, and weight decay `0.1`;
- random seed `123`;
- one effective pass through each training split.

The temperature sweep uses fixed prompts, generation length, top-k value, and
random seeds. It changes temperature over `0.0`, `0.3`, `0.7`, `1.0`, `1.3`,
and `1.5`. Nonzero temperatures receive five samples per prompt; greedy
decoding needs only one because it is deterministic.

## Measurements and limitations

Training and validation cross-entropy track fit and generalization. The
temperature sweep records distinct-1, distinct-2, token repetition, and repeated
bigram rates. These are lexical measurements, not complete measures of writing
quality.

Coherence must also be assessed qualitatively with a predefined rubric. A
human reviewer should score samples without seeing their model or temperature
labels where practical. The small 15,000-token corpora make this an educational
controlled experiment, not an attempt to create domain-expert language models.

The adaptation corpora also differ internally: SMS documents are shuffled while
the books preserve narrative order. This is documented rather than treated as
an invisible source of certainty.

## Instruction-finetuning extension

The next phase adapts the supervised instruction-finetuning design from Chapter
7 of Sebastian Raschka's official `LLMs-from-scratch` repository. Both the base
checkpoint and Art-of-War-adapted checkpoint receive the same 935 training, 55
validation, and 110 held-out test instruction split:

```bash
.venv/bin/python scripts/run_instruction_finetuning.py
.venv/bin/python scripts/chat_strategist.py
.venv/bin/python scripts/compare_assistants.py --temperature 0
```

This is a controlled educational comparison, not a production chatbot. The
124M model learns the instruction-response format and achieves low held-out
next-token loss, but initial open-ended advice generations remain unreliable.
Generic instruction data does not explicitly teach the model to translate
everyday problems into Art-of-War principles. A stronger successor experiment
should compare a larger checkpoint and/or add held-out, domain-specific
instruction-response examples while retaining a general instruction mix.

## Tracked evidence

The `artifacts/` directory contains lightweight outputs suitable for inspection
without downloading multi-gigabyte checkpoints:

- aggregate temperature metrics and plots;
- training-loss curves;
- the cross-domain validation matrix;
- the blind coherence-analysis workbook;
- paired instruction-model responses.

Detailed methodology and limitations are recorded in
[`EXPERIMENT_NOTES.md`](EXPERIMENT_NOTES.md) and
[`INSTRUCTION_EXPERIMENT.md`](INSTRUCTION_EXPERIMENT.md). Source and dataset
credits are listed in [`ATTRIBUTION.md`](ATTRIBUTION.md).
