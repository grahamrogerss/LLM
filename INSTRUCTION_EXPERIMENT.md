# Instruction-Finetuning Extension

## Question

Can supervised instruction finetuning turn the base and Art-of-War-adapted
124M GPT-2 checkpoints into useful single-turn assistants, and does the
domain-adapted checkpoint retain a recognizable strategic style?

## Method

The implementation follows the prompt format, dataset split, padding mask, and
two-epoch training schedule from Chapter 7 of Sebastian Raschka's official
`LLMs-from-scratch` repository.

- Training examples: 935
- Validation examples: 55
- Held-out test examples: 110
- Batch size: 8
- Optimizer: AdamW
- Learning rate: `5e-5`
- Weight decay: `0.1`
- Optimizer steps: 232
- Seed and shuffled batch order: identical for both checkpoints

The controlled starting checkpoints were:

1. pretrained GPT-2 124M;
2. the same checkpoint after 26 steps of Art-of-War continued pretraining.

## Loss results

| Starting checkpoint | Initial validation loss | Final validation loss |
|---|---:|---:|
| Base GPT-2 | 4.051 | 0.725 |
| Art-of-War adapted | 3.594 | 0.722 |

Both models learned the instruction-response training distribution. The final
training losses (`0.424` and `0.422`) were below validation loss, indicating a
generalization gap, although validation loss continued improving overall.

## Open-ended advice result

Eight everyday questions were generated with greedy decoding for both models.
The models usually produced a syntactically response-like continuation, but
often copied prompt-template language, repeated the question, or returned an
irrelevant transformation. The strategist checkpoint did not consistently
apply Art-of-War principles.

This is an important distinction:

- low validation loss shows fit to held-out examples from the same instruction
  dataset distribution;
- it does not guarantee generalization to open-ended strategic advice outside
  that distribution.

## Conclusion

The 124M experiment successfully demonstrates the mechanics of supervised
instruction finetuning but does not produce a useful chatbot. More unlabeled
Art-of-War training alone is unlikely to solve the problem because it does not
teach mappings from everyday questions to strategic responses.

The strongest next experiment would combine:

1. a larger pretrained checkpoint, matching the book's 355M Chapter 7 model;
2. general instruction examples to preserve broad response behavior;
3. explicit Art-of-War question-response examples for strategic application;
4. separate held-out evaluation for helpfulness, relevance, factual grounding,
   strategic style, repetition, and coherence.

Retrieval-augmented prompting with relevant book passages is another option if
faithful quotation or principle grounding is more important than memorizing the
book in model weights.
