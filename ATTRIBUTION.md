# Attribution and data sources

This educational project follows concepts and exercises from Sebastian
Raschka's *Build a Large Language Model (From Scratch)* and its official code
repository:

- https://github.com/rasbt/LLMs-from-scratch

The Chapter 7 instruction format, dataset split, and padding-mask strategy were
adapted from the repository's Apache-2.0-licensed instruction-finetuning code.
The reusable implementation in this repository was reorganized to integrate
with the local model, checkpoint, experiment, and testing modules.

Corpora used by the reproducible experiments:

- *Alice's Adventures in Wonderland*, Project Gutenberg ebook 11
  (public domain in the USA): https://www.gutenberg.org/ebooks/11
- *The Art of War*, Lionel Giles translation, Project Gutenberg ebook 17405
  (public domain in the USA): https://www.gutenberg.org/ebooks/17405
- SMS Spam Collection, distributed with its original readme and attribution in
  `sms_spam_collection/`.
- Chapter 7 instruction data from `rasbt/LLMs-from-scratch`:
  https://github.com/rasbt/LLMs-from-scratch/blob/main/ch07/01_main-chapter-code/instruction-data.json

Downloaded books, model weights, converted checkpoints, and full generated
sample sets are intentionally excluded from version control. Lightweight
aggregate results and figures are retained in `artifacts/`.
