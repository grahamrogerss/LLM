import unittest

import torch
from torch.utils.data import DataLoader

from src.data import GPTDataset, split_tokens, strip_gutenberg_boilerplate
from src.generation import diversity_metrics, generate
from src.instruction import (
    collate_instruction_batch,
    extract_response,
    format_instruction,
    split_instruction_data,
)
from src.model import GPTConfig, GPTModel
from src.training import train_steps


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GPTConfig(
            vocab_size=32,
            context_length=8,
            emb_dim=16,
            n_heads=4,
            n_layers=2,
            drop_rate=0.0,
            qkv_bias=True,
        )

    def test_shifted_dataset_targets(self) -> None:
        dataset = GPTDataset(list(range(10)), max_length=4, stride=4)
        inputs, targets = dataset[0]
        self.assertEqual(inputs.tolist(), [0, 1, 2, 3])
        self.assertEqual(targets.tolist(), [1, 2, 3, 4])

    def test_model_preserves_batch_and_sequence_dimensions(self) -> None:
        model = GPTModel(self.config)
        logits = model(torch.tensor([[1, 2, 3], [4, 5, 6]]))
        self.assertEqual(tuple(logits.shape), (2, 3, 32))

    def test_greedy_generation_is_repeatable(self) -> None:
        torch.manual_seed(123)
        model = GPTModel(self.config)
        prompt = torch.tensor([[1, 2]])
        first = generate(
            model,
            prompt.clone(),
            max_new_tokens=3,
            context_length=8,
            temperature=0,
        )
        second = generate(
            model,
            prompt.clone(),
            max_new_tokens=3,
            context_length=8,
            temperature=0,
        )
        self.assertTrue(torch.equal(first, second))

    def test_batched_sampling_uses_reproducible_row_generators(self) -> None:
        model = GPTModel(self.config)
        prompt = torch.tensor([[1, 2], [1, 2]])
        generators = [torch.Generator().manual_seed(seed) for seed in (11, 22)]
        first = generate(
            model,
            prompt.clone(),
            max_new_tokens=3,
            context_length=8,
            temperature=1.0,
            generators=generators,
        )
        generators = [torch.Generator().manual_seed(seed) for seed in (11, 22)]
        second = generate(
            model,
            prompt.clone(),
            max_new_tokens=3,
            context_length=8,
            temperature=1.0,
            generators=generators,
        )
        self.assertTrue(torch.equal(first, second))

    def test_split_and_metrics(self) -> None:
        training, validation = split_tokens(list(range(10)), 0.2)
        self.assertEqual(training, list(range(8)))
        self.assertEqual(validation, [8, 9])
        self.assertEqual(diversity_metrics([1, 1, 2, 3])["distinct_1"], 0.75)

    def test_gutenberg_boilerplate_is_removed(self) -> None:
        raw = "header\n*** START OF A BOOK ***\nbody\n*** END OF A BOOK ***\nfooter"
        self.assertEqual(strip_gutenberg_boilerplate(raw), "body")

    def test_training_records_true_step_zero_baseline(self) -> None:
        model = GPTModel(self.config)
        dataset = GPTDataset(list(range(20)), max_length=4, stride=4)
        loader = DataLoader(dataset, batch_size=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        records = train_steps(
            model,
            loader,
            loader,
            optimizer,
            torch.device("cpu"),
            max_steps=1,
            evaluation_frequency=1,
            evaluation_batches=1,
        )
        self.assertEqual([record.step for record in records], [0, 1])
        self.assertEqual(records[0].tokens_seen, 0)

    def test_instruction_format_and_split(self) -> None:
        entries = [
            {"instruction": f"Task {index}", "input": "", "output": "Done"}
            for index in range(20)
        ]
        prompt = format_instruction(entries[0], include_response_header=True)
        self.assertIn("### Instruction:\nTask 0", prompt)
        self.assertTrue(prompt.endswith("### Response:\n"))
        training, validation, test = split_instruction_data(entries)
        self.assertEqual((len(training), len(validation), len(test)), (17, 1, 2))

    def test_instruction_collation_masks_extra_padding(self) -> None:
        inputs, targets = collate_instruction_batch([[1, 2, 3], [4]], max_length=8)
        self.assertEqual(tuple(inputs.shape), (2, 3))
        self.assertEqual(targets[0].tolist(), [2, 3, 50256])
        self.assertEqual(targets[1].tolist(), [50256, -100, -100])

    def test_response_extraction(self) -> None:
        prompt = "Instruction\n\n### Response:\n"
        self.assertEqual(extract_response(prompt + "A concise answer.", prompt), "A concise answer.")
        self.assertEqual(
            extract_response(prompt + "A concise answer.<|endoftext|>padding", prompt),
            "A concise answer.",
        )


if __name__ == "__main__":
    unittest.main()
