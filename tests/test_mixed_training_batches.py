import tempfile
import unittest
from pathlib import Path

import torch

from llm.training.train import iter_mixed_batches
from llm.training.data import build_shard_dataloader, load_sharded_dataset


class MixedTrainingBatchTests(unittest.TestCase):
    def test_shard_loader_returns_training_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            shard_path = Path(temp_dir) / 'train.shard0.pt'
            values = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
            torch.save({
                'chunks': {
                    'input_ids': values,
                    'labels': values,
                    'attention_mask': torch.ones_like(values, dtype=torch.uint8),
                }
            }, shard_path)

            dataset = load_sharded_dataset(str(shard_path), seq_len=3, role='training')
            loader = build_shard_dataloader(dataset, batch_size=2, num_workers=0, pin_memory=False)
            batch = next(iter(loader))

            self.assertEqual(
                sorted(batch['input_ids'].tolist()),
                [[1, 2, 3], [4, 5, 6]],
            )

    def test_replay_batches_are_inserted_at_requested_frequency(self):
        batches = iter_mixed_batches(
            ['dialog-1', 'dialog-2'],
            ['replay-1', 'replay-2'],
            replay_every=4,
        )

        self.assertEqual(
            [next(batches) for _ in range(8)],
            ['dialog-1', 'dialog-2', 'dialog-1', 'replay-1',
             'dialog-2', 'dialog-1', 'dialog-2', 'replay-2'],
        )

    def test_primary_batches_cycle_without_replay(self):
        batches = iter_mixed_batches(['dialog-1', 'dialog-2'])

        self.assertEqual(
            [next(batches) for _ in range(5)],
            ['dialog-1', 'dialog-2', 'dialog-1', 'dialog-2', 'dialog-1'],
        )

    def test_replay_frequency_must_leave_primary_batches(self):
        batches = iter_mixed_batches(['dialog'], ['replay'], replay_every=1)

        with self.assertRaises(ValueError):
            next(batches)


if __name__ == '__main__':
    unittest.main()
