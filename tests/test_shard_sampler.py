import unittest
import tempfile
from pathlib import Path

from llm.data.pairs import parse_pairs_from_file
from llm.data.shards import ShardAwareBatchSampler


class FakeShardedDataset:
    shard_counts = [5, 4]
    offsets = [0, 5, 9]


class ShardAwareBatchSamplerTests(unittest.TestCase):
    def test_parses_tab_separated_prompt_answer_pairs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'pairs.txt'
            path.write_text('Question?\tAnswer.\n\nIgnored line\n', encoding='utf-8')

            pairs = parse_pairs_from_file(path)

        self.assertEqual(pairs, [('Question?', 'Answer.')])

    def test_shuffles_items_without_mixing_shards_or_dropping_examples(self):
        sampler = ShardAwareBatchSampler(FakeShardedDataset(), batch_size=2, block_size=2)
        batches = list(sampler)

        self.assertEqual(len(batches), 5)
        self.assertEqual(sorted(index for batch in batches for index in batch), list(range(9)))
        for batch in batches:
            self.assertTrue(all(index < 5 for index in batch) or all(index >= 5 for index in batch))


if __name__ == '__main__':
    unittest.main()
