import tempfile
import unittest
from pathlib import Path

import torch

from llm.data.shards import ShardedPtDataset, collate_shards
from llm.data.corpus import write_chunk_shards
from llm.prep.wikitext import _make_chunk, iter_token_ids


class FakeSentencePiece:
    def encode(self, text, out_type=int):
        if text == '<|endoftext|>':
            return [0]
        return [ord(character) + 10 for character in text]


class ShardedTensorDatasetTests(unittest.TestCase):
    def test_shared_writer_saves_loadable_columnar_shards(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            chunks = [_make_chunk([index, index + 1], 2, 0) for index in range(3)]
            count = write_chunk_shards(
                chunks,
                temp_dir,
                split='train',
                shard_size=2,
                empty_error='No chunks',
            )

            dataset = ShardedPtDataset(temp_dir)

            self.assertEqual(count, 3)
            self.assertEqual(len(dataset), 3)
            self.assertEqual(dataset[2]['input_ids'].tolist(), [2, 3])
            self.assertTrue((Path(temp_dir) / 'train.shard1.pt').exists())

    def test_loads_columnar_chunks_and_collates_them(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'columnar.pt'
            torch.save({
                'chunks': {
                    'input_ids': torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                    'labels': torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                    'attention_mask': torch.ones((2, 2), dtype=torch.uint8),
                }
            }, path)

            dataset = ShardedPtDataset(str(path))
            batch = collate_shards([dataset[0], dataset[1]])

        self.assertEqual(batch['input_ids'].dtype, torch.long)
        self.assertEqual(batch['input_ids'].tolist(), [[1, 2], [3, 4]])
        self.assertEqual(batch['attention_mask'].tolist(), [[1, 1], [1, 1]])


class WikiTextChunkTests(unittest.TestCase):
    def test_adds_end_marker_between_top_level_articles(self):
        tokens = list(iter_token_ids(
            ['= Article One =', 'Text.', '= = Section = =', 'More text.', '= Article Two =', 'Next.'],
            FakeSentencePiece(),
        ))

        self.assertEqual(tokens.count(0), 2)

    def test_padding_masks_inputs_after_end_of_stream(self):
        chunk = _make_chunk([4, 5, 6], seq_len=5, pad_id=0)

        self.assertEqual(chunk['input_ids'].tolist(), [4, 5, 6, 0, 0])
        self.assertEqual(chunk['labels'].tolist(), [4, 5, 6, -100, -100])
        self.assertEqual(chunk['attention_mask'].tolist(), [1, 1, 1, 0, 0])


if __name__ == '__main__':
    unittest.main()
