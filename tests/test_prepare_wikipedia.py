import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from llm.prep.wikipedia import iter_article_text_rows, select_shard_indices, write_token_shards
from llm.prep.wikitext import iter_token_ids


class FakeSentencePiece:
    def load(self, _path):
        return True

    def encode(self, text, out_type=int):
        if text == '<|endoftext|>':
            return [0]
        return [10]

    def pad_id(self):
        return 0


class PrepareWikipediaTests(unittest.TestCase):
    def test_selects_evenly_spaced_shards(self):
        self.assertEqual(select_shard_indices(41, 4), [0, 13, 27, 40])

    def test_rejects_shard_count_outside_manifest(self):
        with self.assertRaisesRegex(ValueError, 'requested_shards'):
            select_shard_indices(4, 5)

    def test_keeps_articles_separate_with_end_markers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'articles.parquet'
            pq.write_table(pa.table({
                'title': ['First article', 'Second article', 'Empty article'],
                'text': ['First text.', 'Second text.', ''],
            }), path)

            rows = list(iter_article_text_rows([path]))
            tokens = list(iter_token_ids(rows, FakeSentencePiece()))

        self.assertEqual(rows, [
            '= First article =', 'First text.',
            '= Second article =', 'Second text.',
        ])
        self.assertEqual(tokens.count(0), 2)

    def test_shared_writer_packs_wikipedia_articles(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / 'articles.parquet'
            output = Path(temp_dir) / 'tokens'
            pq.write_table(pa.table({
                'title': ['First article', 'Second article'],
                'text': ['First text.', 'Second text.'],
            }), source)

            with patch('llm.data.corpus.spm.SentencePieceProcessor', FakeSentencePiece):
                count = write_token_shards(
                    [source],
                    'unused-tokenizer.model',
                    output,
                    seq_len=2,
                    shard_size=2,
                )

            self.assertEqual(count, 3)
            self.assertTrue((output / 'train.shard1.pt').exists())


if __name__ == '__main__':
    unittest.main()
