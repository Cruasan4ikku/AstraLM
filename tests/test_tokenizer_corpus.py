import json
import random
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from llm.prep.tokenizer_corpus import (
    build_tokenizer_corpus,
    iter_jsonl_text,
    sample_rows,
    train_parquet_files,
)


class TokenizerCorpusTests(unittest.TestCase):
    def test_sample_rows_is_capped_and_deterministic(self):
        rows = [f'row {index}' for index in range(20)]

        first = sample_rows(rows, 5, random.Random(17))
        second = sample_rows(rows, 5, random.Random(17))

        self.assertEqual(len(first), 5)
        self.assertEqual(first, second)

    def test_jsonl_reader_returns_text_and_reports_invalid_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'train.jsonl'
            path.write_text(
                '{"text":"example"}\n{"metadata":"ignored"}\n',
                encoding='utf-8',
            )
            self.assertEqual(list(iter_jsonl_text(path)), ['example'])

            path.write_text('not json\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'line 1'):
                list(iter_jsonl_text(path))

    def test_build_uses_train_parquet_and_records_source_counts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            wikitext = root / 'wikitext'
            wikipedia = root / 'wikipedia'
            wikitext.mkdir()
            wikipedia.mkdir()
            pq.write_table(pa.table({'text': ['general prose']}), wikitext / 'train-0.parquet')
            pq.write_table(pa.table({'text': ['must not leak']}), wikitext / 'validation-0.parquet')
            pq.write_table(
                pa.table({'title': ['Astronomy'], 'text': ['A long article body.']}),
                wikipedia / 'train-0.parquet',
            )

            oasst = root / 'oasst.jsonl'
            arc = root / 'arc.jsonl'
            nasa = root / 'nasa.jsonl'
            oasst.write_text('{"text":"<|user|> Hi\\n<|assistant|> Hello"}\n', encoding='utf-8')
            arc.write_text('{"text":"ARC astronomy"}\n', encoding='utf-8')
            nasa.write_text('{"text":"NASA astronomy"}\n', encoding='utf-8')
            output = root / 'v2' / 'corpus.txt'

            counts, manifest_path = build_tokenizer_corpus(
                wikitext,
                wikipedia,
                oasst,
                arc,
                nasa,
                output,
                max_wikitext_rows=10,
                max_wikipedia_articles=10,
                max_dialogues=10,
                wikipedia_chars=64,
            )
            corpus = output.read_text(encoding='utf-8')
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

        self.assertIn('general prose', corpus)
        self.assertIn('<|assistant|>', corpus)
        self.assertNotIn('must not leak', corpus)
        self.assertEqual(counts['arc_astronomy_train'], 1)
        self.assertEqual(counts['nasa_astronomy_train'], 1)
        self.assertTrue(manifest['training_sources_only'])
        self.assertEqual(manifest['rows_written'], counts)

    def test_train_parquet_files_excludes_validation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / 'train-1.parquet').touch()
            (root / 'validation-0.parquet').touch()
            self.assertEqual(
                [path.name for path in train_parquet_files(root)],
                ['train-1.parquet'],
            )


if __name__ == '__main__':
    unittest.main()
