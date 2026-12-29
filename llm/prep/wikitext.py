import argparse
import os
from pathlib import Path

from llm.data.corpus import (
    _make_chunk,
    iter_chunks,
    iter_parquet_rows,
    iter_token_ids,
    write_token_shards,
)


def iter_text_rows(parquet_paths, batch_size=4096):
    for (text,) in iter_parquet_rows(parquet_paths, ['text'], batch_size):
        yield text


def write_split(
    parquet_paths,
    tokenizer_path,
    out_dir,
    split,
    seq_len,
    shard_size,
    quality_filter=False,
    min_article_words=150,
    min_article_sentences=5,
    min_prose_ratio=0.65,
):
    return write_token_shards(
        iter_text_rows(parquet_paths),
        tokenizer_path,
        out_dir,
        seq_len,
        shard_size,
        split=split,
        quality_filter=quality_filter,
        min_article_words=min_article_words,
        min_article_sentences=min_article_sentences,
        min_prose_ratio=min_prose_ratio,
        empty_error=f'No text chunks generated for {split}',
    )[0]


def main():
    parser = argparse.ArgumentParser(description='Stream WikiText-103 Parquet files into LM training shards.')
    parser.add_argument('--data-dir', default=r'data\WikiText103')
    parser.add_argument('--tokenizer', default=r'data\Tokens\tokenizer.model')
    parser.add_argument('--out-dir', default=r'data\WikiText103\tokens')
    parser.add_argument('--seq-len', type=int, default=256)
    parser.add_argument('--shard-size', type=int, default=20000)
    parser.add_argument('--quality-filter', action='store_true')
    parser.add_argument('--min-article-words', type=int, default=150)
    parser.add_argument('--min-article-sentences', type=int, default=5)
    parser.add_argument('--min-prose-ratio', type=float, default=0.65)
    args = parser.parse_args()
    if args.shard_size < 1:
        parser.error('--shard-size must be positive')
    if args.min_article_words < 1 or args.min_article_sentences < 1:
        parser.error('article word and sentence thresholds must be positive')
    if not 0.0 <= args.min_prose_ratio <= 1.0:
        parser.error('--min-prose-ratio must be between 0 and 1')

    root = Path(args.data_dir)
    splits = {
        'train': sorted(root.glob('train-*.parquet')),
        'validation': sorted(root.glob('validation-*.parquet')),
        'test': sorted(root.glob('test-*.parquet')),
    }
    for split, paths in splits.items():
        if not paths:
            raise FileNotFoundError(f'No {split} Parquet files found in {root}')
        write_split(paths, args.tokenizer, os.path.join(args.out_dir, split),
                    split, args.seq_len, args.shard_size,
                    quality_filter=args.quality_filter,
                    min_article_words=args.min_article_words,
                    min_article_sentences=args.min_article_sentences,
                    min_prose_ratio=args.min_prose_ratio)


if __name__ == '__main__':
    main()
