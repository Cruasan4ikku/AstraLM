import argparse
import json
import os
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

from llm.data.corpus import iter_parquet_rows, write_token_shards as write_corpus_token_shards


DATASET = 'wikimedia/wikipedia'
CONFIG = '20231101.en'
LICENSE = ['CC-BY-SA-3.0', 'GFDL']
DATASET_CARD = 'https://huggingface.co/datasets/wikimedia/wikipedia'
PARQUET_API = f'https://huggingface.co/api/datasets/{DATASET}/parquet/{CONFIG}/train'
USER_AGENT = 'LLM-wikipedia-prep/1.0'


def select_shard_indices(total_shards, requested_shards):
    if total_shards < 1:
        raise ValueError('The dataset has no parquet shards')
    if requested_shards < 1 or requested_shards > total_shards:
        raise ValueError(
            f'requested_shards must be between 1 and {total_shards}, got {requested_shards}'
        )
    if requested_shards == 1:
        return [total_shards // 2]
    return [
        round(index * (total_shards - 1) / (requested_shards - 1))
        for index in range(requested_shards)
    ]


def get_parquet_urls():
    request = urllib.request.Request(PARQUET_API, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        urls = json.load(response)
    if not isinstance(urls, list) or not urls or any(
        not isinstance(url, str) or not url.startswith('https://') for url in urls
    ):
        raise ValueError(f'Unexpected parquet manifest from {PARQUET_API}')
    return urls


def validate_parquet(path):
    parquet = pq.ParquetFile(path)
    missing_columns = {'title', 'text'} - set(parquet.schema_arrow.names)
    if missing_columns:
        raise ValueError(f'{path} is missing required columns: {sorted(missing_columns)}')
    if parquet.metadata.num_rows < 1:
        raise ValueError(f'{path} contains no rows')


def download_parquet(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        validate_parquet(destination)
        print(f'Using existing {destination}', flush=True)
        return

    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=destination.name + '.',
            suffix='.part',
            delete=False,
        ) as temp_file:
            temp_path = temp_file.name
            with urllib.request.urlopen(request, timeout=120) as response:
                expected_length = response.headers.get('Content-Length')
                total_bytes = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    temp_file.write(chunk)
                    total_bytes += len(chunk)
        if expected_length and total_bytes != int(expected_length):
            raise IOError(
                f'Incomplete download for {url}: expected {expected_length} bytes, '
                f'received {total_bytes}'
            )
        validate_parquet(temp_path)
        os.replace(temp_path, destination)
        temp_path = None
        print(f'Downloaded {destination} ({total_bytes} bytes)', flush=True)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def iter_article_text_rows(parquet_paths, batch_size=256):
    for title, text in iter_parquet_rows(parquet_paths, ['title', 'text'], batch_size):
        title = (title or '').strip()
        text = (text or '').strip()
        if title and text:
            yield f'= {title} ='
            yield text


def write_token_shards(
    parquet_paths,
    tokenizer_path,
    output_dir,
    seq_len,
    shard_size,
    quality_filter=False,
    min_article_words=150,
    min_article_sentences=5,
    min_prose_ratio=0.65,
    filter_stats=None,
):
    chunk_count, stats = write_corpus_token_shards(
        iter_article_text_rows(parquet_paths),
        tokenizer_path,
        output_dir,
        seq_len,
        shard_size,
        quality_filter=quality_filter,
        min_article_words=min_article_words,
        min_article_sentences=min_article_sentences,
        min_prose_ratio=min_prose_ratio,
        empty_error='No Wikipedia text chunks were generated',
    )
    if filter_stats is not None:
        filter_stats.update(stats)
    return chunk_count


def main():
    parser = argparse.ArgumentParser(
        description='Download a spread of English Wikipedia shards and tokenize them for pretraining.'
    )
    parser.add_argument('--data-dir', default=r'data\Wikipedia')
    parser.add_argument('--tokenizer', default=r'data\Tokens\tokenizer.model')
    parser.add_argument('--shards', type=int, default=4, help='Number of evenly spaced parquet shards')
    parser.add_argument('--seq-len', type=int, default=256)
    parser.add_argument('--shard-size', type=int, default=20000)
    parser.add_argument('--out-dir', help='Output directory for token shards and source metadata')
    parser.add_argument('--quality-filter', action='store_true')
    parser.add_argument('--min-article-words', type=int, default=150)
    parser.add_argument('--min-article-sentences', type=int, default=5)
    parser.add_argument('--min-prose-ratio', type=float, default=0.65)
    args = parser.parse_args()
    if args.seq_len < 2:
        parser.error('--seq-len must be at least 2')
    if args.shards < 1:
        parser.error('--shards must be positive')
    if args.shard_size < 1:
        parser.error('--shard-size must be positive')
    if args.min_article_words < 1 or args.min_article_sentences < 1:
        parser.error('article word and sentence thresholds must be positive')
    if not 0.0 <= args.min_prose_ratio <= 1.0:
        parser.error('--min-prose-ratio must be between 0 and 1')

    data_dir = Path(args.data_dir)
    urls = get_parquet_urls()
    indices = select_shard_indices(len(urls), args.shards)
    raw_dir = data_dir / 'raw' / CONFIG
    parquet_paths = []
    sources = []
    for index in indices:
        path = raw_dir / f'train-{index:05d}-of-{len(urls):05d}.parquet'
        download_parquet(urls[index], path)
        parquet_paths.append(path)
        sources.append({
            'shard_index': index,
            'url': urls[index],
            'file': str(path),
            'bytes': path.stat().st_size,
        })

    shard_label = '_'.join(str(index) for index in indices)
    output_dir = (
        Path(args.out_dir)
        if args.out_dir
        else data_dir / 'tokens' / f'train_shards_{shard_label}'
    )
    filter_stats = {}
    chunk_count = write_token_shards(
        parquet_paths,
        args.tokenizer,
        output_dir,
        args.seq_len,
        args.shard_size,
        quality_filter=args.quality_filter,
        min_article_words=args.min_article_words,
        min_article_sentences=args.min_article_sentences,
        min_prose_ratio=args.min_prose_ratio,
        filter_stats=filter_stats,
    )
    metadata = {
        'dataset': DATASET,
        'config': CONFIG,
        'split': 'train',
        'license': LICENSE,
        'dataset_card': DATASET_CARD,
        'attribution': 'Wikimedia Foundation contributors',
        'source_api': PARQUET_API,
        'selected_shards': sources,
        'selection': 'Evenly spaced shard indices across the English training split.',
        'tokenizer': args.tokenizer,
        'sequence_length': args.seq_len,
        'chunks': chunk_count,
        'prepared_at': datetime.now(timezone.utc).isoformat(),
    }
    if args.quality_filter:
        metadata['quality_filter'] = {
            'min_article_words': args.min_article_words,
            'min_article_sentences': args.min_article_sentences,
            'min_prose_ratio': args.min_prose_ratio,
            **filter_stats,
        }
    metadata_path = output_dir / 'source_metadata.json'
    with metadata_path.open('w', encoding='utf-8', newline='\n') as output:
        json.dump(metadata, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(f'Token shards -> {output_dir}', flush=True)
    print(f'Source metadata -> {metadata_path}', flush=True)


if __name__ == '__main__':
    main()
