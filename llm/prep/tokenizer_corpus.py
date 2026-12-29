import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from llm.prep.wikitext import iter_text_rows


def sample_rows(rows, limit, rng):
    if limit < 1:
        raise ValueError('sample limit must be positive')

    sample = []
    seen = 0
    for row in rows:
        text = (row or '').strip()
        if not text:
            continue
        seen += 1
        if len(sample) < limit:
            sample.append(text)
            continue
        index = rng.randrange(seen)
        if index < limit:
            sample[index] = text
    return sample


def iter_jsonl_text(path):
    with Path(path).open('r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid JSON in {path} at line {line_number}') from error
            text = row.get('text') if isinstance(row, dict) else None
            if isinstance(text, str) and text.strip():
                yield text


def iter_wikipedia_article_samples(parquet_paths, max_chars):
    if max_chars < 1:
        raise ValueError('max_chars must be positive')
    for path in parquet_paths:
        parquet = pq.ParquetFile(path)
        missing_columns = {'title', 'text'} - set(parquet.schema_arrow.names)
        if missing_columns:
            raise ValueError(f'{path} is missing required columns: {sorted(missing_columns)}')
        for batch in parquet.iter_batches(columns=['title', 'text'], batch_size=256):
            titles = batch.column(0).to_pylist()
            texts = batch.column(1).to_pylist()
            for title, text in zip(titles, texts):
                title = (title or '').strip()
                text = (text or '').strip()
                if not title or not text:
                    continue
                snippet = text[:max_chars]
                if len(text) > max_chars and ' ' in snippet:
                    snippet = snippet.rsplit(' ', 1)[0]
                yield f'= {title} =\n{snippet}'


def train_parquet_files(data_dir):
    files = sorted(Path(data_dir).glob('train-*.parquet'))
    if not files:
        raise FileNotFoundError(f'No training Parquet files found in {data_dir}')
    return files


def write_corpus(output_path, groups):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with output_path.open('w', encoding='utf-8', newline='\n') as output:
        for source, rows in groups.items():
            count = 0
            for row in rows:
                text = (row or '').replace('\r\n', '\n').replace('\r', '\n').strip()
                if not text:
                    continue
                output.write(text)
                output.write('\n')
                count += 1
            counts[source] = count
    if not any(counts.values()):
        raise ValueError('No tokenizer training text was written')
    return counts


def build_tokenizer_corpus(
    wikitext_dir,
    wikipedia_dir,
    oasst_train,
    arc_train,
    nasa_train,
    output_path,
    max_wikitext_rows=50000,
    max_wikipedia_articles=10000,
    max_dialogues=20000,
    wikipedia_chars=2048,
    seed=17,
):
    rng = random.Random(seed)
    wikitext_files = train_parquet_files(wikitext_dir)
    wikipedia_files = train_parquet_files(wikipedia_dir)

    groups = {
        'wikitext_train': sample_rows(
            iter_text_rows(wikitext_files), max_wikitext_rows, rng
        ),
        'wikipedia_train': sample_rows(
            iter_wikipedia_article_samples(wikipedia_files, wikipedia_chars),
            max_wikipedia_articles,
            rng,
        ),
        'oasst1_train': sample_rows(
            iter_jsonl_text(oasst_train), max_dialogues, rng
        ),
        'arc_astronomy_train': list(iter_jsonl_text(arc_train)),
        'nasa_astronomy_train': list(iter_jsonl_text(nasa_train)),
    }
    counts = write_corpus(output_path, groups)

    manifest = {
        'output': str(output_path),
        'seed': seed,
        'sampling': {
            'max_wikitext_rows': max_wikitext_rows,
            'max_wikipedia_articles': max_wikipedia_articles,
            'max_dialogues': max_dialogues,
            'wikipedia_chars': wikipedia_chars,
        },
        'training_sources_only': True,
        'sources': {
            'wikitext_train': [str(path) for path in wikitext_files],
            'wikipedia_train': [str(path) for path in wikipedia_files],
            'oasst1_train': str(oasst_train),
            'arc_astronomy_train': str(arc_train),
            'nasa_astronomy_train': str(nasa_train),
        },
        'rows_written': counts,
    }
    manifest_path = Path(output_path).with_suffix('.manifest.json')
    with manifest_path.open('w', encoding='utf-8', newline='\n') as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write('\n')
    return counts, manifest_path


def main():
    parser = argparse.ArgumentParser(
        description='Build a balanced tokenizer corpus from training splits only.'
    )
    parser.add_argument('--wikitext-dir', default=r'data\WikiText103')
    parser.add_argument('--wikipedia-dir', default=r'data\Wikipedia\raw\20231101.en')
    parser.add_argument('--oasst-train', default=r'data\OASST1\prepared\train.jsonl')
    parser.add_argument('--arc-train', default=r'data\Astronomy\arc_easy\train.jsonl')
    parser.add_argument('--nasa-train', default=r'data\Astronomy\nasa_curated\train.jsonl')
    parser.add_argument('--out', default=r'data\Tokens\v2\tokenizer_corpus.txt')
    parser.add_argument('--max-wikitext-rows', type=int, default=50000)
    parser.add_argument('--max-wikipedia-articles', type=int, default=10000)
    parser.add_argument('--max-dialogues', type=int, default=20000)
    parser.add_argument('--wikipedia-chars', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()

    if min(
        args.max_wikitext_rows,
        args.max_wikipedia_articles,
        args.max_dialogues,
        args.wikipedia_chars,
    ) < 1:
        parser.error('sampling limits must be positive')

    counts, manifest_path = build_tokenizer_corpus(
        args.wikitext_dir,
        args.wikipedia_dir,
        args.oasst_train,
        args.arc_train,
        args.nasa_train,
        args.out,
        args.max_wikitext_rows,
        args.max_wikipedia_articles,
        args.max_dialogues,
        args.wikipedia_chars,
        args.seed,
    )
    for source, count in counts.items():
        print(f'{source}: {count} rows', flush=True)
    print(f'Tokenizer corpus -> {args.out}', flush=True)
    print(f'Source manifest -> {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
