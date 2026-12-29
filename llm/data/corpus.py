import re
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm
import torch

from llm.data.quality import iter_prose_articles


_ARTICLE_HEADING = re.compile(r'^= (?!\=).+ =$')
_CHUNK_COLUMNS = ('input_ids', 'labels', 'attention_mask')


def iter_parquet_rows(parquet_paths, columns, batch_size):
    for path in parquet_paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=columns, batch_size=batch_size):
            yield from zip(*(batch.column(index).to_pylist() for index in range(len(columns))))


def iter_token_ids(text_rows, sp):
    end_ids = sp.encode('<|endoftext|>', out_type=int)
    has_text = False
    for raw_text in text_rows:
        text = (raw_text or '').strip()
        if not text:
            continue
        if _ARTICLE_HEADING.match(text):
            if has_text:
                yield from end_ids
            has_text = True
        yield from sp.encode(text + '\n', out_type=int)
    if has_text:
        yield from end_ids


def _make_chunk(token_ids, seq_len, pad_id):
    valid_len = len(token_ids)
    input_ids = token_ids + [pad_id] * (seq_len - valid_len)
    labels = token_ids + [-100] * (seq_len - valid_len)
    attention_mask = [1] * valid_len + [0] * (seq_len - valid_len)
    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.int32),
        'labels': torch.tensor(labels, dtype=torch.int32),
        'attention_mask': torch.tensor(attention_mask, dtype=torch.uint8),
    }


def iter_chunks(text_rows, sp, seq_len):
    if seq_len < 2:
        raise ValueError('seq_len must be at least 2')
    pad_id = sp.pad_id()
    pending = []
    for token_id in iter_token_ids(text_rows, sp):
        pending.append(token_id)
        if len(pending) == seq_len:
            yield _make_chunk(pending, seq_len, pad_id)
            pending = []
    if len(pending) > 1:
        yield _make_chunk(pending, seq_len, pad_id)


def write_chunk_shards(chunks, output_dir, split, shard_size, empty_error):
    if shard_size < 1:
        raise ValueError('shard_size must be positive')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard = []
    shard_idx = 0
    total_chunks = 0

    def save_shard(items):
        nonlocal shard_idx, total_chunks
        columns = {
            key: torch.stack([chunk[key] for chunk in items])
            for key in _CHUNK_COLUMNS
        }
        path = output_dir / f'{split}.shard{shard_idx}.pt'
        torch.save({'chunks': columns}, path)
        total_chunks += len(items)
        print(f'Saved {path} ({len(items)} chunks)', flush=True)
        shard_idx += 1

    for chunk in chunks:
        shard.append(chunk)
        if len(shard) >= shard_size:
            save_shard(shard)
            shard = []
    if shard:
        save_shard(shard)
    if total_chunks == 0:
        raise ValueError(empty_error)
    return total_chunks


def write_token_shards(
    text_rows,
    tokenizer_path,
    output_dir,
    seq_len,
    shard_size,
    split='train',
    quality_filter=False,
    min_article_words=150,
    min_article_sentences=5,
    min_prose_ratio=0.65,
    empty_error=None,
):
    sp = spm.SentencePieceProcessor()
    if not sp.load(tokenizer_path):
        raise RuntimeError(f'Failed to load tokenizer: {tokenizer_path}')

    filter_stats = {}
    if quality_filter:
        text_rows = iter_prose_articles(
            text_rows,
            stats=filter_stats,
            min_words=min_article_words,
            min_sentences=min_article_sentences,
            min_prose_ratio=min_prose_ratio,
        )

    chunk_count = write_chunk_shards(
        iter_chunks(text_rows, sp, seq_len),
        output_dir,
        split,
        shard_size,
        empty_error or f'No text chunks generated for {split}',
    )
    print(f'{split}: {chunk_count} chunks at seq_len={seq_len}', flush=True)
    if quality_filter:
        print(
            f'{split}: quality filter accepted {filter_stats["accepted_articles"]} articles, '
            f'rejected {filter_stats["rejected_articles"]}',
            flush=True,
        )
    return chunk_count, filter_stats
