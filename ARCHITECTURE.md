# Architecture

## Overview

The project is a compact causal-language-model prototype. It uses SentencePiece
tokenization, a decoder-only Transformer with RoPE, PyTorch shard datasets,
gradient accumulation, and checkpoint resume.

The package is organized by responsibility:

```text
llm/
  core/       model and inference primitives
  data/       shard loading, corpus packing, quality filtering
  training/   training loop, replay streams, checkpoints
  prep/       source-specific dataset preparation
  cli/        command-line entry points
```

The package has no root-level Python scripts. Run commands through
`python -m llm.<area>.<module>`.

## Core Model

[llm/core/model.py](llm/core/model.py) defines:

- `TransformerBlock` — fused QKV projection, RoPE, causal attention, residual
  feed-forward block, optional KV-cache generation.
- `TransformerLM` — token embeddings, stacked blocks, final normalization,
  tied output projection, autoregressive generation.
- `KVCache` — per-layer key/value cache state.

The model uses SDPA when supported and falls back to manual causal attention.
The configured sequence length is a training limit; cache-based generation can
grow beyond it until `MAX_CACHE_LEN`.

## Inference

[llm/core/inference.py](llm/core/inference.py) centralizes:

- SentencePiece and checkpoint loading.
- Model construction from YAML configuration.
- Chat prompt formatting.
- Atomic/fallback stop-marker encoding.
- Response decoding and text cleanup.
- Raw continuation versus assistant-response decoding.

[llm/cli/generate.py](llm/cli/generate.py) is a one-shot generation command.
[llm/cli/chat.py](llm/cli/chat.py) wraps the same loader and decoding utilities
in an interactive loop.

## Data and Shards

[llm/data/shards.py](llm/data/shards.py) provides:

- `ShardedPtDataset` — lazy loading of `*.pt` shard files.
- `ShardAwareBatchSampler` — shuffled blocks that stay within shard boundaries.
- `collate_shards` — tensor batch construction.

Prepared shard files use this shape:

```python
{
    "chunks": {
        "input_ids": Tensor[N, seq_len],
        "labels": Tensor[N, seq_len],
        "attention_mask": Tensor[N, seq_len],
    }
}
```

Labels use `-100` for masked prompt or padding positions.

[llm/data/corpus.py](llm/data/corpus.py) contains shared corpus packing:

1. Read Parquet rows.
2. Insert end-of-document markers.
3. Encode text with SentencePiece.
4. Pack tokens into fixed-length chunks.
5. Write columnar shard files.

[llm/data/quality.py](llm/data/quality.py) applies prose quality heuristics,
including minimum words, sentence count, prose ratio, list-line removal, and
reference-section truncation.

[llm/data/pairs.py](llm/data/pairs.py) parses tab-separated prompt/answer files
used by older dialogue utilities.

## Preparation

[llm/prep](llm/prep) contains source-specific entry points:

- `corpus.py` — tokenizes JSONL, JSON, and tab-separated dialog/prompt files.
- `oasst1.py` — converts OASST1 messages into deterministic train/validation
  dialogue sets.
- `arc_astronomy.py` — downloads and filters ARC-Easy astronomy questions.
- `wikitext.py` — streams WikiText-103 Parquet splits.
- `wikipedia.py` — downloads selected English Wikipedia shards and writes
  source metadata.
- `tokenizer_corpus.py` — creates a train-only tokenizer corpus.

Source-specific modules should remain thin. Shared tokenization, packing,
filtering, and shard writing belong in `llm/data`.

## Training

[llm/training/train.py](llm/training/train.py) owns the optimizer loop:

1. Load YAML configuration and SentencePiece tokenizer.
2. Build the Transformer from configuration.
3. Construct primary and optional replay DataLoaders.
4. Restore model, optimizer, and step from a checkpoint when requested.
5. Accumulate gradients for `grad_accum` micro-batches.
6. Clip gradients, update AdamW, and log average loss.
7. Rotate periodic checkpoints and write `final.pt`.

[llm/training/data.py](llm/training/data.py) builds shard DataLoaders and
cycles primary/replay batches. Replay frequency is controlled by
`--replay-every`.

[llm/training/checkpointing.py](llm/training/checkpointing.py) writes
checkpoints atomically and restores model/optimizer state.

Checkpoint shape:

```python
{
    "model_state": model.state_dict(),
    "optim_state": optimizer.state_dict(),
    "step": optimizer_step,
}
```

## Evaluation and Generation

[llm/cli/evaluate.py](llm/cli/evaluate.py) loads the model and validation
shards, computes cross-entropy over target tokens, and reports loss and
perplexity.

Generation supports:

- greedy or sampled decoding;
- top-k and nucleus sampling;
- repetition penalty;
- stop sequences;
- raw continuation or chat-response decoding.

The CLI uses the selected YAML configuration; model dimensions and tokenizer
vocabulary must agree with the checkpoint.

## CLI Map

Main commands:

```text
python -m llm.training.train
python -m llm.cli.evaluate
python -m llm.cli.generate
python -m llm.cli.chat
python -m llm.prep.corpus
python -m llm.prep.oasst1
python -m llm.prep.arc_astronomy
python -m llm.prep.wikitext
python -m llm.prep.wikipedia
python -m llm.prep.tokenizer_corpus
```

Supporting CLI utilities live under `llm/cli`:

- token counting and binary token inspection;
- tokenizer special-marker inspection;
- shard and pair inspection;
- tokenizer encoding and sentence splitting;
- initial checkpoint creation.

## Configuration

YAML configuration is split into `model`, `training`, and `generation`
sections. The model section controls dimensions and sequence length; the
training section controls learning rate, gradient accumulation, checkpoint
interval, and device.

The configured `vocab_size` is informational in some paths: training and
inference derive the actual vocabulary from SentencePiece.

## Tests

Tests are in `tests/` and exercise:

- shard indexing and sampling;
- replay mixing;
- checkpoint round trips and rotation;
- corpus quality filtering;
- WikiText and Wikipedia preparation;
- tokenizer corpus sampling;
- OASST1 and ARC preparation;
- generation decoding and stop sequences;
- model attention behavior.

Run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Extension Guidelines

- Put reusable behavior in `llm/core`, `llm/data`, or `llm/training`.
- Keep CLI modules focused on argument parsing and output.
- Keep source-specific preparation logic in `llm/prep`.
- Preserve checkpoint shape and token IDs unless a migration is explicit.
- Add a focused test for behavior changes.
