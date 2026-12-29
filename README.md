# Small Causal-Chat Prototype

A local PyTorch prototype for training and evaluating a small causal language model.
The repository contains the model, data preparation, training, checkpointing,
evaluation, generation, and tokenizer utilities.

For module boundaries, data flow, and extension points, see
[ARCHITECTURE.md](ARCHITECTURE.md).

## Requirements

- Windows or another Python environment with PowerShell-compatible commands
- Python 3.10+
- PyTorch
- SentencePiece
- PyArrow
- PyYAML

Install dependencies in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The project is configured for CUDA when available, with CPU fallback.

## Project Layout

- `llm/core` — Transformer model and shared inference helpers.
- `llm/data` — shard datasets, corpus packing, quality filtering, and pair parsing.
- `llm/training` — training loop, replay mixing, and checkpoint management.
- `llm/prep` — source-specific corpus preparation.
- `llm/cli` — user-facing commands for training support, evaluation, generation,
  tokenization, and inspection.
- `config.yaml` — full-size model configuration.
- `config_small.yaml` — compact model configuration.
- `config_small_v2.yaml` — 8,192-vocabulary v2 model configuration.

## Common Commands

Run a short training smoke test:

```powershell
.\.venv\Scripts\python.exe -m llm.training.train `
  --config config_small.yaml `
  --data data\Tokens `
  --tokenizer data\Tokens\tokenizer.model `
  --out-dir checkpoints\smoke `
  --max-steps 2 `
  --batch-size 1
```

Evaluate a checkpoint:

```powershell
.\.venv\Scripts\python.exe -m llm.cli.evaluate `
  --config config_small.yaml `
  --data data\WikiText103\tokens_v2_filtered\validation `
  --tokenizer data\Tokens\v2\tokenizer.model `
  --ckpt checkpoints\wikipedia-v2-filtered-pilot-step2000\final.pt `
  --device cuda
```

Generate raw text:

```powershell
.\.venv\Scripts\python.exe -m llm.cli.generate `
  --config config_small_v2.yaml `
  --tokenizer data\Tokens\v2\tokenizer.model `
  --ckpt checkpoints\wikipedia-v2-filtered-pilot-step2000\final.pt `
  --prompt "The Moon orbits Earth because" `
  --raw-prompt `
  --greedy `
  --device cuda
```

Start interactive chat:

```powershell
.\.venv\Scripts\python.exe -m llm.cli.chat `
  --config config_small_v2.yaml `
  --tokenizer data\Tokens\v2\tokenizer.model `
  --ckpt checkpoints\wikipedia-v2-filtered-pilot-step2000\final.pt `
  --device cuda
```

## Data Preparation

The main preparation entry points are:

```text
python -m llm.prep.corpus
python -m llm.prep.oasst1
python -m llm.prep.arc_astronomy
python -m llm.prep.wikitext
python -m llm.prep.wikipedia
python -m llm.prep.tokenizer_corpus
```

Use `--help` on each module for its arguments. Prepared shards are columnar
PyTorch files containing `input_ids`, `labels`, and `attention_mask`.

## Validation

Run the complete test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Compile the package:

```powershell
.\.venv\Scripts\python.exe -m compileall -q llm tests
```

## Notes

- Checkpoint and tokenizer vocabulary must match the selected configuration.
- `--max-steps` is an absolute optimizer-step target, not an additional step count.
- Keep validation shards outside training directories.
- The repository is a prototype; model quality depends on corpus size, filtering,
  tokenizer quality, and a separate dialogue SFT stage.
