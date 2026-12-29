#!/usr/bin/env python3
"""Count tokens in a corpus using a SentencePiece model.

Usage:
  python -m llm.cli.count_tokens --model tokenizer.model --data-dir data --sample-dir sample
"""
import argparse
from pathlib import Path
import sentencepiece as spm


def count_tokens_for_file(sp, path: Path):
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return 0
    ids = sp.encode(text, out_type=int)
    return len(ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to SentencePiece model (tokenizer.model)")
    p.add_argument("--data-dir", default="data", help="Directory with train files")
    p.add_argument("--sample-dir", default="sample", help="Optional sample directory")
    p.add_argument("--ext", default="txt", help="File extension to count (default: txt)")
    args = p.parse_args()

    sp = spm.SentencePieceProcessor()
    sp.load(args.model)

    data_path = Path(args.data_dir)
    sample_path = Path(args.sample_dir)

    files = list(data_path.rglob(f"*.{args.ext}")) + list(sample_path.rglob(f"*.{args.ext}"))
    files = [f for f in files if f.is_file()]

    total = 0
    per_file = []
    for f in files:
        cnt = count_tokens_for_file(sp, f)
        per_file.append((f, cnt))
        total += cnt

    print(f"Files counted: {len(per_file)}")
    print(f"Total tokens: {total:,}")

    per_file.sort(key=lambda x: x[1], reverse=True)
    print("\nTop 10 files by token count:")
    for f, c in per_file[:10]:
        print(f"  {f}: {c:,}")

    goal = 2_000_000_000
    deficit = goal - total
    if deficit <= 0:
        print("\nGoal reached: you have >= 2,000,000,000 tokens.")
    else:
        print(f"\nTokens needed to reach 2B: {deficit:,}")


if __name__ == "__main__":
    main()
