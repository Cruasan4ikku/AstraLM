#!/usr/bin/env python3
"""Detect and count tokens in a binary token file.

The script tries several heuristics in order:
- `numpy.fromfile` as int32/int64
- `torch.load` if the file is a torch-saved tensor/list
- treat file as whitespace-separated text of ids
- fallback: estimate by file size / 4 (assuming int32)

Usage:
  python -m llm.cli.count_tokens_bin data/Tokens/token.bin
"""
import argparse
from pathlib import Path
import os
import sys


def try_numpy(path: Path):
    try:
        import numpy as np
    except Exception:
        return None
    for dtype in ("<i4", "<i8", ">i4", ">i8"):
        try:
            arr = np.fromfile(str(path), dtype=dtype)
            if arr.size > 0:
                return (int(arr.size), f"numpy {dtype}")
        except Exception:
            continue
    return None


def try_torch(path: Path):
    try:
        import torch
    except Exception:
        return None
    try:
        obj = torch.load(str(path), map_location="cpu")
    except Exception:
        return None
    if hasattr(obj, "numel"):
        return (int(obj.numel()), "torch tensor")
    if isinstance(obj, (list, tuple)):
        if all(isinstance(x, int) for x in obj):
            return (len(obj), "torch list of ints")
        try:
            total = 0
            for x in obj:
                if hasattr(x, "numel"):
                    total += int(x.numel())
                elif isinstance(x, (list, tuple)):
                    total += len(x)
            if total > 0:
                return (total, "torch list of sequences")
        except Exception:
            pass
    return None


def try_text_whitespace(path: Path):
    try:
        s = path.read_text(encoding="utf-8")
    except Exception:
        return None
    parts = s.split()
    if len(parts) > 0 and all(p.lstrip("-+").isdigit() for p in parts[:100]):
        return (len(parts), "whitespace-separated ids")
    return None


def estimate_by_size(path: Path):
    size = path.stat().st_size
    if size == 0:
        return (0, "empty file")
    if size % 4 == 0:
        return (size // 4, "estimated int32 by filesize")
    return (size, "bytes (unknown encoding)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", help="Path to binary token file")
    args = p.parse_args()

    path = Path(args.path)
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(2)

    print(f"Analyzing {path}...")

    for fn in (try_numpy, try_torch, try_text_whitespace):
        try:
            res = fn(path)
        except Exception:
            res = None
        if res:
            count, kind = res
            print(f"Detected format: {kind}")
            print(f"Token count: {count:,}")
            return

    count, kind = estimate_by_size(path)
    print(f"Fallback detection: {kind}")
    print(f"Value: {count:,}")


if __name__ == "__main__":
    main()
