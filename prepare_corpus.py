import argparse
import re
import sentencepiece as spm
import torch
from typing import List


def parse_pairs(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    blocks = [b.strip() for b in text.split('\n\n') if b.strip()]
    pairs = []
    for b in blocks:
        lines = [l.strip() for l in b.splitlines() if l.strip()]
        prompt_line = None
        answer_line = None
        for l in lines:
            if 'Prompt:' in l:
                prompt_line = l
            elif 'Answer:' in l:
                answer_line = l
        if not prompt_line or not answer_line:
            continue
        m = re.match(r"^\s*(\[[^\]]+\])", prompt_line)
        style = m.group(1) if m else None
        if not style:
            m2 = re.search(r"\[(Friendly|Formal|Humorous|Teacher|Assistant)\]", answer_line)
            style = m2.group(0) if m2 else ''

        prompt_text = prompt_line.split('Prompt:', 1)[1].strip()
        if 'Answer:' in answer_line:
            ans_part = answer_line.split('Answer:', 1)[1].strip()
        else:
            ans_part = answer_line

        ans_part = re.sub(r"^\s*\[[^\]]+\]\s*", '', ans_part)

        combined = f"{style} {prompt_text} {ans_part}".strip()
        pairs.append(combined)
    return pairs


def tokenize_and_split(lines: List[str], sp_model: str, seq_len: int = 192):
    sp = spm.SentencePieceProcessor()
    sp.load(sp_model)
    tokenized = []
    for s in lines:
        ids = sp.encode(s, out_type=int)
        ids = [i + 1 for i in ids]
        for i in range(0, len(ids), seq_len):
            tokenized.append(ids[i:i + seq_len])
    return tokenized


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='sample_data/en.txt')
    p.add_argument('--tokenizer', default='tokenizer.model')
    p.add_argument('--seq-len', type=int, default=192)
    p.add_argument('--out', default='tokenized.pt')
    args = p.parse_args()

    lines = parse_pairs(args.input)
    tokenized = tokenize_and_split(lines, args.tokenizer, seq_len=args.seq_len)

    print(f'Parsed {len(lines)} examples -> {len(tokenized)} token blocks (seq_len={args.seq_len})')
    torch.save({'token_blocks': tokenized}, args.out)
    print(f'Saved tokenized dataset to {args.out}')

    print('\nTo load as a DataLoader:')
    print('from torch.utils.data import DataLoader, Dataset')
    print("class TokenizedDataset(Dataset):\n  def __init__(self, blocks):\n    self.data = blocks\n  def __len__(self):\n    return len(self.data)\n  def __getitem__(self, idx):\n    import torch\n    return torch.tensor(self.data[idx], dtype=torch.long)")
