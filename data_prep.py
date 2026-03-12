import re
from torch.utils.data import Dataset

def clean_text(s: str) -> str:
    s = s.replace('\r', ' ')
    s = re.sub(r"<[^>]+>", "", s)  # strip HTML tags
    s = re.sub(r"\s+", " ", s).strip()
    return s

def parse_pairs_from_file(path: str):
    pairs = []
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    blocks = [b.strip() for b in text.split('\n\n') if b.strip()]
    for b in blocks:
        lines = [l.strip() for l in b.splitlines() if l.strip()]
        prompt = None
        answer = None
        for l in lines:
            if 'Prompt:' in l:
                prompt = l.split('Prompt:',1)[1].strip()
            elif 'Answer:' in l:
                answer = l.split('Answer:',1)[1].strip()
        if prompt and answer:
            pairs.append((clean_text(prompt), clean_text(answer)))
    return pairs

class ChatPairDataset(Dataset):
    def __init__(self, path, tokenizer, seq_len=192):
        self.pairs = parse_pairs_from_file(path)
        self.sp = tokenizer
        self.seq_len = seq_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        prompt, answer = self.pairs[idx]
        # Merge as: prompt <sep> answer
        full = prompt + ' ' + answer
        ids = self.sp.encode(full, out_type=int)
        # shift ids by +1 so 0 can be pad
        ids = [i+1 for i in ids]
        if len(ids) > self.seq_len:
            ids = ids[:self.seq_len]
        return ids

def collate_fn(batch, pad_id=0, seq_len=192):
    import torch
    batch = [b for b in batch]
    max_l = max(len(b) for b in batch)
    max_l = min(max_l, seq_len)
    out = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    for i, b in enumerate(batch):
        ln = min(len(b), max_l)
        out[i, :ln] = torch.tensor(b[:ln], dtype=torch.long)
    return out
