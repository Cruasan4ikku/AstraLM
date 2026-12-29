import argparse
import os
import re
import unicodedata
import random
import json
import hashlib
import sentencepiece as spm
import torch
from typing import Iterable, List
from hashlib import blake2b


def has_supervised_tokens(labels):
    return any(token_id != -100 for token_id in labels)


def sliding_window_starts(length, seq_len, stride):
    if length <= seq_len:
        return [0]
    last_start = length - seq_len
    starts = list(range(0, last_start + 1, max(1, stride)))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def norm_basic(s: str) -> str:
    s = unicodedata.normalize('NFKC', s or '')
    s = s.lower().strip()
    s = re.sub(r'\s+', ' ', s)
    return s


def normalize_style_raw(s: str) -> str:
    s2 = (s or '').strip()
    if s2.startswith('[') and s2.endswith(']'):
        s2 = s2[1:-1].strip()
    return norm_basic(s2)


class SimpleBloom:
    def __init__(self, m_bits: int = 8_000_000, k: int = 4):
        self.m = int(m_bits)
        self.k = int(k)
        self._bytes = bytearray((self.m + 7) // 8)

    def _positions(self, data: bytes):
        for i in range(self.k):
            h = blake2b(data + bytes([i]), digest_size=8).digest()
            pos = int.from_bytes(h, 'little') % self.m
            yield pos

    def add(self, data: bytes):
        for pos in self._positions(data):
            byte_idx = pos >> 3
            bit = 1 << (pos & 7)
            self._bytes[byte_idx] |= bit

    def __contains__(self, data: bytes):
        for pos in self._positions(data):
            byte_idx = pos >> 3
            bit = 1 << (pos & 7)
            if not (self._bytes[byte_idx] & bit):
                return False
        return True



def parse_pairs(path: str):
    _, ext = os.path.splitext(path)
    ext = (ext or '').lower()
    if ext in ('.jsonl', '.json'):
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = obj.get('text') or obj.get('dialog') or obj.get('conversation')
                if not text or not isinstance(text, str):
                    continue
                yield {'text': text}
        return

    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            prompt = parts[0].strip()
            answer = parts[1].strip()
            if not prompt or not answer:
                continue
            try:
                if prompt.count(':') >= 2 and any(c.isdigit() for c in prompt[:5]):
                    continue
            except Exception:
                pass
            yield {'style': '', 'prompt': prompt, 'answer': answer}


def tokenize_and_split(pairs: Iterable[dict], sp_model: str, seq_len: int = 192, stride: int | None = None):
    sp = spm.SentencePieceProcessor()
    sp.load(sp_model)
    if stride is None:
        stride = seq_len // 2

    user_marker = '<|user|>'
    assistant_marker = '<|assistant|>'
    end_token = '<|endoftext|>'
    user_marker_ids = sp.encode(user_marker, out_type=int)
    user_marker_ids_pref = sp.encode(' ' + user_marker, out_type=int)
    assistant_marker_ids = sp.encode(assistant_marker, out_type=int)
    assistant_marker_ids_pref = sp.encode(' ' + assistant_marker, out_type=int)
    end_token_ids = sp.encode(end_token, out_type=int)
    end_token_ids_pref = sp.encode(' ' + end_token, out_type=int)
    for tok, bare, pref in ((user_marker, user_marker_ids, user_marker_ids_pref), (assistant_marker, assistant_marker_ids, assistant_marker_ids_pref), (end_token, end_token_ids, end_token_ids_pref)):
        marker_id = sp.piece_to_id(tok)
        if (
            marker_id == sp.unk_id()
            or bare.count(marker_id) != 1
            or pref.count(marker_id) != 1
        ):
            print(f"WARNING: token '{tok}' encoded into {len(bare)} pieces (bare) and {len(pref)} pieces (prefixed); consider training with --user_defined_symbols to make it atomic.")

    def clean_short_text(s: str) -> str:
        s = unicodedata.normalize('NFKC', s or '')
        s = s.strip()
        s = re.sub(r'\s+', ' ', s)
        return s

    def clean_dialog_text(s: str) -> str:
        s = unicodedata.normalize('NFKC', s or '')
        s = s.strip()
        s = re.sub(r'[ \t]+', ' ', s)
        s = re.sub(r'\n{3,}', '\n\n', s)
        return s

    def find_marker_positions(ids: List[int], marker_ids: List[int]) -> List[int]:
        positions = []
        m = len(marker_ids)
        if m == 0:
            return positions
        for i in range(0, len(ids) - m + 1):
            if ids[i:i + m] == marker_ids:
                positions.append(i)
        return positions

    def build_assistant_intervals(ids: List[int]):
        events = []
        for pos in find_marker_positions(ids, assistant_marker_ids):
            events.append((pos, 'assistant', len(assistant_marker_ids)))
        for pos in find_marker_positions(ids, user_marker_ids):
            events.append((pos, 'user', len(user_marker_ids)))
        for pos in find_marker_positions(ids, end_token_ids):
            events.append((pos, 'end', len(end_token_ids)))
        events.sort(key=lambda x: x[0])
        intervals = []
        for i, (pos, typ, ln) in enumerate(events):
            if typ != 'assistant':
                continue
            content_start = pos + ln
            next_pos = None
            for j in range(i + 1, len(events)):
                if events[j][0] > pos:
                    next_pos = events[j][0]
                    break
            content_end = next_pos if next_pos is not None else len(ids)
            if content_start < content_end:
                intervals.append((content_start, content_end))
        return intervals

    def is_special_position(pos: int, ids: List[int]) -> bool:
        if pos < 0 or pos >= len(ids):
            return False
        for marker in (assistant_marker_ids, user_marker_ids, end_token_ids):
            m = len(marker)
            if m == 0:
                continue
            if pos + m <= len(ids) and ids[pos:pos + m] == marker:
                return True
        return False

    def build_assistant_labels(ids: List[int], intervals, window_start: int, window_len: int):
        labels = [-100] * window_len
        window_end = window_start + window_len
        for a_start, a_end in intervals:
            overlap_start = max(a_start, window_start)
            overlap_end = min(a_end, window_end)
            for pos in range(overlap_start, overlap_end):
                if not is_special_position(pos, ids):
                    labels[pos - window_start] = ids[pos]

        for end_pos in find_marker_positions(ids, end_token_ids):
            if not any(a_end == end_pos for _, a_end in intervals):
                continue
            overlap_start = max(end_pos, window_start)
            overlap_end = min(end_pos + len(end_token_ids), window_end)
            for pos in range(overlap_start, overlap_end):
                labels[pos - window_start] = ids[pos]
        return labels

    examples = 0
    for item in pairs:
        examples += 1
        if 'text' in item:
            text = item['text']
            for v in ('<|endofdialog|>', '<|eod|>', '<|end|>', '<|endoftext|>'):
                text = text.replace(v, end_token)
            for m in (user_marker, assistant_marker, end_token, '<|endofdialog|>'):
                text = text.replace('\u00A0' + m, m)
                text = text.replace(' ' + m, m)
            text = clean_dialog_text(text)
            if end_token not in text[-64:]:
                text = text + ' ' + end_token
            ids = sp.encode(text, out_type=int)
            if not ids:
                continue
            full_ids = ids
            prompt_len = 0
            assistant_intervals = build_assistant_intervals(full_ids)

            if len(full_ids) <= seq_len:
                input_ids = full_ids[:]
                orig_len = len(input_ids)
                attention_mask = [1] * orig_len
                pad_len = seq_len - orig_len
                labels = build_assistant_labels(full_ids, assistant_intervals, 0, orig_len)
                if pad_len > 0:
                    try:
                        pad_id = sp.pad_id()
                    except Exception:
                        try:
                            pad_id = sp.piece_to_id('<pad>')
                        except Exception:
                            pad_id = 0
                    input_ids = input_ids + [pad_id] * pad_len
                    attention_mask = attention_mask + [0] * pad_len
                    labels = labels + [-100] * pad_len
                if has_supervised_tokens(labels[1:]):
                    yield {'input_ids': input_ids, 'labels': labels, 'attention_mask': attention_mask}
            else:
                for start in sliding_window_starts(len(full_ids), seq_len, stride):
                    window = full_ids[start:start + seq_len]
                    if len(window) < 1:
                        continue
                    orig_len = len(window)
                    attention_mask = [1] * orig_len
                    pad_len = seq_len - orig_len
                    labels = build_assistant_labels(full_ids, assistant_intervals, start, orig_len)
                    if pad_len > 0:
                        try:
                            pad_id = sp.pad_id()
                        except Exception:
                            try:
                                pad_id = sp.piece_to_id('<pad>')
                            except Exception:
                                pad_id = 0
                        window = window + [pad_id] * pad_len
                        attention_mask = attention_mask + [0] * pad_len
                        labels = labels + [-100] * pad_len
                    if has_supervised_tokens(labels[1:]):
                        yield {'input_ids': window, 'labels': labels, 'attention_mask': attention_mask}
            continue

        style = (item.get('style') or '').strip()
        prompt = clean_text(item.get('prompt') or '')
        answer = clean_text(item.get('answer') or '')

        allowed_styles = {'friendly', 'formal', 'humorous', 'teacher', 'assistant'}
        style_label = ''
        if style:
            style_norm = normalize_style_raw(style)
            style_label = style_norm.replace(' ', '_') if style_norm in allowed_styles else ''
        style_token = f"<|style_{style_label}|>" if style_label else ''

        prompt_part = f"{style_token} {user_marker} {prompt} {assistant_marker}"
        response_part = f" {answer} {end_token}"
        prompt_ids = sp.encode(prompt_part, out_type=int)
        response_ids = sp.encode(response_part, out_type=int)
        full_ids = prompt_ids + response_ids
        prompt_len = len(prompt_ids)

        if len(full_ids) <= seq_len:
            input_ids = full_ids[:]
            labels = ([-100] * prompt_len) + response_ids[:]
            attention_mask = [1] * len(input_ids)
            pad_len = seq_len - len(input_ids)
            if pad_len > 0:
                try:
                    pad_id = sp.pad_id()
                except Exception:
                    try:
                        pad_id = sp.piece_to_id('<pad>')
                    except Exception:
                        pad_id = 0
                input_ids = input_ids + [pad_id] * pad_len
                labels = labels + [-100] * pad_len
                attention_mask = attention_mask + [0] * pad_len
            if has_supervised_tokens(labels[1:]):
                yield {'input_ids': input_ids, 'labels': labels, 'attention_mask': attention_mask}
        else:
            for start in sliding_window_starts(len(full_ids), seq_len, stride):
                window = full_ids[start:start + seq_len]
                if len(window) < 1:
                    continue
                labels = []
                for idx_in_window, token_id in enumerate(window):
                    global_idx = start + idx_in_window
                    if global_idx < prompt_len:
                        labels.append(-100)
                    else:
                        labels.append(full_ids[global_idx])
                attention_mask = [1] * len(window)
                pad_len = seq_len - len(window)
                if pad_len > 0:
                    try:
                        pad_id = sp.pad_id()
                    except Exception:
                        try:
                            pad_id = sp.piece_to_id('<pad>')
                        except Exception:
                            pad_id = 0
                    window = window + [pad_id] * pad_len
                    labels = labels + [-100] * pad_len
                    attention_mask = attention_mask + [0] * pad_len
                if has_supervised_tokens(labels[1:]):
                    yield {'input_ids': window, 'labels': labels, 'attention_mask': attention_mask}
    return


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='sample_data/en.txt')
    p.add_argument('--input-dir', default=None, help='Directory of input files to parse (recursively)')
    p.add_argument('--tokenizer', default='tokenizer.model')
    p.add_argument('--seq-len', type=int, default=192)
    p.add_argument('--out', '--output', dest='out', default='tokenized.pt', help='Output path (tokenized .pt by default)')
    p.add_argument('--dedup', action='store_true', help='Drop duplicate prompt+answer+style examples')
    p.add_argument('--shuffle', action='store_true', help='Shuffle resulting token chunks')
    p.add_argument('--shard-size', type=int, default=20000, help='Number of chunks per shard file when saving incrementally')
    p.add_argument('--use-bloom', action='store_true', help='Use a Bloom filter for dedup (lower memory, possible false positives)')
    p.add_argument('--bloom-bits', type=int, default=8_000_000, help='Number of bits for Bloom filter (if used)')
    p.add_argument('--bloom-hashes', type=int, default=4, help='Number of hash functions for Bloom filter (if used)')
    args = p.parse_args()
    def is_text_file(fname: str) -> bool:
        return fname.lower().endswith(('.txt', '.md', '.jsonl', '.json'))

    def iter_files(input_path: str, input_dir: str | None):
        if input_dir:
            for root, dirs, fnames in os.walk(input_dir):
                for fn in sorted(fnames):
                    if not is_text_file(fn):
                        continue
                    yield os.path.join(root, fn)
        else:
            if is_text_file(os.path.basename(input_path)):
                yield input_path

    def hash_key(p: dict) -> bytes:
        if 'text' in p and p.get('text'):
            txt = p.get('text')
            t = unicodedata.normalize('NFKC', txt or '').strip()
            t = re.sub(r'[ \t]+', ' ', t)
            t = re.sub(r'\n{3,}', '\n\n', t)
            return t.encode('utf-8')
        style_norm = normalize_style_raw(p.get('style', '') or '')
        prompt = norm_basic(p.get('prompt', '') or '')
        answer = norm_basic(p.get('answer', '') or '')
        payload = f"{style_norm}\n{prompt}\n{answer}".encode('utf-8')
        return payload

    def digest_key(payload: bytes) -> bytes:
        return blake2b(b"v1|" + payload, digest_size=16).digest()

    def make_dedup(pairs_it: Iterable[dict], use_bloom: bool, bloom_bits: int, bloom_hashes: int):
        if not use_bloom:
            seen = set()
            for p in pairs_it:
                payload = hash_key(p)
                key = digest_key(payload)
                if key in seen:
                    continue
                seen.add(key)
                yield p
        else:
            bf = SimpleBloom(m_bits=bloom_bits, k=bloom_hashes)
            for p in pairs_it:
                payload = hash_key(p)
                
                if payload in bf:
                    continue
                bf.add(payload)
                yield p

    pairs_iter = (p for path in iter_files(args.input, args.input_dir) for p in parse_pairs(path))
    if args.dedup:
        pairs_iter = make_dedup(pairs_iter, args.use_bloom, args.bloom_bits, args.bloom_hashes)

    token_gen = tokenize_and_split(pairs_iter, args.tokenizer, seq_len=args.seq_len)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    shard_size = int(args.shard_size) if getattr(args, 'shard_size', None) else 0
    shard_idx = 0
    shard = []
    total_chunks = 0
    base_prefix = os.path.splitext(args.out)[0]

    for chunk in token_gen:
        shard.append(chunk)
        total_chunks += 1
        if shard_size > 0 and len(shard) >= shard_size:
            if args.shuffle:
                random.shuffle(shard)
            shard_path = f"{base_prefix}.shard{shard_idx}.pt"
            torch.save({'chunks': shard}, shard_path)
            print(f'Saved shard {shard_idx} -> {shard_path} ({len(shard)} chunks)')
            shard_idx += 1
            shard = []

    if shard:
        if args.shuffle:
            random.shuffle(shard)
        shard_path = f"{base_prefix}.shard{shard_idx}.pt"
        torch.save({'chunks': shard}, shard_path)
        print(f'Saved shard {shard_idx} -> {shard_path} ({len(shard)} chunks)')

    print(f'Completed tokenization: total chunks={total_chunks} (seq_len={args.seq_len})')

    print('\nTo load as a DataLoader:')
    print('from torch.utils.data import DataLoader, Dataset')
    print("class TokenizedDataset(Dataset):\n  def __init__(self, chunks):\n    self.data = chunks\n  def __len__(self):\n    return len(self.data)\n  def __getitem__(self, idx):\n    import torch\n    c = self.data[idx]\n    return {\n      'input_ids': torch.tensor(c['input_ids'], dtype=torch.long),\n      'labels': torch.tensor(c['labels'], dtype=torch.long),\n      'attention_mask': torch.tensor(c['attention_mask'], dtype=torch.long)\n    }")
