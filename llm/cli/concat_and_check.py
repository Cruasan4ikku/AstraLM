#!/usr/bin/env python3
"""Concatenate dialogue files and check example lengths against seq_len.

Creates `data/dialogues_all.txt` and prints stats: files, examples, bytes,
and distributions for chars/words/tokens. Uses SentencePiece model if provided
to measure token lengths, otherwise falls back to word counts.
"""
import os
import glob
import argparse
import statistics

def load_sp(model_path):
    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.Load(model_path)
        return sp
    except Exception:
        return None

def split_examples(text):
    parts = [p.strip() for p in text.split('<eos>') if p.strip()]
    return [p + '\n<eos>' for p in parts]

def main():
    p = argparse.ArgumentParser(description='Concat dialogue files and check lengths')
    p.add_argument('--dialogues-dir', default=os.path.join('data','dialogues'))
    p.add_argument('--out-file', default=os.path.join('data','dialogues_all.txt'))
    p.add_argument('--model', default=os.path.join('data','Tokens','token.model'))
    p.add_argument('--seq-len', type=int, default=128)
    p.add_argument('--sample-long', type=int, default=10, help='Number of long examples to print')
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.dialogues_dir, '*.txt')))
    if not files:
        print('No dialogue files found in', args.dialogues_dir)
        return

    all_texts = []
    total_bytes = 0
    for fp in files:
        with open(fp, 'r', encoding='utf-8') as f:
            txt = f.read()
        all_texts.append(txt)
        try:
            total_bytes += os.path.getsize(fp)
        except Exception:
            total_bytes += len(txt.encode('utf-8'))

    full_text = '\n'.join(all_texts)
    with open(args.out_file, 'w', encoding='utf-8') as f:
        f.write(full_text)

    examples = split_examples(full_text)
    print(f'Files concatenated: {len(files)}')
    print(f'Output file: {args.out_file} ({total_bytes} bytes from sources)')
    print(f'Examples extracted: {len(examples)}')

    sp = load_sp(args.model)
    if sp is None:
        print('SentencePiece model not loaded (missing or failed). Token counts will be approximated by words.')

    char_lens = [len(e) for e in examples]
    word_lens = [len(e.split()) for e in examples]
    if sp:
        token_lens = [len(sp.encode(e, out_type=int)) for e in examples]
    else:
        token_lens = word_lens

    def report(name, arr):
        print(f'{name}: mean={statistics.mean(arr):.1f} median={statistics.median(arr):.1f} max={max(arr)}')

    report('Chars', char_lens)
    report('Words', word_lens)
    report('Tokens', token_lens)

    over_seq = [i for i,v in enumerate(token_lens) if v > args.seq_len]
    print(f'Examples over seq_len={args.seq_len}: {len(over_seq)} ({len(over_seq)/len(examples):.2%})')

    if args.sample_long > 0 and over_seq:
        print('\nSample long examples:')
        for idx in over_seq[:args.sample_long]:
            print(examples[idx][:400].replace('\n', ' | '))
            print()

if __name__ == '__main__':
    main()
