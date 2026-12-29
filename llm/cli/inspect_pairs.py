import argparse
import json
import random
import os
from collections import Counter

"""
Inspect `pairs.jsonl` and produce simple histograms and sample inspection.
Usage:
  python -m llm.cli.inspect_pairs --pairs data/Tokens/pairs.jsonl --samples 10

Outputs: sample lines and histograms (lengths, speakers-per-chat, repetition ratio buckets)
"""


def load_sample(pairs_path, n):
    total = 0
    samples = []
    with open(pairs_path, 'r', encoding='utf-8') as f:
        for line in f:
            total += 1
            if len(samples) < n:
                samples.append(json.loads(line))
            else:
                idx = random.randint(0, total - 1)
                if idx < n:
                    samples[idx] = json.loads(line)
    return samples


def token_count_whitespace(text):
    return len(text.split())


def speakers_in_input(input_text):
    parts = [p.strip() for p in input_text.split('\n') if ':' in p]
    speakers = set()
    for p in parts:
        sp = p.split(':', 1)[0].strip()
        speakers.add(sp)
    return len(speakers)


def repetition_ratio(text):
    toks = text.split()
    if not toks:
        return 1.0
    return len(set(toks)) / len(toks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pairs', required=True)
    p.add_argument('--samples', type=int, default=10)
    args = p.parse_args()

    if not os.path.exists(args.pairs):
        print('pairs file not found:', args.pairs)
        return

    samples = load_sample(args.pairs, args.samples)
    in_lens = []
    out_lens = []
    speakers_counts = Counter()
    rep_buckets = Counter()

    with open(args.pairs, 'r', encoding='utf-8') as f:
        for line in f:
            j = json.loads(line)
            il = token_count_whitespace(j.get('input',''))
            ol = token_count_whitespace(j.get('output',''))
            in_lens.append(il)
            out_lens.append(ol)
            sp = speakers_in_input(j.get('input',''))
            speakers_counts[sp] += 1
            r = repetition_ratio(j.get('output',''))
            if r < 0.2:
                rep_buckets['<0.2'] += 1
            elif r < 0.5:
                rep_buckets['0.2-0.5'] += 1
            elif r < 0.8:
                rep_buckets['0.5-0.8'] += 1
            else:
                rep_buckets['0.8-1.0'] += 1

    def hist(arr, name):
        if not arr:
            print(name, 'no data')
            return
        arr.sort()
        n = len(arr)
        q = lambda p: arr[int(n * p)]
        print(f'{name}: n={n} min={arr[0]} p10={q(0.1)} med={q(0.5)} p90={q(0.9)} max={arr[-1]}')

    print('Samples:')
    for s in samples:
        print('---')
        print('SRC:', s.get('source_file'))
        print('INPUT:', s.get('input')[:400].replace('\n',' | '))
        print('OUTPUT:', s.get('output')[:400].replace('\n',' | '))

    hist(in_lens, 'input lengths')
    hist(out_lens, 'output lengths')
    print('speakers per chat counts (top 10):', speakers_counts.most_common(10))
    print('repetition buckets:', dict(rep_buckets))


if __name__ == '__main__':
    main()
