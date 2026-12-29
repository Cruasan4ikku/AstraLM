import argparse
import sentencepiece as spm


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokenizer', default='tokenizer.model')
    p.add_argument('--input', required=True)
    p.add_argument('--output', default=None, help='Output file (defaults to <input>.tokens)')
    p.add_argument('--shift', type=int, default=1, help='Add this value to token ids (default=1)')
    args = p.parse_args()

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)

    out_path = args.output or (args.input + '.tokens')
    with open(args.input, 'r', encoding='utf-8') as fin, open(out_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            line = line.strip()
            if not line:
                fout.write('\n')
                continue
            ids = sp.encode(line, out_type=int)
            ids = [str(i + args.shift) for i in ids]
            fout.write(' '.join(ids) + '\n')

    print(f'Wrote tokenized output to {out_path}')


if __name__ == '__main__':
    main()
