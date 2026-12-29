import argparse
import os


def split_by_lines(input_path, out_prefix, sentences_per_file):
    os.makedirs(os.path.dirname(out_prefix) or '.', exist_ok=True)
    base = os.path.basename(out_prefix)
    dirn = os.path.dirname(out_prefix) or '.'

    file_idx = 1
    curr_count = 0
    out_path = os.path.join(dirn, f"{base}_{file_idx:05d}.txt")
    out = open(out_path, 'w', encoding='utf-8')
    total = 0
    try:
        with open(input_path, 'r', encoding='utf-8') as fin:
            for line in fin:
                s = line.strip()
                if not s:
                    continue
                out.write(s + '\n')
                curr_count += 1
                total += 1
                if curr_count >= sentences_per_file:
                    out.close()
                    file_idx += 1
                    curr_count = 0
                    out_path = os.path.join(dirn, f"{base}_{file_idx:05d}.txt")
                    out = open(out_path, 'w', encoding='utf-8')
    finally:
        try:
            out.close()
        except Exception:
            pass

    print(f"Wrote {total} sentences into {file_idx} files (prefix={out_prefix})")


def main():
    p = argparse.ArgumentParser(description='Split input into files each containing N sentences (one sentence per line).')
    p.add_argument('--input', required=True, help='Input file (one sentence per line recommended)')
    p.add_argument('--out-prefix', default='en.part', help='Output files prefix (directory/filename_prefix)')
    p.add_argument('--sentences-per-file', type=int, default=5000000, help='Number of sentences per output file')
    args = p.parse_args()

    if args.sentences_per_file <= 0:
        raise SystemExit('sentences-per-file must be > 0')

    print(f"Splitting {args.input} into chunks of {args.sentences_per_file} sentences...")
    split_by_lines(args.input, args.out_prefix, args.sentences_per_file)


if __name__ == '__main__':
    main()
