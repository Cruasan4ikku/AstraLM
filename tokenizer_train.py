import argparse
import sentencepiece as spm
import re
import sys


def _train_with_size(args, size):
    spm.SentencePieceTrainer.Train(
        input=args.input,
        model_prefix=args.model_prefix,
        vocab_size=size,
        model_type='bpe',
        character_coverage=1.0,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,

        input_sentence_size=5000000,
        shuffle_input_sentence=True
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--model-prefix", default="tokenizer")
    p.add_argument("--vocab-size", type=int, default=8000)
    args = p.parse_args()

    requested = args.vocab_size
    try:
        _train_with_size(args, requested)
        print(f"Trained tokenizer -> {args.model_prefix}.model (vocab={requested})")
        return
    except RuntimeError as e:
        msg = str(e)
        m = re.search(r"<=\s*(\d+)", msg)
        if m:
            allowed = int(m.group(1))
            new_size = min(requested, allowed)
            print(f"Warning: requested vocab {requested} too large. Retrying with {new_size}.")
            try:
                _train_with_size(args, new_size)
                print(f"Trained tokenizer -> {args.model_prefix}.model (vocab={new_size})")
                return
            except RuntimeError as e2:
                print("Retry failed:", e2, file=sys.stderr)
        cur = max(64, requested // 8)
        while cur >= 16:
            try:
                print(f"Fallback try vocab_size={cur}")
                _train_with_size(args, cur)
                print(f"Trained tokenizer -> {args.model_prefix}.model (vocab={cur})")
                return
            except RuntimeError:
                cur = cur // 2

        raise


if __name__ == '__main__':
    main()
