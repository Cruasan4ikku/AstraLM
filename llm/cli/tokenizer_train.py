import argparse
import sentencepiece as spm
import re
import sys


def _train_with_size(args, size):
    kwargs = dict(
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
        shuffle_input_sentence=True,
        max_sentence_length=getattr(args, 'max_sentence_length', None)
    )
    uds = getattr(args, 'user_defined_symbols', None)
    if uds:
        kwargs['user_defined_symbols'] = uds
    safe_kwargs = {k: v for k, v in kwargs.items() if v is not None}
    spm.SentencePieceTrainer.Train(**safe_kwargs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--model-prefix", default="tokenizer")
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--max-sentence-length", type=int, default=None,
                   help='Max sentence length for trainer; increase if you see "Too long lines are skipped" warnings')
    p.add_argument("--user_defined_symbols", default=None,
                   help='Comma-separated user defined symbols to keep atomic (e.g. "<|user|>,<|assistant|>")')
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
