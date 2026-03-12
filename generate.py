import argparse
import sentencepiece as spm
import torch
from model import TransformerLM
import yaml


def decode_generated(generated_ids, sp):
    # generated_ids: list of ints (with +1 shift). Remove pads (0) and subtract 1.
    out = []
    for i in generated_ids:
        if i == 0:
            continue
        v = i - 1
        if v < 0:
            continue
        out.append(v)
    if not out:
        return ''
    return sp.decode(out)


def clean_text(s: str) -> str:
    # Remove non-printable/control characters and collapse multiple spaces
    s = ''.join(ch for ch in s if ch.isprintable())
    # replace repeated non-word runs with single space
    import re
    s = re.sub(r"[\t\r\n]+", ' ', s)
    s = re.sub(r"\s+", ' ', s).strip()
    return s


def is_gibberish(s: str, threshold: float = 0.35) -> bool:
    # simple heuristic: fraction of non-letter/digit common punctuation
    if not s:
        return True
    import re
    letters = re.findall(r"[A-Za-z0-9]", s)
    frac = len(letters) / max(1, len(s))
    return frac < (1 - threshold)


def load_model_and_tokenizer(tokenizer_path, ckpt_path, cfg_path='config.yaml', device='cpu'):
    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    vocab = sp.get_piece_size() + 1
    model = TransformerLM(vocab_size=vocab,
                          d_model=cfg['model']['d_model'],
                          n_layers=cfg['model']['n_layers'],
                          n_heads=cfg['model']['n_heads'],
                          d_ff=cfg['model']['d_ff'],
                          seq_len=cfg['model']['seq_len'])
    map_loc = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=map_loc)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()
    return model, sp, cfg


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tokenizer', default='tokenizer.model')
    p.add_argument('--ckpt', default='checkpoints/final.pt')
    p.add_argument('--prompt', default='[Friendly] Hello! How are you?')
    p.add_argument('--max-new-tokens', type=int, default=64)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-k', type=int, default=50)
    p.add_argument('--greedy', action='store_true', help='Use greedy decoding')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()

    model, sp, cfg = load_model_and_tokenizer(args.tokenizer, args.ckpt, cfg_path='config.yaml', device=args.device)

    # tokenize prompt and shift ids by +1
    ids = sp.encode(args.prompt, out_type=int)
    ids = [i + 1 for i in ids]
    input_ids = torch.tensor([ids], dtype=torch.long).to(args.device)

    with torch.no_grad():
        out_ids = model.generate(input_ids, max_new_tokens=args.max_new_tokens,
                                 temperature=args.temperature, top_k=args.top_k, greedy=args.greedy)

    text = decode_generated(out_ids[0].tolist(), sp)
    text = clean_text(text)

    # If output looks like gibberish, retry with greedy decoding as fallback
    if is_gibberish(text) and not args.greedy:
        with torch.no_grad():
            out_ids = model.generate(input_ids, max_new_tokens=args.max_new_tokens, greedy=True)
        text = decode_generated(out_ids[0].tolist(), sp)
        text = clean_text(text)

    print('=== Prompt ===')
    print(args.prompt)
    print('\n=== Generation ===')
    print(text)
