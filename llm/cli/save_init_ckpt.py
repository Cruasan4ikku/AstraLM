import os
import yaml
import torch
import sentencepiece as spm

from llm.core.model import TransformerLM


def main():
    cfg_path = 'config.yaml'
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)

    seq_len = cfg.get('model', {}).get('seq_len', 192)
    d_model = cfg.get('model', {}).get('d_model', 256)
    n_layers = cfg.get('model', {}).get('n_layers', 6)
    n_heads = cfg.get('model', {}).get('n_heads', 4)
    d_ff = cfg.get('model', {}).get('d_ff', 1024)

    vocab = None
    if os.path.exists('tokenizer.model'):
        sp = spm.SentencePieceProcessor()
        sp.load('tokenizer.model')
        vocab = sp.get_piece_size() + 1
    else:
        vocab = cfg.get('model', {}).get('vocab_size', 8001)

    model = TransformerLM(vocab_size=vocab, d_model=d_model, n_layers=n_layers,
                          n_heads=n_heads, d_ff=d_ff, seq_len=seq_len)

    os.makedirs('checkpoints', exist_ok=True)
    outp = os.path.join('checkpoints', 'final.pt')
    torch.save({'model_state': model.state_dict(), 'optim_state': None, 'step': 0}, outp)
    print(f'Wrote initial checkpoint to {outp}')


if __name__ == '__main__':
    main()
