import re

import sentencepiece as spm
import torch
import yaml

from llm.core.model import TransformerLM


def decode_generated(generated_ids, sp):
    out = [int(token_id) for token_id in generated_ids if int(token_id) != sp.pad_id()]
    if not out:
        return ''
    return sp.decode(out)


def format_chat_prompt(user_text, history=None):
    turns = list(history or [])
    turns.append(('<|user|>', user_text.strip()))
    return ''.join(f'{marker} {text}\n' for marker, text in turns) + '<|assistant|> '


def encode_stop_sequence(marker, sp):
    marker_id = sp.piece_to_id(marker)
    if marker_id != sp.unk_id():
        return [marker_id]
    return sp.encode(marker, out_type=int)


def decode_assistant_response(generated_ids, sp):
    text = decode_generated(generated_ids, sp)
    for marker in ('<|user|>', '<|assistant|>', '<|endoftext|>', '<|endofdialog|>'):
        text = text.split(marker, 1)[0]
    return text.strip()


def decode_raw_continuation(generated_ids, sp):
    text = decode_generated(generated_ids, sp)
    for marker in ('<|endoftext|>', '<|endofdialog|>'):
        text = text.split(marker, 1)[0]
    return text.strip()


def clean_text(s: str) -> str:
    s = ''.join(ch for ch in s if ch.isprintable())
    s = re.sub(r"[\t\r\n]+", ' ', s)
    s = re.sub(r"\s+", ' ', s).strip()
    return s


def is_gibberish(s: str, threshold: float = 0.35) -> bool:
    if not s:
        return True
    alphanumeric = sum(char.isalnum() for char in s)
    frac = alphanumeric / max(1, len(s))
    return frac < (1 - threshold)


def load_model_and_tokenizer(tokenizer_path, ckpt_path, cfg_path='config.yaml', device='cpu'):
    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    vocab = sp.get_piece_size()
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
