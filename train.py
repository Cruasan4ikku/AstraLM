import argparse
import yaml
import os
import math
import time
import torch
from torch.utils.data import DataLoader
from contextlib import nullcontext
try:
    import torch.amp as amp
    AMP = True
except Exception:
    try:
        from torch.cuda import amp
        AMP = True
    except Exception:
        amp = None
        AMP = False
import sentencepiece as spm

from data_prep import ChatPairDataset, collate_fn
from model import TransformerLM

def make_masked_inputs(batch):
    inputs = batch
    labels = batch.clone()
    return inputs, labels

def save_checkpoint(model, optim, step, path):
    torch.save({
        'model_state': model.state_dict(),
        'optim_state': optim.state_dict(),
        'step': step,
    }, path)

def train(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)

    seq_len = int(cfg.get('model', {}).get('seq_len', 192))
    d_model = int(cfg.get('model', {}).get('d_model', 256))
    n_layers = int(cfg.get('model', {}).get('n_layers', 6))
    n_heads = int(cfg.get('model', {}).get('n_heads', 4))
    d_ff = int(cfg.get('model', {}).get('d_ff', 1024))

    vocab = sp.get_piece_size() + 1
    model = TransformerLM(vocab_size=vocab,
                          d_model=d_model,
                          n_layers=n_layers,
                          n_heads=n_heads,
                          d_ff=d_ff,
                          seq_len=seq_len)

    device = torch.device(cfg['training'].get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    model.to(device)

    try:
        lr = float(cfg.get('training', {}).get('lr', 2e-4))
    except Exception:
        lr = 2e-4
    try:
        weight_decay = float(cfg.get('training', {}).get('weight_decay', 0.01))
    except Exception:
        weight_decay = 0.01

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_cuda = (device.type == 'cuda') and torch.cuda.is_available()
    if use_cuda and AMP:
        try:
            scaler = amp.GradScaler(device_type='cuda')
        except TypeError:
            scaler = amp.GradScaler()

        def amp_ctx():
            return amp.autocast(device_type='cuda')
    else:
        scaler = None
        amp_ctx = nullcontext

    dataset = ChatPairDataset(args.data, sp, seq_len=seq_len)
    dl = DataLoader(dataset, batch_size=args.batch_size or cfg['training']['batch_size'], shuffle=True,
                    collate_fn=lambda b: collate_fn(b, pad_id=0, seq_len=seq_len))

    model.train()
    global_step = 0
    grad_accum = cfg['training'].get('grad_accum', 1)

    while global_step < (args.max_steps or cfg['training']['max_steps']):
        for batch in dl:
            inputs = batch.to(device)
            inputs, labels = inputs, batch.to(device)
            with amp_ctx():
                logits = model(inputs)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss_f = torch.nn.CrossEntropyLoss(ignore_index=0)
                loss = loss_f(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
                loss = loss / grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (global_step + 1) % grad_accum == 0:
                if scaler is not None:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                optim.zero_grad()

            if global_step % 50 == 0:
                print(f"step {global_step} loss {loss.item()*grad_accum:.4f}")

            if global_step % cfg['training'].get('save_every', 2000) == 0 and global_step > 0:
                outp = os.path.join(args.out_dir, f"ckpt_step_{global_step}.pt")
                save_checkpoint(model, optim, global_step, outp)
                print(f"Saved {outp}")

            global_step += 1
            if global_step >= (args.max_steps or cfg['training']['max_steps']):
                break

    save_checkpoint(model, optim, global_step, os.path.join(args.out_dir, 'final.pt'))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out-dir', default='checkpoints')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--batch-size', type=int)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    train(args)
