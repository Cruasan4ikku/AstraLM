import argparse
import yaml
import os
import math
import time
import torch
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

from llm.training.checkpointing import prune_checkpoints, restore_checkpoint, save_checkpoint
from llm.core.model import TransformerLM
from llm.training.data import build_shard_dataloader, iter_mixed_batches, load_sharded_dataset


def make_masked_inputs(batch):
    inputs = batch
    labels = batch.clone()
    return inputs, labels


def train(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)
    print("TOKENIZER LOADED", flush=True)

    pad_id = int(cfg['training'].get('pad_id', 0))
    if pad_id != 0:
        print(f"Warning: using pad_id={pad_id}. Ensure this matches how tokens were produced (0 is expected).", flush=True)

    seq_len = int(cfg.get('model', {}).get('seq_len', 192))
    d_model = int(cfg.get('model', {}).get('d_model', 256))
    n_layers = int(cfg.get('model', {}).get('n_layers', 6))
    n_heads = int(cfg.get('model', {}).get('n_heads', 4))
    d_ff = int(cfg.get('model', {}).get('d_ff', 1024))

    vocab = sp.get_piece_size()
    model = TransformerLM(vocab_size=vocab,
                          d_model=d_model,
                          n_layers=n_layers,
                          n_heads=n_heads,
                          d_ff=d_ff,
                          seq_len=seq_len)

    device = torch.device(cfg['training'].get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    model.to(device)

    try:
        lr = float(args.learning_rate if args.learning_rate is not None else cfg.get('training', {}).get('lr', 2e-4))
    except Exception:
        lr = 2e-4
    try:
        weight_decay = float(cfg.get('training', {}).get('weight_decay', 0.01))
    except Exception:
        weight_decay = 0.01

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    grad_accum = int(cfg['training'].get('grad_accum', 1))

    use_cuda = (device.type == 'cuda') and torch.cuda.is_available()
    if use_cuda and AMP:
        try:
            scaler = amp.GradScaler(device_type='cuda')
        except TypeError:
            scaler = amp.GradScaler()
        amp_dtype = torch.bfloat16 if (hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported()) else torch.float16

        def amp_ctx():
            return amp.autocast(device_type='cuda', dtype=amp_dtype)
    else:
        scaler = None
        amp_ctx = nullcontext

    dataset = load_sharded_dataset(args.data, seq_len, role='training')
    print("DATASET CREATED", flush=True)
    num_workers = int(cfg['training'].get('num_workers', 2))
    batch_size = args.batch_size or cfg['training']['batch_size']
    pin_memory = (device.type == 'cuda')
    dl = build_shard_dataloader(dataset, batch_size, num_workers, pin_memory)
    print("DATALOADER CREATED", flush=True)
    replay_dl = None
    if args.replay_data:
        replay_dataset = load_sharded_dataset(args.replay_data, seq_len, role='replay')
        replay_dl = build_shard_dataloader(replay_dataset, batch_size, num_workers, pin_memory)
        print(f'REPLAY DATALOADER CREATED (1 replay batch every {args.replay_every} micro-batches)', flush=True)

    model.train()
    step = 0
    running_loss_sum = 0.0
    running_loss_steps = 0
    log_interval = getattr(args, 'log_interval', None) if hasattr(args, 'log_interval') else None
    if log_interval is None:
        log_interval = cfg['training'].get('log_interval', 50)

    try:
        bs = args.batch_size or cfg['training']['batch_size']
    except Exception:
        bs = cfg['training'].get('batch_size', 1)
    print(f"Starting training: device={device}, batch_size={bs}, grad_accum={grad_accum}, seq_len={seq_len}, amp={'enabled' if scaler is not None else 'disabled'}", flush=True)

    if getattr(args, 'resume', None):
        step = restore_checkpoint(model, optim, args.resume, device)
    if args.learning_rate is not None:
        for param_group in optim.param_groups:
            param_group['lr'] = args.learning_rate
    print(f'learning_rate={optim.param_groups[0]["lr"]}', flush=True)
    ckpt_interval_sec = 15 * 60
    last_ckpt_time = time.time()

    optim.zero_grad(set_to_none=True)

    loss_f_shard = torch.nn.CrossEntropyLoss(ignore_index=-100)

    micro_step = 0
    micro_loss_accum = 0.0
    last_logged_step = -1
    last_saved_step = -1
    max_steps = args.max_steps or cfg['training']['max_steps']
    print("START TRAIN LOOP", flush=True)
    print("seq_len:", model.seq_len)
    print("device:", next(model.parameters()).device)
    sdpa_flags = [getattr(l, 'use_sdpa', False) for l in getattr(model, 'layers', [])]
    print("sdpa any:", any(sdpa_flags))
    print("sdpa per-layer:", sdpa_flags)
    batch_stream = iter_mixed_batches(dl, replay_dl, args.replay_every)
    while step < max_steps:
        for batch in batch_stream:
            nb = pin_memory
            batch_input = batch['input_ids'].to(device, non_blocking=nb)
            batch_labels = batch['labels'].to(device, non_blocking=nb)
            attention_mask = batch['attention_mask'].to(device, non_blocking=nb)
            if batch_input.size(1) < 2:
                continue
            inputs = batch_input[:, :-1]
            labels = batch_labels[:, 1:]
            attn_mask = attention_mask[:, :-1]
            if not torch.any(labels != -100):
                raise ValueError(
                    'Training batch has no supervised target tokens; regenerate the shards with prepare_corpus.py'
                )
            try:
                non_pad_ratio = (batch_input != pad_id).float().mean().item()
            except Exception:
                non_pad_ratio = float((batch_input != pad_id).cpu().float().mean().item())

            if non_pad_ratio < 0.01:
                print(f"Warning: very low non-pad ratio in batch: {non_pad_ratio:.6f}", flush=True)

            with amp_ctx():
                logits = model(inputs, attention_mask=attn_mask)
                loss = loss_f_shard(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                loss = loss / grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            try:
                loss_val = float(loss.detach().item() * grad_accum)
            except Exception:
                loss_val = float(loss.detach().cpu().item() * grad_accum)
            micro_loss_accum += loss_val

            micro_step += 1
            if micro_step % grad_accum == 0:
                clip_val = float(cfg['training'].get('grad_clip', 1.0))
                if scaler is not None:
                    try:
                        scaler.unscale_(optim)
                    except Exception:
                        pass
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
                if scaler is not None:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                optim.zero_grad(set_to_none=True)
                per_step_loss = micro_loss_accum / float(grad_accum)
                running_loss_sum += per_step_loss
                running_loss_steps += 1
                micro_loss_accum = 0.0
                step += 1
                print("STEP", step, flush=True)

                now = time.time()
                if now - last_ckpt_time >= ckpt_interval_sec:
                    outp = os.path.join(args.out_dir, f"ckpt_time_{int(now)}_step_{step}.pt")
                    save_checkpoint(model, optim, step, outp)
                    print(f"Saved time-based checkpoint {outp}", flush=True)
                    prune_checkpoints(os.path.join(args.out_dir, 'ckpt_time_*.pt'), keep=2)
                    last_ckpt_time = now

                if step % log_interval == 0 and step > 0 and step != last_logged_step:
                    avg_loss = running_loss_sum / max(1, running_loss_steps)
                    print(f"step {step} avg_loss {avg_loss:.4f}", flush=True)
                    running_loss_sum = 0.0
                    running_loss_steps = 0
                    last_logged_step = step

                if step % 1000 == 0 and step > 0 and step != last_saved_step:
                    backup_path = os.path.join(args.out_dir, f"ckpt_backup_{step}.pt")
                    save_checkpoint(model, optim, step, backup_path)
                    print(f"Saved backup checkpoint {backup_path}", flush=True)
                    prune_checkpoints(os.path.join(args.out_dir, 'ckpt_backup_*.pt'), keep=3)
                    last_saved_step = step

                if step % cfg['training'].get('save_every', 2000) == 0 and step > 0 and step != last_saved_step:
                    outp = os.path.join(args.out_dir, f"ckpt_step_{step}.pt")
                    save_checkpoint(model, optim, step, outp)
                    print(f"Saved {outp}", flush=True)
                    prune_checkpoints(os.path.join(args.out_dir, 'ckpt_step_*.pt'), keep=2)
                    last_saved_step = step

                if step >= max_steps:
                    break

    save_checkpoint(model, optim, step, os.path.join(args.out_dir, 'final.pt'))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out-dir', default='checkpoints')
    p.add_argument('--log-interval', type=int, default=None, help='Steps between console log lines')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--resume', help='Path to checkpoint to resume from')
    p.add_argument('--learning-rate', type=float, help='Override the configured/resumed learning rate')
    p.add_argument('--replay-data', help='Optional directory or glob of language-model replay shards')
    p.add_argument('--replay-every', type=int, default=4,
                   help='Use one replay batch every N micro-batches (default: 4, or 25%% replay)')
    args = p.parse_args()
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        p.error('--learning-rate must be a finite positive number')
    if args.replay_every < 2:
        p.error('--replay-every must be at least 2')
    print("ARGS PARSED", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    train(args)
