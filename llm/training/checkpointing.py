import glob
import os
import tempfile
import zipfile

import torch


def save_checkpoint(model, optim, step, path):
    tmp_dir = os.path.dirname(path) or '.'
    fd, tmp_path = tempfile.mkstemp(dir=tmp_dir, prefix='.tmp_ckpt_', suffix='.pt')
    os.close(fd)
    try:
        torch.save({
            'model_state': model.state_dict(),
            'optim_state': optim.state_dict(),
            'step': step,
        }, tmp_path)
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def prune_checkpoints(pattern, keep):
    existing = sorted(glob.glob(pattern), key=os.path.getmtime)
    for old_path in existing[:-keep]:
        try:
            os.remove(old_path)
            print(f'Removed old checkpoint {old_path}', flush=True)
        except OSError as error:
            print(f'Warning: could not remove old checkpoint {old_path}: {error}', flush=True)


def restore_checkpoint(model, optim, ckpt_path, device):
    if not os.path.exists(ckpt_path):
        print(f'Resume checkpoint not found: {ckpt_path}, starting from scratch')
        return 0

    print(f'Loading checkpoint {ckpt_path}')
    try:
        size = os.path.getsize(ckpt_path)
        print(f'Checkpoint size: {size} bytes')
    except Exception:
        size = None

    if size is not None and size < 1024:
        print('Checkpoint file too small to be valid; starting from scratch')
        return 0
    if not zipfile.is_zipfile(ckpt_path):
        print('Checkpoint does not look like a valid torch zip archive (may be corrupted).')
        print('You can try a different checkpoint or start from scratch.')
        return 0

    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
    except Exception as error:
        print('Failed to load checkpoint:', error)
        checkpoint = None
    if checkpoint is None:
        print('Proceeding without resume (checkpoint invalid)')
        return 0

    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    if 'optim_state' in checkpoint:
        try:
            optim.load_state_dict(checkpoint['optim_state'])
        except Exception:
            print('Warning: failed to load optimizer state')
    step = int(checkpoint.get('step', 0))
    print(f'Resuming from step {step}', flush=True)
    return step
