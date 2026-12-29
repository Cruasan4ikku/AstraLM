import os
import tempfile
import unittest

import torch

from llm.training.checkpointing import restore_checkpoint, save_checkpoint
from llm.training.train import prune_checkpoints


class CheckpointRotationTests(unittest.TestCase):
    def test_checkpoint_round_trip_restores_model_and_step(self):
        with tempfile.TemporaryDirectory() as output_dir:
            path = os.path.join(output_dir, 'checkpoint.pt')
            model = torch.nn.Linear(32, 32)
            optimizer = torch.optim.AdamW(model.parameters())
            expected_weight = torch.full_like(model.weight, 0.25)
            with torch.no_grad():
                model.weight.copy_(expected_weight)

            save_checkpoint(model, optimizer, 17, path)
            with torch.no_grad():
                model.weight.zero_()

            step = restore_checkpoint(model, optimizer, path, torch.device('cpu'))

            self.assertEqual(step, 17)
            self.assertTrue(torch.equal(model.weight, expected_weight))

    def test_keeps_most_recent_checkpoints(self):
        with tempfile.TemporaryDirectory() as output_dir:
            for step in (100, 200, 300):
                path = os.path.join(output_dir, f'ckpt_step_{step}.pt')
                with open(path, 'w', encoding='utf-8') as checkpoint:
                    checkpoint.write(str(step))
                os.utime(path, (step, step))

            prune_checkpoints(os.path.join(output_dir, 'ckpt_step_*.pt'), keep=2)

            self.assertEqual(
                sorted(os.listdir(output_dir)),
                ['ckpt_step_200.pt', 'ckpt_step_300.pt'],
            )


if __name__ == '__main__':
    unittest.main()
