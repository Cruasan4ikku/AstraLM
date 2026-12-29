import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from llm.core.model import TransformerLM
from llm.core.inference import load_model_and_tokenizer
from llm.cli.generate import (
    decode_assistant_response,
    decode_generated,
    decode_raw_continuation,
    encode_stop_sequence,
    format_chat_prompt,
    is_gibberish,
)
from llm.core.model import TransformerBlock


class FakeSentencePiece:
    pieces = {
        1: 'answer ',
        2: '<|endoftext|>',
        3: 'ignored',
        31999: 'last',
    }

    def pad_id(self):
        return 0

    def piece_to_id(self, piece):
        return 2 if piece == '<|endoftext|>' else 1

    def unk_id(self):
        return 1

    def encode(self, text, out_type=int):
        return [100, 2]

    def decode(self, ids):
        return ''.join(self.pieces[token_id] for token_id in ids)


class GenerationIOTests(unittest.TestCase):
    def test_shared_loader_builds_architecture_from_selected_config(self):
        config = {
            'model': {
                'vocab_size': 16,
                'd_model': 8,
                'n_layers': 1,
                'n_heads': 2,
                'd_ff': 16,
                'seq_len': 8,
            },
        }

        class FakeTokenizer:
            def load(self, _path):
                return True

            def get_piece_size(self):
                return 16

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / 'config.yaml'
            checkpoint_path = Path(temp_dir) / 'checkpoint.pt'
            config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
            source_model = TransformerLM(
                vocab_size=16,
                d_model=8,
                n_layers=1,
                n_heads=2,
                d_ff=16,
                seq_len=8,
            )
            torch.save({'model_state': source_model.state_dict()}, checkpoint_path)

            with patch('llm.core.inference.spm.SentencePieceProcessor', return_value=FakeTokenizer()):
                loaded_model, tokenizer, loaded_config = load_model_and_tokenizer(
                    'unused-tokenizer.model',
                    checkpoint_path,
                    cfg_path=config_path,
                    device='cpu',
                )

        self.assertEqual(loaded_model.seq_len, 8)
        self.assertEqual(tokenizer.get_piece_size(), 16)
        self.assertEqual(loaded_config, config)
        for expected, actual in zip(source_model.state_dict().values(), loaded_model.state_dict().values()):
            torch.testing.assert_close(actual, expected)

    def test_decodes_sentencepiece_ids_without_shifting(self):
        sp = FakeSentencePiece()

        self.assertEqual(decode_generated([0, 1, 31999], sp), 'answer last')

    def test_formats_current_turn_and_history_like_training_dialogs(self):
        history = [
            ('<|user|>', 'Hi'),
            ('<|assistant|>', 'Hello.'),
        ]

        self.assertEqual(
            format_chat_prompt('How are you?', history),
            '<|user|> Hi\n<|assistant|> Hello.\n<|user|> How are you?\n<|assistant|> ',
        )

    def test_response_stops_at_dialog_marker(self):
        sp = FakeSentencePiece()

        self.assertEqual(
            decode_assistant_response([1, 2, 3], sp),
            'answer',
        )

    def test_raw_continuation_stops_at_end_of_text(self):
        sp = FakeSentencePiece()

        self.assertEqual(decode_raw_continuation([1, 2, 3], sp), 'answer')

    def test_atomic_stop_marker_uses_its_piece_id(self):
        sp = FakeSentencePiece()

        self.assertEqual(encode_stop_sequence('<|endoftext|>', sp), [2])

    def test_non_atomic_stop_marker_uses_its_sentencepiece_encoding(self):
        class LegacySentencePiece(FakeSentencePiece):
            def piece_to_id(self, piece):
                return self.unk_id()

        self.assertEqual(
            encode_stop_sequence('<|endoftext|>', LegacySentencePiece()),
            [100, 2],
        )

    def test_cyrillic_text_is_not_mistaken_for_gibberish(self):
        self.assertFalse(is_gibberish('Привет, как дела?'))


class AttentionMaskTests(unittest.TestCase):
    def test_sdpa_padding_mask_matches_manual_attention(self):
        if not hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
            self.skipTest('PyTorch SDPA is unavailable')

        torch.manual_seed(0)
        block = TransformerBlock(d_model=16, n_heads=2, d_ff=32, seq_len=4, dropout=0)
        block.eval()
        inputs = torch.randn(1, 4, 16)
        padding_mask = torch.tensor([[False, False, True, True]])

        block.use_sdpa = False
        manual_output, _ = block(inputs, key_padding_mask=padding_mask)
        block.use_sdpa = True
        sdpa_output, _ = block(inputs, key_padding_mask=padding_mask)

        torch.testing.assert_close(sdpa_output, manual_output, rtol=1e-4, atol=1e-5)


class GenerationStopTests(unittest.TestCase):
    def test_generation_stops_after_multitoken_stop_sequence(self):
        model = TransformerLM(vocab_size=8, d_model=8, n_layers=1, n_heads=2, d_ff=16, seq_len=8)
        next_ids = iter((2, 3, 4))

        def fake_forward(input_ids, **kwargs):
            logits = torch.full((input_ids.size(0), input_ids.size(1), 8), -100.0)
            logits[:, -1, next(next_ids)] = 100.0
            return logits, []

        with patch.object(model, 'forward', side_effect=fake_forward):
            generated = model.generate(
                torch.tensor([[1]]),
                max_new_tokens=5,
                greedy=True,
                repetition_penalty=1.0,
                stop_sequences=[[2, 3]],
            )

        self.assertEqual(generated.tolist(), [[1, 2, 3]])

    def test_stop_sequences_require_nonempty_ids_and_single_sample(self):
        model = TransformerLM(vocab_size=8, d_model=8, n_layers=1, n_heads=2, d_ff=16, seq_len=8)

        with self.assertRaisesRegex(ValueError, 'must not be empty'):
            model.generate(torch.tensor([[1]]), stop_sequences=[[]])
        with self.assertRaisesRegex(ValueError, 'batch size of 1'):
            model.generate(torch.tensor([[1], [1]]), stop_sequences=[[2]])


if __name__ == '__main__':
    unittest.main()
