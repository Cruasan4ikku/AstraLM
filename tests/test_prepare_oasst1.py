import unittest
import os

import sentencepiece as spm

from llm.prep.oasst1 import _belongs_to_validation, convert_messages
from llm.prep.corpus import sliding_window_starts, tokenize_and_split


def message(message_id, parent_id, role, text, tree_id, lang='en', **extra):
    return {
        'message_id': message_id,
        'parent_id': parent_id,
        'role': role,
        'text': text,
        'message_tree_id': tree_id,
        'lang': lang,
        'deleted': False,
        'review_result': True,
        **extra,
    }


class PrepareOASST1Tests(unittest.TestCase):
    def test_sliding_windows_include_the_final_tokens(self):
        starts = sliding_window_starts(105, seq_len=32, stride=16)

        self.assertEqual(starts[-1], 73)
        self.assertEqual(starts[-1] + 32, 105)

    def test_long_prompt_windows_without_assistant_targets_are_omitted(self):
        tokenizer_path = os.path.join('data', 'Tokens', 'tokenizer.model')
        sp = spm.SentencePieceProcessor()
        sp.load(tokenizer_path)
        chunks = list(tokenize_and_split(
            [{'text': '<|user|> ' + 'hello ' * 100 + '\n<|assistant|> okay\n<|endofdialog|>'}],
            tokenizer_path,
            seq_len=32,
            stride=16,
        ))

        self.assertTrue(chunks)
        self.assertTrue(all(any(token_id != -100 for token_id in chunk['labels'][1:]) for chunk in chunks))
        end_ids = sp.encode('<|endoftext|>', out_type=int)
        self.assertTrue(any(
            chunk['input_ids'][i:i + len(end_ids)] == end_ids
            and chunk['labels'][i:i + len(end_ids)] == end_ids
            for chunk in chunks
            for i in range(len(chunk['input_ids']) - len(end_ids) + 1)
        ))

    def test_builds_full_context_for_each_english_assistant_turn(self):
        tree_id = 'conversation-a'
        messages = [
            message('u1', None, 'prompter', 'Hi', tree_id),
            message('a1', 'u1', 'assistant', 'Hello', tree_id),
            message('u2', 'a1', 'prompter', 'How are you?', tree_id),
            message('a2', 'u2', 'assistant', 'I am well.', tree_id),
            message('ru', None, 'prompter', 'Привет', 'russian-tree', lang='ru'),
        ]

        examples = convert_messages(messages, validation_percent=0)

        self.assertEqual(len(examples['train']), 2)
        self.assertEqual(examples['validation'], [])
        self.assertEqual(
            examples['train'][1]['text'],
            '<|user|> Hi\n<|assistant|> Hello\n'
            '<|user|> How are you?\n<|assistant|> I am well.\n'
            '<|endofdialog|>',
        )

    def test_splits_whole_trees_and_drops_deleted_or_rejected_messages(self):
        train_tree = next(
            f'train-{i}' for i in range(1000)
            if not _belongs_to_validation(f'train-{i}', 50)
        )
        validation_tree = next(
            f'validation-{i}' for i in range(1000)
            if _belongs_to_validation(f'validation-{i}', 50)
        )
        messages = [
            message('u1', None, 'prompter', 'Question', train_tree),
            message('a1', 'u1', 'assistant', 'Answer', train_tree),
            message('u2', None, 'prompter', 'Question', validation_tree),
            message('a2', 'u2', 'assistant', 'Answer', validation_tree),
            message('a3', 'u2', 'assistant', 'Rejected', validation_tree, review_result=False),
            message('a4', 'u2', 'assistant', 'Deleted', validation_tree, deleted=True),
        ]

        examples = convert_messages(messages, validation_percent=50)

        self.assertEqual(len(examples['train']), 1)
        self.assertEqual(len(examples['validation']), 1)


if __name__ == '__main__':
    unittest.main()
