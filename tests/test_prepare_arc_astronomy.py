import unittest

from llm.prep.arc_astronomy import convert_rows


def arc_row(row_id, question, answer_key='B'):
    return {
        'id': row_id,
        'question': question,
        'choices': {
            'label': ['A', 'B'],
            'text': ['a distractor', 'the correct answer'],
        },
        'answerKey': answer_key,
    }


class PrepareArcAstronomyTests(unittest.TestCase):
    def test_filters_astronomy_and_formats_correct_answer(self):
        examples, excluded = convert_rows([
            arc_row('astro-1', 'What keeps the Moon orbiting Earth?'),
            arc_row('off-topic-1', 'How does the Sun support photosynthesis in plants?'),
            arc_row('other-1', 'Why do plants need water?'),
        ])

        self.assertEqual(len(examples), 1)
        self.assertEqual(excluded, 1)
        self.assertEqual(examples[0]['source_id'], 'astro-1')
        self.assertEqual(examples[0]['source_license'], 'CC-BY-SA-4.0')
        self.assertIn('B. the correct answer', examples[0]['text'])
        self.assertTrue(examples[0]['text'].endswith('<|endofdialog|>'))

    def test_rejects_malformed_answer_key(self):
        with self.assertRaisesRegex(ValueError, 'Invalid choices or answer key'):
            convert_rows([arc_row('bad-1', 'What is a planet?', answer_key='Z')])


if __name__ == '__main__':
    unittest.main()
