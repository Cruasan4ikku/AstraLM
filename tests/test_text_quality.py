import unittest

from llm.data.quality import filter_article, iter_prose_articles


GOOD_ARTICLE = '\n'.join([
    'Astronomers observe distant stars with several instruments. The telescope collects light from remote systems.',
    'Researchers compare repeated measurements and check the uncertainty of every observation.',
    'The resulting data helps teams understand how stars form and change over long periods.',
    'These observations are shared with other scientists so they can test the same conclusions.',
    'New measurements can revise earlier estimates when more evidence becomes available.',
])


class TextQualityTests(unittest.TestCase):
    def test_keeps_sufficient_prose_and_drops_reference_tail(self):
        body = GOOD_ARTICLE + '\n\n== References ==\n[1] https://example.invalid/reference'

        cleaned = filter_article(body, min_words=35, min_sentences=5)

        self.assertIsNotNone(cleaned)
        self.assertNotIn('References', cleaned)
        self.assertNotIn('example.invalid', cleaned)

    def test_rejects_short_stubs_and_list_heavy_articles(self):
        stub = 'A small settlement in the northern region.'
        list_heavy = GOOD_ARTICLE + '\n' + '\n'.join(
            f'* Item number {index} in a list of places.' for index in range(12)
        )

        self.assertIsNone(filter_article(stub))
        self.assertIsNone(filter_article(list_heavy, min_words=35))

    def test_groups_top_level_articles_and_counts_filter_results(self):
        rows = [
            '= Short stub =',
            'A brief settlement.',
            '= Astronomy article =',
            GOOD_ARTICLE,
        ]
        stats = {}

        output = list(iter_prose_articles(
            rows,
            stats=stats,
            min_words=35,
            min_sentences=5,
        ))

        self.assertEqual(output[0], '= Astronomy article =')
        self.assertIn('Astronomers observe', output[1])
        self.assertEqual(stats, {
            'accepted_articles': 1,
            'rejected_articles': 1,
        })


if __name__ == '__main__':
    unittest.main()
