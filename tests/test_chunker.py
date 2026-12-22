import unittest

from grub.chunker import SentenceChunker


class SentenceChunkerTests(unittest.TestCase):
    def collect(self, fragments):
        chunker = SentenceChunker()
        result = []
        for fragment in fragments:
            result.extend(chunker.feed(fragment))
        result.extend(chunker.flush())
        return result

    def test_many_sentences_and_unfinished_tail(self):
        chunker = SentenceChunker()
        self.assertEqual(
            chunker.feed('Привет! «Как дела?» Всё хорошо. Остаток'),
            ['Привет!', ' «Как дела?»', ' Всё хорошо.'],
        )
        self.assertEqual(chunker.flush(), [' Остаток'])
        self.assertEqual(chunker.flush(), [])

    def test_waits_for_context_after_a_dot(self):
        chunker = SentenceChunker()
        self.assertEqual(chunker.feed('Версия 3.'), [])
        self.assertEqual(chunker.feed('12.8.'), [])
        self.assertEqual(chunker.feed(' Дальше'), ['Версия 3.12.8.'])
        self.assertEqual(chunker.flush(), [' Дальше'])

    def test_character_by_character_with_abbreviations_and_technical_text(self):
        text = 'См. адрес 192.168.0.42 и Python 3.12.8. Затем 0.25, 1/2 и т. д. без округления. Dr. Smith ответил!  '
        expected = [
            'См. адрес 192.168.0.42 и Python 3.12.8.',
            ' Затем 0.25, 1/2 и т. д. без округления.',
            ' Dr. Smith ответил!',
            '  ',
        ]
        for fragments in ([text], iter(text), [text[:5], text[5:53], text[53:]]):
            self.assertEqual(self.collect(fragments), expected)
        self.assertEqual(''.join(expected), text)

    def test_soft_limit_prefers_phrase_punctuation(self):
        phrase = ('длинная фраза ' * 12).rstrip() + ','
        text = phrase + ' но это ещё не конец предложения'
        self.assertEqual(self.collect(iter(text)), [phrase, ' но это ещё не конец предложения'])

    def test_ellipsis_and_closing_quote_stay_with_sentence(self):
        text = 'Он сказал «Подожди...» Потом ушёл.'
        self.assertEqual(self.collect(iter(text)), ['Он сказал «Подожди...»', ' Потом ушёл.'])

    def test_abbreviation_can_also_end_a_sentence(self):
        text = 'Цена 100 руб. Потом она выросла.'
        self.assertEqual(self.collect(iter(text)), ['Цена 100 руб.', ' Потом она выросла.'])

    def test_hard_limit_prefers_whitespace_and_preserves_expressions(self):
        text = ('слово ' * 39) + '192.168.100.100 Python 3.12.8 ' + ('слово ' * 54)
        chunks = self.collect(iter(text))
        self.assertEqual(chunks, self.collect([text]))
        self.assertGreater(len(chunks), 2)
        self.assertEqual(''.join(chunks), text)
        self.assertTrue(all(len(chunk.strip()) <= 250 for chunk in chunks))
        self.assertTrue(any('192.168.100.100' in chunk for chunk in chunks))
        self.assertTrue(any('3.12.8' in chunk for chunk in chunks))

    def test_unbroken_expression_can_exceed_target(self):
        identifier = 'x' * 270
        self.assertEqual(self.collect([identifier + ' конец']), [identifier, ' конец'])

    def test_flush_preserves_whitespace_and_resets_state(self):
        chunker = SentenceChunker()
        self.assertEqual(chunker.feed('  \n'), [])
        self.assertEqual(chunker.flush(), ['  \n'])
        self.assertEqual(chunker.feed('Новая фраза.'), [])
        self.assertEqual(chunker.flush(), ['Новая фраза.'])
