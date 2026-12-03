from collections import defaultdict
from itertools import groupby, product
import math
import unittest

import numpy as np

from scripts.evaluate_silent import beam, edits, fit_weight, greedy, summary, validate


class SilentEvaluationTest(unittest.TestCase):
    def test_prefix_scores_match_exhaustive_alignment_probabilities(self):
        # Include repeated letters, blank-separated repeats, and equivalent whitespace.
        alphabet = 'ب a'
        probabilities = np.random.default_rng(43).dirichlet([1, 2, 1, 1], size=5)
        expected = defaultdict(float)
        for alignment in product(range(4), repeat=len(probabilities)):
            text = ''.join(alphabet[c-1] for c, _ in groupby(alignment) if c)
            probability = math.prod(probabilities[i, c] for i, c in enumerate(alignment))
            expected[' '.join(text.split())] += probability
        ranked = beam(np.log(probabilities), alphabet, width=4096, count=4096)
        self.assertEqual(set(expected), {text for text, _ in ranked})
        for text, logp in ranked:
            self.assertAlmostEqual(math.exp(logp), expected[text], places=12)
        self.assertEqual([p for _, p in ranked], sorted((p for _, p in ranked), reverse=True))

    def test_blank_and_repeats(self):
        frames = np.full((4, 2), -np.inf)
        frames[np.arange(4), [1, 1, 0, 1]] = 0
        self.assertEqual(beam(frames, 'ب'), [('بب', 0)])
        self.assertEqual(greedy(frames, 'ب'), 'بب')
        self.assertEqual(beam(frames[:0], 'ب'), [('', 0)])

    def test_name_recovery_and_sentence_oracle_are_scored_separately(self):
        row = dict(reference='a b c', names=['b'], greedy='', beam_first='a x c', automatic='a x c',
                   oracle='a x c', candidates=[{'text': 'a x c'}, {'text': 'b'}])
        results = summary([row])
        self.assertEqual(edits('a b c', 'b'), 2)
        self.assertEqual(results['oracle']['edits'], 1)
        self.assertEqual(results['oracle']['name_hits'], 0)
        self.assertEqual(results['best_name_hits_in_list'], 1)

    def test_selector_tunes_on_development_captions(self):
        rows = [dict(id='1', lang='ar', reference='كتاب'), dict(id='2', lang='en', reference='book')]
        guesses = {r['id']: [dict(text='x', visual=-1, language=-10),
                             dict(text=r['reference'], visual=-2, language=-1)] for r in rows}
        weight, _ = fit_weight(rows, guesses)
        self.assertEqual(weight, 0.15)

    def test_split_leakage_fails(self):
        first = dict(id='1', split='train', talk='speaker-a', reference='read', names=[])
        for change in ({'talk': 'speaker-b'}, {'reference': 'write'}):
            second = dict(first, id='2', split='test', **change)
            with self.assertRaisesRegex(ValueError, 'crosses splits'):
                validate([first, second], ['2'])
