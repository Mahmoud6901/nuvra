"""Offline top-ten diagnostic for visual-only character CTC dictation. Requires NumPy.

Run: python scripts/evaluate_silent.py <bundle>
inputs.json has an alphabet (CTC blank is column 0) and normalized caption rows
with id, split, talk, lang, reference, clear, names and optional corroborated.
Test rows also carry the previous greedy baseline. frames.npz maps development
and test IDs to per-frame log probabilities in alphabet order. Training rows
only supply text. Writes scores.json and predictions.json to the same bundle.
"""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
import math
from pathlib import Path
import re

import numpy as np


WIDTH = 48
TOP = 10
WEIGHTS = (0, 0.15, 0.35, 0.7, 1.0)


def greedy(frames, alphabet):
    text = ''.join(alphabet[token - 1] for token, _ in groupby(frames.argmax(axis=1)) if token)
    return ' '.join(text.split())


def beam(frames, alphabet, width=WIDTH, count=TOP):
    """Sum CTC alignments for each prefix, keeping separate blank and letter endings."""
    if len(set(alphabet)) != len(alphabet) or not alphabet or not 1 <= count <= width:
        raise ValueError('Invalid alphabet or beam dimensions')
    if frames.ndim != 2 or frames.shape[1] != len(alphabet) + 1:
        raise ValueError('Frame columns must be blank followed by the alphabet')
    if np.isnan(frames).any() or np.isposinf(frames).any() or not np.isfinite(frames).any(axis=1).all():
        raise ValueError('Invalid frame probabilities')
    columns = {letter: i for i, letter in enumerate(alphabet)}
    prefixes = ['']
    blank = np.array([0.0])
    letter = np.array([-np.inf])
    for frame in frames:
        total = np.logaddexp(blank, letter)
        next_blank = total + frame[0]
        extensions = total[:, None] + frame[None, 1:]
        next_letter = np.full(len(prefixes), -np.inf)
        positions = {prefix: i for i, prefix in enumerate(prefixes)}
        for i, prefix in enumerate(prefixes):
            if prefix:
                last = columns[prefix[-1]]
                # Repeating without a blank stays on the prefix. With a blank it extends it.
                next_letter[i] = letter[i] + frame[last + 1]
                extensions[i, last] = blank[i] + frame[last + 1]
        for i, prefix in enumerate(prefixes):
            if prefix and (parent := positions.get(prefix[:-1])) is not None:
                last = columns[prefix[-1]]
                next_letter[i] = np.logaddexp(next_letter[i], extensions[parent, last])
                extensions[parent, last] = -np.inf
        scores = np.concatenate((np.logaddexp(next_blank, next_letter), extensions.ravel()))
        top = np.argpartition(scores, -width)[-width:] if len(scores) > width else np.arange(len(scores))
        top = top[np.isfinite(scores[top])]
        new_prefixes = []
        new_blank = np.full(len(top), -np.inf)
        new_letter = np.empty(len(top))
        for i, slot in enumerate(top):
            if slot < len(prefixes):
                new_prefixes.append(prefixes[slot])
                new_blank[i], new_letter[i] = next_blank[slot], next_letter[slot]
            else:
                parent, token = divmod(slot - len(prefixes), len(alphabet))
                new_prefixes.append(prefixes[parent] + alphabet[token])
                new_letter[i] = extensions[parent, token]
        prefixes, blank, letter = new_prefixes, new_blank, new_letter
    # Different alignments and whitespace variants can represent the same visible answer.
    unique = {}
    for prefix, score in zip(prefixes, np.logaddexp(blank, letter), strict=True):
        text = ' '.join(prefix.split())
        unique[text] = float(np.logaddexp(unique.get(text, -np.inf), score))
    return sorted(unique.items(), key=lambda item: (-item[1], item[0]))[:count]


class CharacterTrigram:
    """Additive-smoothed bilingual language score fitted only to training captions."""
    def __init__(self, references, alphabet):
        self.counts = defaultdict(Counter)
        self.totals = Counter()
        self.vocabulary = len(alphabet) + 1  # includes end of sentence
        for text in references:
            padded = '^^' + text + '$'
            for i in range(2, len(padded)):
                context, token = padded[i-2:i], padded[i]
                self.counts[context][token] += 1
                self.totals[context] += 1

    def score(self, text):
        padded = '^^' + text + '$'
        logp = 0.0
        for i in range(2, len(padded)):
            context, token = padded[i-2:i], padded[i]
            seen = self.counts.get(context, {}).get(token, 0)
            logp += math.log((seen + 0.1) / (self.totals[context] + 0.1 * self.vocabulary))
        return logp


def select(candidates, weight):
    return max(candidates, key=lambda c: c['visual'] + weight * c['language'])['text']


def edits(reference, hypothesis):
    words, guess = reference.split(), hypothesis.split()
    previous = list(range(len(guess) + 1))
    for i, word in enumerate(words, 1):
        current = [i]
        for j, other in enumerate(guess, 1):
            current.append(min(previous[j] + 1, current[j-1] + 1, previous[j-1] + (word != other)))
        previous = current
    return previous[-1]


def fit_weight(dev_rows, guesses):
    # Keep Arabic as the primary goal. Break ties in favor of the weaker text prior.
    def loss(weight):
        errors = Counter()
        words = Counter()
        for row in dev_rows:
            lang = row['lang']
            choice = select(guesses[row['id']], weight)
            errors[lang] += edits(row['reference'], choice)
            words[lang] += len(row['reference'].split())
        return 0.75 * errors['ar'] / words['ar'] + 0.25 * errors['en'] / words['en']

    sweep = [(weight, loss(weight)) for weight in WEIGHTS]
    return min(sweep, key=lambda pair: pair[1])[0], sweep


def name_hits(names, text):
    return sum((Counter(names) & Counter(text.split())).values())


def summary(rows):
    words = sum(len(r['reference'].split()) for r in rows)
    result = dict(clips=len(rows), words=words, names=sum(len(r['names']) for r in rows))
    for mode in ('greedy', 'beam_first', 'automatic', 'oracle'):
        errors = sum(edits(r['reference'], r[mode]) for r in rows)
        result[mode] = dict(edits=errors, wer=100 * errors / words,
                            exact=sum(r[mode] == r['reference'] for r in rows),
                            name_hits=sum(name_hits(r['names'], r[mode]) for r in rows))
    result['best_name_hits_in_list'] = sum(
        max(name_hits(r['names'], c['text']) for c in r['candidates']) for r in rows)
    return result


def validate(rows, frame_ids):
    seen_ids = set()
    talk_split, text_split = {}, {}
    for row in rows:
        split, ref = row['split'], row['reference']
        if split not in ('train', 'dev', 'test') or not ref or row['id'] in seen_ids:
            raise ValueError('Invalid or duplicate manifest row')
        seen_ids.add(row['id'])
        if talk_split.setdefault(row['talk'], split) != split or text_split.setdefault(ref, split) != split:
            raise ValueError('A talk or normalized transcript crosses splits')
        if name_hits(row['names'], ref) != len(row['names']):
            raise ValueError('A name annotation is missing from the transcript')
    if set(frame_ids) != {r['id'] for r in rows if r['split'] != 'train'}:
        raise ValueError('Development/test IDs and frame matrices differ')
    if {r['lang'] for r in rows if r['split'] == 'dev'} != {'ar', 'en'}:
        raise ValueError('The selection criterion needs Arabic and English development rows')


def evaluate(bundle, output, width=WIDTH):
    inputs = json.loads((bundle / 'inputs.json').read_text(encoding='utf-8'))
    rows, alphabet = inputs['rows'], inputs['alphabet']
    guesses = {}
    with np.load(bundle / 'frames.npz', allow_pickle=False) as frames:
        validate(rows, frames.files)
        model = CharacterTrigram((r['reference'] for r in rows if r['split'] == 'train'), alphabet)
        for split in ('dev', 'test'):
            subset = [r for r in rows if r['split'] == split]
            for i, row in enumerate(subset, 1):
                key = row['id']
                matrix = frames[key]
                candidates = [dict(text=text, visual=score, language=model.score(text))
                              for text, score in beam(matrix, alphabet, width)]
                guesses[key] = candidates
                if split == 'test':
                    row['greedy'] = greedy(matrix, alphabet)
                    if row['greedy'] != row['baseline']:
                        raise ValueError(f'Previous greedy transcript differs for {key}')
                    row['beam_first'] = candidates[0]['text']
                    row['automatic'] = select(candidates, weight)
                    row['candidates'] = candidates
                    row['oracle'] = min((c['text'] for c in candidates), key=lambda t: edits(row['reference'], t))
                if i % 100 == 0:
                    print(f'{split} {i}/{len(subset)}', flush=True)
            if split == 'dev':
                weight, sweep = fit_weight(subset, guesses)
                print(f'Weight selected on development clips: {weight:g}', flush=True)
    test = [r for r in rows if r['split'] == 'test']
    arabic = [r for r in test if r['lang'] == 'ar']
    cohorts = {'all_arabic': arabic, 'clear_arabic': [r for r in arabic if r['clear']],
               'mixed_arabic': [r for r in arabic if re.search('[a-z]', r['reference'])],
               'corroborated_clear_arabic': [r for r in arabic if r['clear'] and r.get('corroborated')],
               'clear_english': [r for r in test if r['lang'] == 'en' and r['clear']]}
    results = dict(beam_width=width, requested_candidates=TOP, weight=weight, dev_sweep=sweep,
                   split_counts=dict(Counter(r['split'] for r in rows)),
                   test_list_sizes=dict(Counter(len(r['candidates']) for r in test)),
                   cohorts={k: summary(group) for k, group in cohorts.items() if group})
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('predictions', test), ('scores', results)]:
        path = output / (name + '.json')
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temporary.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--output', type=Path, help='Output directory (default: input bundle)')
    parser.add_argument('--beam-width', type=int, default=WIDTH, help='Number of prefixes kept after each frame')
    args = parser.parse_args()
    evaluate(args.bundle, args.output or args.bundle, args.beam_width)
