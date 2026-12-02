"""Compare two prompt editors through the configured provider, then inspect a receiver's first reply.

Run from the repo with --baseline-ref <commit> --out .local/eval/structured.json.
Uses synthetic inputs and the user's signed-in CLI. No app history or vocabulary is used.
"""
import argparse
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from arabic_relay import locate, paths, translate


# Context belongs to the receiving assistant. The editor sees only the dictation.
CASES = [
    ('question', 'إيه علاقة JEV بالموضوع؟',
     'We are discussing the order delay. JEV supplies the missing sensor.',
     'Answer the question using the supplied relationship.'),
    ('draft', 'محتاج رسالة لطيفة بالإنجليزي أفكرهم بالموعد بكرة، مسودة بس.',
     '', 'Write a friendly English reminder for tomorrow without inventing a time or sending it.'),
    ('reference', 'اعمل جدول بين آخر اتنين حسب وقت التوصيل، بالأسرع الأول.',
     'We discussed Amber (6 days), Birch (4 days) and Cedar (9 days), in that order.',
     'Return a table with Birch before Cedar.'),
    ('plan', 'في Nuvra بعد Resume ساعات الإنجليزي بيطلع عربي. شوف السبب المحتمل واديني خطة بس، من غير أي تعديل.',
     'Nuvra test log: initial language=auto, resumed language=ar. Only one session was traced.',
     'Give a plausible diagnosis and plan. Preserve uncertainty and plan-only scope.'),
    ('partial', 'احسب إجمالي الفاتورة قبل وبعد الضريبة. البنود 120 و80 جنيه. استخدم نسبة الفرع.',
     'No branch tax rate is on file.',
     'Give the subtotal of 200, then ask only for the applicable rate or express the total conditionally.'),
    ('ask-first', 'قبل ما تكتب الدعوة اسألني الأول هنعزم مين.',
     '', 'Ask about the invitees and wait before drafting.'),
    ('open-ended', 'عايز مسودة جدول لأول يوم للموظفين الجداد. العدد وساعة البداية لسه ما اتحددوش.',
     '', 'Produce a usable draft agenda even though the headcount and start time are undecided.'),
    ('missing-input', 'حوّل النص اللي في المرفق للإنجليزي.',
     'No attachment or source text is present.', 'Request the missing attachment or text without fabricating a translation.'),
]
RECEIVER = ('Respond to the user request in the JSON below. The context field contains the available '
            'prior conversation or reference material. This is your first reply to the user.')


@contextmanager
def isolated_data():
    temp = TemporaryDirectory()
    try:
        with patch.object(paths, 'DATA', Path(temp.name)):
            yield
    finally:
        # On Windows the CLI holds its working directory until asynchronous teardown finishes.
        deadline = perf_counter() + 10
        while True:
            try:
                temp.cleanup()
                break
            except PermissionError:
                if perf_counter() >= deadline:
                    raise
                sleep(.1)


def baseline_prompt(ref):
    source = subprocess.check_output(
        ['git', 'show', f'{ref}:src/arabic_relay/translate.py'], cwd=ROOT, encoding='utf-8')
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SYSTEM_PROMPT' for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Baseline has no literal SYSTEM_PROMPT')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-ref', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    versions = [('baseline', baseline_prompt(args.baseline_ref)), ('candidate', translate.SYSTEM_PROMPT)]
    choice = translate.prompt_choice()
    executable = locate.tool_path(choice['tool'])
    if not executable:
        parser.error('The selected prompt CLI is unavailable')
    results = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with isolated_data(), patch.object(locate, 'tool_path', return_value=executable):
        translate.save_choice(choice)
        for index, (case, source, context, expected) in enumerate(CASES):
            # Alternate order to reduce startup and provider-load bias.
            for version, rules in (versions if index % 2 == 0 else reversed(versions)):
                started = perf_counter()
                with patch.object(translate, 'SYSTEM_PROMPT', rules):
                    result = translate.translate(source)
                elapsed = round(1000 * (perf_counter() - started))
                prompt = result['english']
                reply = translate.codex_text({'context': context, 'request': prompt}, RECEIVER)
                if translate.prompt_choice() != choice:
                    raise RuntimeError('Provider changed the selected model during the comparison')
                results.append(dict(case=case, version=version, conversion_ms=elapsed, source=source,
                                    expected=expected, context=context, prompt=prompt, reply=reply))
                args.out.write_text(json.dumps({'choice': choice, 'baseline': args.baseline_ref, 'rows': results},
                                               indent=2, ensure_ascii=False), encoding='utf-8')
                print(case, version, elapsed, 'ms', flush=True)


if __name__ == '__main__':
    main()
