#!/usr/bin/env python3
"""Read and check completed study evidence without loading a model or writing files."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from study.economics import case_values, gate
from study.task import question, route


def read_predictions(run, split, filename, allowed_arms):
    """Verify data hashes, gold labels, unique requests and exact-label scores.

    This checks saved evidence against its original data. It does not require
    current source hashes to equal the frozen experiment implementation, and
    does not repair or append to prediction files.
    """
    manifest = json.loads((run / 'manifest.json').read_text())
    data_path = run / 'data' / f'{split}.json'
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    if manifest['data_sha256'][data_path.name] != digest:
        raise ValueError(f'Data hash mismatch: {data_path}')

    cases = json.loads(data_path.read_text())
    gold = {row['id']: row for row in cases}
    if len(gold) != len(cases):
        raise ValueError(f'Duplicate input IDs: {data_path}')
    for row in cases:
        if row['expected'] != route(row['ticket']) or row['id'] != question(row['ticket']):
            raise ValueError(f'Gold data disagrees with the task: {data_path}')

    path = run / split / filename
    records = []
    seen = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row['id'], row['arm'], row['repeat'])
        target = gold.get(row['id'])
        if key in seen or target is None or row['arm'] not in allowed_arms:
            raise ValueError(f'Duplicate or unexpected request: {path}')
        if (
            row['ticket'] != target['ticket']
            or row['expected'] != target['expected']
            or row['correct'] != (row['prediction'].strip() == target['expected'])
        ):
            raise ValueError(f'Prediction disagrees with its data or score: {path}')
        if not math.isfinite(row['seconds']) or row['seconds'] < 0:
            raise ValueError(f'Invalid request duration: {path}')
        seen.add(key)
        records.append(row)
    return records


def summarize(rows, planned):
    """Expose partial collection explicitly; never replace missing cases with zero."""
    cases = case_values(rows)
    if len(cases) > planned:
        raise ValueError('Saved case count exceeds the declared experiment size')
    return {
        'correct': sum(case['correct'] for case in cases.values()),
        'completed': len(cases),
        'planned': planned,
        'complete': len(cases) == planned,
        'mean_seconds': statistics.mean(row['seconds'] for row in rows) if rows else None,
        'mean_output_tokens': statistics.mean(row['output_tokens'] for row in rows) if rows else None,
    }


def collect(results):
    """Assemble the final comparison from local JSONL, not copied headline numbers."""
    original = results / 'policy-8b-calibration-001'
    revised = results / 'policy-8b-rule-training-001'
    thinking = results / 'policy-8b-thinking-probe-001'
    compact = results / 'policy-compact-001'

    base = read_predictions(original, 'validation', 'base.jsonl', {'context', 'cached'})
    lora = read_predictions(original, 'validation', 'lora.jsonl', {'lora'})
    rules = read_predictions(revised, 'validation', 'lora.jsonl', {'lora'})
    contexts = [row for row in base if row['arm'] == 'context']
    cached = [row for row in base if row['arm'] == 'cached']
    comparison = {
        'full_policy': summarize(contexts, 96),
        'cached_policy': summarize(cached, 96),
        'original_adapter': summarize(lora, 96),
        'explanation_adapter': summarize(rules, 96),
    }
    complete = all(item['complete'] for item in comparison.values())
    if complete:
        expected_ids = {row['id'] for row in contexts}
        if any(
            {row['id'] for row in arm} != expected_ids
            for arm in (cached, lora, rules)
        ):
            raise ValueError('Complete validation arms do not contain the same tickets')

    probe = read_predictions(thinking, 'validation', 'lora.jsonl', {'lora'})
    short = read_predictions(compact, 'validation', 'compact.jsonl', {'cached'})
    short_ids = {row['id'] for row in short}
    paired_long = [row for row in cached if row['id'] in short_ids]
    if {row['id'] for row in paired_long} != short_ids:
        raise ValueError('Compact and original baseline cases do not pair')

    fit = read_predictions(revised, 'train', 'lora.jsonl', {'lora'})
    fit_ids = {row['id'] for row in fit}
    old_fit = read_predictions(original, 'train', 'lora.jsonl', {'lora'})
    old_fit = [row for row in old_fit if row['id'] in fit_ids]
    if {row['id'] for row in old_fit} != fit_ids:
        raise ValueError('Training probes do not pair')

    manifest = json.loads((revised / 'manifest.json').read_text())
    revision_seconds = sum(stage['seconds'] for stage in manifest['stages'].values())
    heldout_files = [
        str(path) for run in (original, revised, thinking, compact)
        for path in (run / 'test').glob('*.jsonl')
    ]
    return {
        'validation': comparison,
        'original_quality_gate': gate(base + lora) if complete else None,
        'revised_quality_gate': gate(base + rules) if complete else None,
        'thinking_pilot': summarize(probe, 24),
        'compact_pilot': summarize(short, 24),
        'long_policy_on_compact_completed_cases': summarize(paired_long, len(short_ids)),
        'training_probe': summarize(fit, 48),
        'original_adapter_on_training_probe': summarize(old_fit, len(fit_ids)),
        'original_training_seconds': manifest['original_training_seconds'],
        'revision_training_seconds': revision_seconds,
        'total_training_seconds': manifest['original_training_seconds'] + revision_seconds,
        'heldout_prediction_files': heldout_files,
        'scope': 'Development evidence only. Timings are descriptive; no quality-matched break-even was established.',
    }


def display_row(name, row):
    seconds = f"{row['mean_seconds']:.3f}s" if row['mean_seconds'] is not None else 'unmeasured'
    collection = 'complete' if row['complete'] else f"INCOMPLETE: {row['completed']}/{row['planned']} collected"
    print(f"{name:<30} {row['correct']:>2}/{row['completed']:<2}  {seconds:>10}  {collection}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--json', action='store_true', help='Print the verified report as JSON')
    args = parser.parse_args()
    try:
        report = collect(args.results)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Cannot review local evidence: {exc}\nSee docs/RESULTS.md for the committed report.\n')
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print('Context injection vs LoRA: saved development results\n')
    for name, row in report['validation'].items():
        display_row(name, row)
    print('\nSeparate pilots (different sample sizes):')
    display_row('adapter thinking toggle', report['thinking_pilot'])
    display_row('compact policy', report['compact_pilot'])
    display_row('long policy, same compact cases', report['long_policy_on_compact_completed_cases'])
    print(f"\nRevised adapter quality gate: {report['revised_quality_gate']['passes'] if report['revised_quality_gate'] else 'not assessable'}")
    print(f"Total original + revision training: {report['total_training_seconds']:.2f}s")
    print(f"Held-out prediction files: {len(report['heldout_prediction_files'])}")
    print(report['scope'])


if __name__ == '__main__':
    main()
