"""Check comparable quality before calculating local wall-time break-even.

The completed study failed its development quality screen. The held-out bootstrap
and cost scenarios were implemented and CPU-tested, but no economic crossing was
measured or claimed.
"""

import math
import random
import statistics

from .task import LABELS


def case_values(rows):
    """Treat repeated responses as one ticket, not independent examples."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row['id'], []).append(row)
    return {
        key: {
            'correct': all(r['correct'] for r in items),
            'seconds': statistics.mean(r['seconds'] for r in items),
            'expected': items[0]['expected'],
        }
        for key, items in grouped.items()
    }


def quality(rows):
    cases = case_values(rows)
    return statistics.mean(r['correct'] for r in cases.values()) if cases else 0.0


def paired_interval(rows, value, draws=2000):
    """Bootstrap whole tickets within gold-label groups, pairing all three arms."""
    by_arm = {
        arm: case_values([r for r in rows if r['arm'] == arm])
        for arm in ('context', 'cached', 'lora')
    }
    ids = set(by_arm['context'])
    if any(set(items) != ids for items in by_arm.values()):
        raise ValueError('Unpaired assessment cases')
    groups = {}
    for key in sorted(ids):
        groups.setdefault(by_arm['context'][key]['expected'], []).append(key)
    rng = random.Random(17)
    estimates = []
    for _ in range(draws):
        sample = [rng.choice(group) for group in groups.values() for _ in group]
        estimates.append(statistics.mean(value(by_arm, key) for key in sample))
    estimates.sort()
    return [estimates[int(.025 * draws)], estimates[int(.975 * draws)]]


def gate(rows, inferential=False):
    """Require >=90% accuracy and an adapter within 2 points of each baseline.

    Missing arms stay None. The optional bootstrap screen was reserved for a
    final held-out comparison; that comparison never ran in the completed study.
    """
    arms = {
        arm: [r for r in rows if r['arm'] == arm]
        for arm in ('context', 'cached', 'lora')
    }
    scores = {arm: quality(items) if items else None for arm, items in arms.items()}
    passes = bool(
        all(arms.values())
        and min(scores.values()) >= 0.90
        and scores['lora'] >= max(scores['context'], scores['cached']) - 0.02
    )
    result = {
        'passes': passes,
        'accuracy': scores,
        'rule': 'all arms >=90%; LoRA no more than 2 percentage points below each context arm',
    }
    if inferential and all(arms.values()):
        intervals = {
            arm: paired_interval(
                rows,
                lambda a, k: float(a['lora'][k]['correct']) - float(a[arm][k]['correct']),
            )
            for arm in ('context', 'cached')
        }
        result['paired_bootstrap_difference_95pct'] = intervals
        result['passes'] = passes and all(interval[0] >= -0.02 for interval in intervals.values())
        result['rule'] += '; held-out paired bootstrap lower bounds must also be >=-0.02'
    return result


def break_even(upfront, context_per_query, lora_per_query):
    """Solve upfront + N*lora < N*context for the first integer request count."""
    saving = context_per_query - lora_per_query
    if saving <= 0:
        return None
    return max(1, math.floor(upfront / saving) + 1)


def costs(rows, training_seconds, cache_build_seconds):
    """Produce cache-hit scenarios only after the held-out quality screen passes."""
    per = {
        arm: statistics.mean(r['seconds'] for r in rows if r['arm'] == arm)
        for arm in ('context', 'cached', 'lora')
    }
    quality_result = gate(rows, inferential=True)
    scenarios = []
    if quality_result['passes']:
        for hit_rate in (0.0, 0.5, 0.9, 1.0):
            context = (1 - hit_rate) * per['context'] + hit_rate * per['cached']
            cache_setup = cache_build_seconds if hit_rate > 0 else 0
            interval = paired_interval(
                rows,
                lambda a, k: (1 - hit_rate) * a['context'][k]['seconds']
                + hit_rate * a['cached'][k]['seconds']
                - a['lora'][k]['seconds'],
            )
            scenarios.append({
                'cache_hit_rate': hit_rate,
                'context_mean_query_seconds': context,
                'first_strictly_cheaper_request': break_even(
                    training_seconds - cache_setup, context, per['lora']
                ),
                'per_query_saving_95pct_seconds': interval,
                'positive_saving_supported': interval[0] > 0,
                'totals': [
                    {
                        'requests': n,
                        'context_seconds': cache_setup + n * context,
                        'lora_seconds': training_seconds + n * per['lora'],
                    }
                    for n in (10, 100, 1000, 10000, 100000)
                ],
            })
    return {
        'quality_gate': quality_result,
        'mean_query_seconds': per,
        'training_seconds': training_seconds,
        'arm_diagnostics': {
            arm: {
                'unique_tickets': len(case_values([r for r in rows if r['arm'] == arm])),
                'requests': sum(r['arm'] == arm for r in rows),
                'invalid_outputs': sum(
                    r['prediction'].strip() not in LABELS for r in rows if r['arm'] == arm
                ),
                'length_stops': sum(
                    r['finish_reason'] == 'length' for r in rows if r['arm'] == arm
                ),
            }
            for arm in ('context', 'cached', 'lora')
        },
        'cache_build_seconds': cache_build_seconds,
        'scenarios': scenarios,
        'scope': 'local sequential warm serving; cache forks/tokenization counted per query; loading, engineering labor, retraining, energy and currency excluded',
        'uncertainty': 'paired stratified ticket bootstrap, 2000 draws; repeated responses are clustered, not independent; one training run and fixed phase order',
    }
