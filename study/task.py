"""A controlled business-policy classification task, not real customer data."""
import itertools
import hashlib
import json
import random
from pathlib import Path

LABELS = ('SEC', 'INC', 'BIL', 'SHP', 'TEC', 'CAR')
SHORT = 'Route this support ticket. Reply with exactly one queue code: SEC, INC, BIL, SHP, TEC, or CAR. No explanation.'
POLICY = '''You are the routing clerk for a subscription hardware company. Apply the current support policy below to each incoming ticket. Select exactly one queue; never produce multiple queues, prose, or a priority number.

Queue codes:
SEC is the security response queue. INC is the organization incident queue. BIL is billing operations. SHP is shipping operations. TEC is technical support. CAR is customer care.

Tickets describe the following fields in ordinary language. Infer the field values from the customer's statements, then apply the rules. An unavailable service means outage; a compromised account means security; inability to access an account means access. Do not confuse these categories.
Ticket fields:
issue is one of security, outage, charge, refund, delivery, bug, access, howto.
tier is individual or enterprise. scope is one_user or organization. age_days is an integer from 0 to 60. impact is minor or blocked. A blocked ticket means the customer cannot continue their work; an organization scope means multiple people in one organization are affected. age_days is the elapsed number of days associated with the issue, not the age of the customer.

Apply these rules in order and stop at the first matching rule:
1. Every security issue goes to SEC. This overrides tier, scope, age, and impact. Never send security issues to the incident or technical queues.
2. An outage with organization scope goes to INC, regardless of tier or impact.
3. A refund older than 30 days goes to CAR for a policy review. Exactly 30 days is not older than 30.
4. All remaining charge and refund issues go to BIL. An old charge still goes to BIL: the age exception applies only to refunds.
5. A delivery issue older than 30 days goes to CAR for a policy review. All other delivery issues go to SHP, even if the customer is enterprise or blocked.
6. A bug or remaining outage goes to INC only when the tier is enterprise AND the impact is blocked. Otherwise it goes to TEC. Organization scope alone does not escalate a bug.
7. An access issue goes to TEC only when the tier is enterprise AND the impact is blocked. All other access issues go to CAR.
8. A howto issue goes to CAR, regardless of the other fields.

These rules are exhaustive. Do not invent exceptions or infer a different issue. Use the provided fields as authoritative. Output exactly one of SEC, INC, BIL, SHP, TEC, CAR.'''


def route(ticket):
    """Compute the gold queue from known fields, using first-match precedence."""
    issue, tier, scope, age, impact = (
        ticket[k] for k in ('issue', 'tier', 'scope', 'age_days', 'impact')
    )
    if issue == 'security':
        return 'SEC'
    if issue == 'outage' and scope == 'organization':
        return 'INC'
    if issue == 'refund' and age > 30:
        return 'CAR'
    if issue in ('charge', 'refund'):
        return 'BIL'
    if issue == 'delivery':
        return 'CAR' if age > 30 else 'SHP'
    if issue in ('bug', 'outage'):
        return 'INC' if tier == 'enterprise' and impact == 'blocked' else 'TEC'
    if issue == 'access':
        return 'TEC' if tier == 'enterprise' and impact == 'blocked' else 'CAR'
    if issue == 'howto':
        return 'CAR'
    raise ValueError(issue)


def question(ticket):
    """Render fields as customer prose; rotate sentence order deterministically."""
    issue_text = {
        'security': 'I think my account has been compromised.',
        'outage': 'The service is unavailable.',
        'charge': 'I need help with a charge on my invoice.',
        'refund': 'I want a refund.',
        'delivery': 'I need help with my delivery.',
        'bug': 'I found a software bug.',
        'access': 'I cannot get access to my account.',
        'howto': 'I need instructions on using a feature.',
    }
    sentences = [
        issue_text[ticket['issue']],
        'We have an enterprise plan.' if ticket['tier'] == 'enterprise' else "I'm on an individual plan.",
        'People across our organization are affected.'
        if ticket['scope'] == 'organization' else 'Only one user is affected.',
        f"This issue is {ticket['age_days']} days old.",
        'We cannot continue work.' if ticket['impact'] == 'blocked' else 'We can keep working.',
    ]
    offset = int(
        hashlib.sha256(json.dumps(ticket, sort_keys=True).encode()).hexdigest()[:8], 16
    ) % len(sentences)
    return 'Ticket: ' + ' '.join(sentences[offset:] + sentences[:offset])


def messages(ticket, context=False):
    """Build model inputs. Gold fields/labels are never sent as separate inputs."""
    return [
        {'role': 'system', 'content': POLICY if context else SHORT},
        {'role': 'user', 'content': question(ticket)},
    ]


def generate(seed=20261028):
    """Create balanced, disjoint splits over the fixed template distribution.

    Shuffling within each gold queue produces 64/16/32 examples per queue for
    training/validation/test. This balances labels, not every policy branch.
    """
    groups = {label: [] for label in LABELS}
    keys = ('issue', 'tier', 'scope', 'age_days', 'impact')
    values = [
        ('security', 'outage', 'charge', 'refund', 'delivery', 'bug', 'access', 'howto'),
        ('individual', 'enterprise'),
        ('one_user', 'organization'),
        range(61),
        ('minor', 'blocked'),
    ]
    for combo in itertools.product(*values):
        ticket = dict(zip(keys, combo))
        groups[route(ticket)].append(ticket)
    rng = random.Random(seed)
    splits = {name: [] for name in ('train', 'validation', 'test')}
    for label, tickets in groups.items():
        rng.shuffle(tickets)
        offset = 0
        for split, n in (('train', 64), ('validation', 16), ('test', 32)):
            for ticket in tickets[offset:offset + n]:
                splits[split].append({
                    'id': question(ticket),
                    'ticket': ticket,
                    'expected': label,
                })
            offset += n
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def prepare(path):
    """Write evaluation JSON and short-instruction supervised training JSONL."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    splits = generate()
    for split, rows in splits.items():
        (path / f'{split}.json').write_text(json.dumps(rows, indent=2) + '\n')
    for split, filename in (('train', 'train.jsonl'), ('validation', 'valid.jsonl')):
        examples = [
            {'messages': messages(r['ticket']) + [
                {'role': 'assistant', 'content': r['expected']}
            ]}
            for r in splits[split]
        ]
        (path / filename).write_text(''.join(json.dumps(r) + '\n' for r in examples))
    (path / 'policy.txt').write_text(POLICY + '\n')
    return splits
