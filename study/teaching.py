"""Deterministic training explanations for the fixed, synthetic support policy."""

from .task import messages, route


def explanation(ticket):
    """Annotate the first matching rule using known fields, not another LLM."""
    issue = ticket['issue']
    age = ticket['age_days']
    enterprise = ticket['tier'] == 'enterprise'
    blocked = ticket['impact'] == 'blocked'
    if issue == 'security':
        return 'Rule 1: security overrides all other fields; use security response.'
    if issue == 'outage' and ticket['scope'] == 'organization':
        return 'Rule 2: organization-wide outage overrides tier and impact; use incidents.'
    if issue == 'refund':
        return (
            f'Rule 3: refund age {age} > 30; use customer care for policy review.'
            if age > 30 else f'Rule 4: refund age {age} <= 30; use billing.'
        )
    if issue == 'charge':
        return 'Rule 4: a charge uses billing; the refund age exception does not apply.'
    if issue == 'delivery':
        return (
            f'Rule 5: delivery age {age} > 30; use customer care for policy review.'
            if age > 30 else f'Rule 5: delivery age {age} <= 30; use shipping.'
        )
    flags = f'enterprise={"yes" if enterprise else "no"}, blocked={"yes" if blocked else "no"}'
    if issue in ('bug', 'outage'):
        subject = 'Bug' if issue == 'bug' else 'One-user outage'
        decision = (
            'Both hold; use incidents.' if enterprise and blocked
            else 'Both are required and do not both hold; use technical support.'
        )
        return f'Rule 6: {subject}; {flags}. {decision}'
    if issue == 'access':
        decision = (
            'Both hold; use technical support.' if enterprise and blocked
            else 'Both are required and do not both hold; use customer care.'
        )
        return f'Rule 7: access; {flags}. {decision}'
    if issue == 'howto':
        return 'Rule 8: a how-to request always uses customer care.'
    raise ValueError(issue)


def example(row):
    """Reasoning is a supervised assistant target, never an evaluation input."""
    if row['expected'] != route(row['ticket']):
        raise ValueError('Incorrect training label')
    return {
        'messages': messages(row['ticket']) + [{
            'role': 'assistant',
            'reasoning_content': explanation(row['ticket']),
            'content': row['expected'],
        }]
    }
