"""Separate generated thinking from the final answer before exact-label scoring."""


def extract_answer(raw, thinking, prefix_thinking=False):
    """Return (final_answer, explanation), respecting Qwen's thinking delimiters.

    An unfinished thought has no final answer. A queue mentioned while thinking
    must never be mistaken for the model's decision.
    """
    if not thinking:
        return raw, ''
    if '</think>' in raw:
        reasoning, final = raw.split('</think>', 1)
        return final.strip(), reasoning.removeprefix('<think>').strip()
    if '<think>' in raw:
        return '', raw.split('<think>', 1)[1].strip()
    if prefix_thinking:
        return '', raw.strip()
    # Thinking-enabled models may answer directly; only an exact label can pass scoring.
    return raw, ''
