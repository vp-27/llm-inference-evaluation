"""Plan CPU-safe requests, then load MLX only inside the GPU worker.

Read evaluation_plan for provenance and sampling, completed_rows for resume, and
worker.infer for prompt construction, immutable prefix caching and exact scoring.
"""

import argparse
import copy
import json
import random
import time
import hashlib
import importlib.metadata
from pathlib import Path
from .task import messages, LABELS
from .answers import extract_answer


def evaluation_plan(run, split, phase, repeats, case_limit=None):
    """Plan and fingerprint requests before importing MLX or loading weights."""
    if repeats < 1 or (case_limit is not None and case_limit < 1):
        raise ValueError('Repeats and case limit must be positive')
    manifest = json.loads((run / 'manifest.json').read_text())
    environment = {
        name: importlib.metadata.version(name) for name in manifest.get('environment', {})
    }
    if environment != manifest.get('environment', {}):
        raise ValueError('Runtime package versions changed')
    data = run / 'data' / f'{split}.json'
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if manifest.get('data_sha256', {}).get(data.name, digest) != digest:
        raise ValueError('Evaluation data hash changed')
    rows = json.loads(data.read_text())
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate case IDs')
    if split == 'train' and phase != 'lora':
        raise ValueError('Training probes are adapter-only')
    arms = ['lora'] if phase == 'lora' else ['context', 'cached']

    # A prefix of this order is balanced by gold queue; predictions play no role.
    groups = [[row for row in rows if row['expected'] == label] for label in LABELS]
    rng = random.Random(17)
    for group in groups:
        rng.shuffle(group)
    ordered = [
        group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)
    ]
    selected = ordered[:case_limit] if case_limit is not None else ordered
    jobs = [
        (row, arm, repeat)
        for row in selected for arm in arms for repeat in range(repeats)
    ]
    rng.shuffle(jobs)
    adapter = Path(manifest.get('adapter_path', run / 'adapter'))
    identity = {
        'checkpoint': manifest['checkpoint'],
        'revision': manifest.get('resolved_revision'),
        'data_sha256': digest,
        'split': split,
        'phase': phase,
        'repeats': repeats,
        'environment': environment,
        'arm_config': {
            arm: manifest.get('arm_config', {}).get(arm, {'thinking': False, 'max_tokens': 16})
            for arm in arms
        },
        'source_sha256': {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('runtime.py', 'answers.py', 'task.py')
        },
    }
    if phase == 'lora':
        identity['adapter_sha256'] = {
            name: hashlib.sha256((adapter / name).read_bytes()).hexdigest()
            for name in ('adapter_config.json', 'adapters.safetensors')
        }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return manifest, adapter, jobs, fingerprint


def completed_rows(path, jobs, fingerprint, resume=False):
    """Reject mixed evidence; recover only an interrupted final JSONL write."""
    if not path.exists():
        return {}
    if not resume:
        raise FileExistsError(f'{path} exists; use --resume to reuse verified predictions')
    expected = {(row['id'], arm, repeat): row for row, arm, repeat in jobs}
    completed = {}
    content = path.read_bytes()
    offset = 0
    truncate = None
    lines = content.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            if index == len(lines) - 1 and not line.endswith(b'\n'):
                truncate = offset
                break
            raise ValueError('Corrupt prediction file; only a torn final line can be recovered')
        key = (row['id'], row['arm'], row['repeat'])
        gold = expected.get(key)
        if key in completed or gold is None or row.get('execution_sha256') != fingerprint:
            raise ValueError('Duplicate, out-of-plan or incompatible saved prediction')
        if (
            row['ticket'] != gold['ticket']
            or row['expected'] != gold['expected']
            or row['correct'] != (row['prediction'].strip() == gold['expected'])
        ):
            raise ValueError('Saved prediction disagrees with data or score')
        completed[key] = row
        offset += len(line)
    if truncate is not None:
        with path.open('r+b') as output:
            output.truncate(truncate)
    elif content and not content.endswith(b'\n'):
        with path.open('ab') as output:
            output.write(b'\n')
    return completed


def worker(run, split, phase, repeats, case_limit=None, seconds=None, resume=False):
    """Generate and flush each request, skipping already verified predictions."""
    session_started = time.perf_counter()
    manifest, adapter, jobs, fingerprint = evaluation_plan(run, split, phase, repeats, case_limit)
    folder = run / split
    folder.mkdir(exist_ok=True)
    output_path = folder / f'{phase}.jsonl'
    completed = completed_rows(output_path, jobs, fingerprint, resume)
    pending = [job for job in jobs if (job[0]['id'], job[1], job[2]) not in completed]
    if not pending:
        print(f'{split}/{phase}: {len(completed)}/{len(jobs)} already saved; no model loaded', flush=True)
        return

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    started = time.perf_counter()
    model, tokenizer = load(
        manifest['checkpoint'], adapter_path=str(adapter) if phase == 'lora' else None
    )
    mx.eval(model.parameters())
    mx.synchronize()
    load_seconds = time.perf_counter() - started
    rows = [job[0] for job in jobs]
    default = {'thinking': False, 'max_tokens': 16}
    system = messages(rows[0]['ticket'], context=True)[:1]
    prefix = tokenizer.apply_chat_template(
        system, add_generation_prompt=False, tokenize=True, return_dict=False
    )
    cache = None
    cache_seconds = 0
    if phase == 'base':
        cache = make_prompt_cache(model)
        started = time.perf_counter()
        model(mx.array(prefix)[None], cache=cache)
        mx.eval([layer.state for layer in cache])
        mx.synchronize()
        cache_seconds = time.perf_counter() - started
        cached_offsets = [layer.offset for layer in cache]
    sampler = make_sampler(temp=0)

    def infer(row, arm):
        mx.synchronize()
        start = time.perf_counter()
        config = manifest.get('arm_config', {}).get(arm, default)
        tokens = tokenizer.apply_chat_template(
            messages(row['ticket'], context=arm != 'lora'),
            add_generation_prompt=True,
            enable_thinking=config['thinking'],
            tokenize=True,
            return_dict=False,
        )
        prefix_thinking = (
            config['thinking']
            and tokenizer.rfind_think_start(tokens) > tokenizer.rfind_think_end(tokens)
        )
        kwargs = {}
        cached_tokens = 0
        if arm == 'cached':
            if tokens[:len(prefix)] != prefix:
                raise RuntimeError('Cached prefix differs from full prompt')
            kwargs['prompt_cache'] = copy.deepcopy(cache)
            tokens = tokens[len(prefix):]
            cached_tokens = len(prefix)
        # Do not retain per-token log-probability arrays across a long thinking response.
        chunks = []
        last = None
        for part in stream_generate(
            model, tokenizer, tokens,
            max_tokens=config['max_tokens'], sampler=sampler, **kwargs
        ):
            chunks.append(part.text)
            last = part
        mx.synchronize()
        if last is None:
            raise RuntimeError('No generation result')
        if arm == 'cached' and [layer.offset for layer in cache] != cached_offsets:
            raise RuntimeError('Shared prefix cache was mutated')
        raw = ''.join(chunks)
        prediction, reasoning = extract_answer(
            raw, config['thinking'], prefix_thinking=prefix_thinking
        )
        elapsed = time.perf_counter() - start
        return {
            **row,
            'arm': arm,
            'prediction': prediction,
            'correct': prediction.strip() == row['expected'],
            'seconds': elapsed,
            'cached_tokens': cached_tokens,
            'processed_prompt_tokens': len(tokens),
            'output_tokens': last.generation_tokens,
            'finish_reason': last.finish_reason,
            'raw_response': raw,
            'thinking': reasoning,
            'thinking_enabled': config['thinking'],
            'generation_budget': config['max_tokens'],
            'peak_memory_gb': last.peak_memory,
        }

    arms = ['lora'] if phase == 'lora' else ['context', 'cached']
    warmup = {arm: infer(rows[0], arm)['seconds'] for arm in arms}
    finished = len(completed)
    with output_path.open('a' if resume else 'x') as output:
        for row, arm, repeat in pending:
            if seconds is not None and time.perf_counter() - session_started >= seconds:
                break
            result = infer(row, arm)
            result['repeat'] = repeat
            result['execution_sha256'] = fingerprint
            output.write(json.dumps(result) + '\n')
            output.flush()
            finished += 1
            if finished % 8 == 0 or finished == len(jobs):
                print(f'{split}/{phase}: {finished}/{len(jobs)}', flush=True)
    setup_path = folder / f'{phase}-setup.json'
    setup = json.loads(setup_path.read_text()) if setup_path.exists() else {'sessions': []}
    session = {
        'load_seconds': load_seconds,
        'cache_build_seconds': cache_seconds,
        'cache_prefix_tokens': len(prefix) if phase == 'base' else 0,
        'warmup_seconds': warmup,
        'peak_memory_gb': mx.get_peak_memory() / 1e9,
        'execution_sha256': fingerprint,
        'completed_before': len(completed),
        'completed_after': finished,
        'target_requests': len(jobs),
        'session_seconds': time.perf_counter() - session_started,
        'status': 'complete' if finished == len(jobs) else 'budget_paused',
    }
    setup.update(session)
    setup.setdefault('sessions', []).append(session)
    setup_path.write_text(json.dumps(setup, indent=2) + '\n')
    print(f'{split}/{phase}: {session["status"]}; {finished}/{len(jobs)} saved', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'validation', 'test'], required=True)
    parser.add_argument('--phase', choices=['base', 'lora'], required=True)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--case-limit', type=int, help='Balanced prefix of cases, selected without predictions')
    parser.add_argument('--seconds', type=float, help='Stop between requests after this session budget')
    parser.add_argument('--resume', action='store_true', help='Reuse fingerprint-verified completed predictions')
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error('--seconds must be positive')
    worker(args.run, args.split, args.phase, args.repeats, args.case_limit, args.seconds, args.resume)


if __name__ == '__main__':
    main()
