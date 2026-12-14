#!/usr/bin/env python3
"""One 24-ticket cached compact-policy check, with a cumulative four-minute GPU budget."""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_study import run_logged,save
from scripts.diagnose_adapter import sha,predictions
from study.task import LABELS,POLICY,question,route
from study.runtime import evaluation_plan,completed_rows
from study.answers import extract_answer

POLICY_FILE=ROOT/'policies/compact.txt'
BUDGET=240
CASES=24


def parse_rules(text):
    """Parse only the compact card's explicit decision table, never execute text."""
    rules=[]
    fields={'issue','tier','scope','impact','age_days'}
    for line in text.splitlines():
        if ' -> ' not in line:continue
        condition,label=line.split(' -> ')
        if label not in LABELS:raise ValueError('Unknown queue in compact policy')
        clauses=[]
        for clause in condition.split(' & '):
            match=re.fullmatch(r'(\w+)(=|>)([a-z_0-9,]+)',clause)
            if not match or match[1] not in fields:raise ValueError('Invalid compact rule clause')
            field,operator,value=match.groups()
            if operator=='>' and (field!='age_days' or not value.isdigit()):raise ValueError('Invalid threshold')
            clauses.append((field,operator,value))
        rules.append((clauses,label))
    if not rules:raise ValueError('Missing compact rules')
    return rules


def apply_rules(ticket,rules):
    for clauses,label in rules:
        if all(ticket[field]>int(value) if operator=='>' else str(ticket[field]) in value.split(',')
               for field,operator,value in clauses):return label
    raise ValueError('Compact policy is not exhaustive')


def audit_policy(text):
    rules=parse_rules(text);checked=0
    for values in itertools.product(('security','outage','charge','refund','delivery','bug','access','howto'),
                                    ('individual','enterprise'),('one_user','organization'),range(61),('minor','blocked')):
        ticket=dict(zip(('issue','tier','scope','age_days','impact'),values))
        if apply_rules(ticket,rules)!=route(ticket):raise ValueError(f'Compact policy changes a decision: {ticket}')
        checked+=1
    return {'rules':len(rules),'field_combinations_checked':checked,'all_match_oracle':True}


def messages(ticket,policy):
    return [{'role':'system','content':policy},{'role':'user','content':question(ticket)}]


def prepare(source,run):
    text=POLICY_FILE.read_text();audit=audit_policy(text)
    if run.exists():
        manifest=json.loads((run/'manifest.json').read_text())
        if manifest['source_run']!=str(source):raise ValueError('Source run changed')
        for name,digest in manifest['source_evidence_sha256'].items():
            if sha(source/name)!=digest:raise ValueError(f'Source evidence changed: {name}')
        for name,digest in manifest['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError(f'Implementation or policy changed: {name}')
        for name,digest in manifest['data_sha256'].items():
            if sha(run/'data'/name)!=digest:raise ValueError(f'Prepared input changed: {name}')
        for name,version in manifest['environment'].items():
            if importlib.metadata.version(name)!=version:raise ValueError(f'Package version changed: {name}')
        return manifest
    original=json.loads((source/'manifest.json').read_text())
    data=source/'data/validation.json'
    if sha(data)!=original['data_sha256']['validation.json']:raise ValueError('Source data changed')
    predictions(source,'validation','base')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(original['checkpoint'],local_files_only=True)
    prefix=lambda policy:tokenizer.apply_chat_template([{'role':'system','content':policy}],tokenize=True,
                                                      return_dict=False,add_generation_prompt=False)
    old=prefix(POLICY);new=prefix(text)
    if len(new)>=len(old):raise ValueError('Compact policy is not shorter in model tokens')
    cases=json.loads(data.read_text())
    for row in cases:
        tokens=tokenizer.apply_chat_template(messages(row['ticket'],text),tokenize=True,return_dict=False,
                                             add_generation_prompt=True,enable_thinking=True)
        if tokens[:len(new)]!=new:raise ValueError('Compact policy cache prefix is not exact')
    run.mkdir(parents=True);(run/'data').mkdir()
    (run/'data/validation.json').write_bytes(data.read_bytes())
    (run/'data/compact.txt').write_text(text)
    sources=[Path(__file__).resolve(),POLICY_FILE,ROOT/'scripts/run_study.py',ROOT/'scripts/diagnose_adapter.py',
             ROOT/'study/runtime.py',ROOT/'study/answers.py',ROOT/'study/task.py']
    provenance=[source/'manifest.json',data,source/'validation/base.jsonl']
    manifest={'status':'prepared','created_utc':datetime.now(timezone.utc).isoformat(),
              'purpose':'One fixed compact-policy capability/latency pilot; base model, actual prefix cache, no training',
              'source_run':str(source),'model':original['model'],'checkpoint':original['checkpoint'],
              'resolved_revision':original['resolved_revision'],'environment':original['environment'],
              'arm_config':{'context':original['arm_config']['context'],'cached':original['arm_config']['cached']},
              'pilot_cases':CASES,'cumulative_budget_seconds':BUDGET,'sessions':[],
              'scope':'24 balanced development tickets; no held-out performance or economic claim; no automatic extension',
              'source_evidence_sha256':{str(p.relative_to(source)):sha(p) for p in provenance},
              'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources},
              'data_sha256':{p.name:sha(p) for p in (run/'data').iterdir()},
              'policy_audit':audit,'tokenizer_audit':{'original_prefix_tokens':len(old),'compact_prefix_tokens':len(new),
                   'prefix_reduction_fraction':1-len(new)/len(old),'checked_prompt_prefixes':len(cases)}}
    if manifest['arm_config']['cached']!={'thinking':True,'max_tokens':2048}:
        raise ValueError('Expected the fixed reasoning-enabled cached baseline settings')
    save(run/'manifest.json',manifest)
    return manifest


def plan(run):
    manifest,_,jobs,base_fingerprint=evaluation_plan(run,'validation','base',1,CASES)
    jobs=[job for job in jobs if job[1]=='cached']
    identity={'base':base_fingerprint,'policy':sha(run/'data/compact.txt'),'worker':sha(Path(__file__))}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    return manifest,jobs,fingerprint


def report(source,run):
    _,jobs,fingerprint=plan(run)
    rows=list(completed_rows(run/'validation/compact.jsonl',jobs,fingerprint,resume=True).values())
    ids={row['id'] for row in rows}
    old=[row for row in predictions(source,'validation','base') if row['arm']=='cached' and row['id'] in ids]
    mean=lambda items,key:statistics.mean(row[key] for row in items) if items else None
    return {'completed':len(rows),'target':CASES,'status':'complete' if len(rows)==CASES else 'incomplete',
            'correct':sum(row['correct'] for row in rows),'saved_cached_correct_same_cases':sum(row['correct'] for row in old),
            'mean_seconds':mean(rows,'seconds'),'saved_cached_mean_seconds_same_cases':mean(old,'seconds'),
            'mean_output_tokens':mean(rows,'output_tokens'),'saved_cached_mean_output_tokens_same_cases':mean(old,'output_tokens'),
            'invalid_outputs':sum(row['prediction'].strip() not in LABELS for row in rows),
            'length_stops':sum(row['finish_reason']=='length' for row in rows),
            'by_queue':{label:{'correct':sum(row['correct'] for row in rows if row['expected']==label),
                              'total':sum(row['expected']==label for row in rows)} for label in LABELS},
            'decision':'Stop for review. One small development pilot; saved baseline timings are from a different session. No automatic full validation, training, test queries or break-even calculation.'}


def worker(run,seconds):
    manifest,jobs,fingerprint=plan(run);folder=run/'validation';folder.mkdir(exist_ok=True)
    path=folder/'compact.jsonl';done=completed_rows(path,jobs,fingerprint,resume=True)
    pending=[job for job in jobs if (job[0]['id'],job[1],job[2]) not in done]
    if not pending:print('24/24 already saved; no model loaded.');return
    started=time.perf_counter()
    import mlx.core as mx
    from mlx_lm import load,stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler
    policy=(run/'data/compact.txt').read_text();loaded=time.perf_counter()
    model,tokenizer=load(manifest['checkpoint'])  # Base checkpoint only: no adapter.
    mx.eval(model.parameters());mx.synchronize();load_seconds=time.perf_counter()-loaded
    prefix=tokenizer.apply_chat_template([{'role':'system','content':policy}],tokenize=True,return_dict=False,add_generation_prompt=False)
    cache=make_prompt_cache(model);cache_start=time.perf_counter()
    model(mx.array(prefix)[None],cache=cache);mx.eval([layer.state for layer in cache]);mx.synchronize()
    cache_seconds=time.perf_counter()-cache_start;offsets=[layer.offset for layer in cache]
    sampler=make_sampler(temp=0);config=manifest['arm_config']['cached']
    def infer(row):
        mx.synchronize();begin=time.perf_counter()
        tokens=tokenizer.apply_chat_template(messages(row['ticket'],policy),tokenize=True,return_dict=False,
                                             add_generation_prompt=True,enable_thinking=config['thinking'])
        if tokens[:len(prefix)]!=prefix:raise ValueError('Compact prefix differs from query')
        prefix_thinking=tokenizer.rfind_think_start(tokens)>tokenizer.rfind_think_end(tokens)
        chunks=[];last=None
        for part in stream_generate(model,tokenizer,tokens[len(prefix):],prompt_cache=copy.deepcopy(cache),
                                    max_tokens=config['max_tokens'],sampler=sampler):
            chunks.append(part.text);last=part
        mx.synchronize()
        if last is None:raise RuntimeError('No generation result')
        if [layer.offset for layer in cache]!=offsets:raise RuntimeError('Shared cache was mutated')
        raw=''.join(chunks);prediction,thinking=extract_answer(raw,True,prefix_thinking=prefix_thinking)
        return {**row,'arm':'cached','repeat':0,'prediction':prediction,'correct':prediction.strip()==row['expected'],
                'seconds':time.perf_counter()-begin,'cached_tokens':len(prefix),'processed_prompt_tokens':len(tokens)-len(prefix),
                'output_tokens':last.generation_tokens,'finish_reason':last.finish_reason,'raw_response':raw,'thinking':thinking,
                'thinking_enabled':True,'generation_budget':config['max_tokens'],'peak_memory_gb':last.peak_memory,
                'execution_sha256':fingerprint}
    warmup=infer(jobs[0][0])['seconds'];finished=len(done)
    with path.open('a') as output:
        for row,_,_ in pending:
            if time.perf_counter()-started>=seconds:break
            output.write(json.dumps(infer(row))+'\n');output.flush();finished+=1
            print(f'compact/cached: {finished}/{CASES}',flush=True)
    save(folder/f'setup-{time.time_ns()}.json',{'load_seconds':load_seconds,'cache_build_seconds':cache_seconds,
         'warmup_seconds':warmup,'cache_prefix_tokens':len(prefix),'peak_memory_gb':mx.get_peak_memory()/1e9,
         'session_seconds':time.perf_counter()-started,'completed_before':len(done),'completed_after':finished})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'results/policy-8b-calibration-001')
    parser.add_argument('--output',type=Path,default=ROOT/'results/policy-compact-001')
    parser.add_argument('--action',choices=('prepare','pilot'),default='prepare')
    parser.add_argument('--worker-seconds',type=float,help=argparse.SUPPRESS)
    args=parser.parse_args();run=args.output.resolve();source=args.source.resolve()
    manifest=prepare(source,run)
    if args.worker_seconds is not None:
        if not 0<args.worker_seconds<=BUDGET-15:parser.error('Invalid internal worker budget')
        worker(run,args.worker_seconds);return
    if args.action=='prepare':
        print(f'Compact-policy pilot prepared: {run}. No GPU run.')
        print(json.dumps({'policy':manifest['policy_audit'],'tokens':manifest['tokenizer_audit']},indent=2));return
    if manifest.get('status')=='running':
        raise ValueError('Pilot is marked running; inspect the previous process before starting another session')
    before=report(source,run)
    if before['completed']==CASES:print(json.dumps(before,indent=2));return
    remaining=BUDGET-sum(session['seconds'] for session in manifest['sessions'])
    if remaining<=15:raise ValueError('Cumulative four-minute pilot budget exhausted; stop and inspect partial results')
    print(f'Compact policy, base model, {CASES} tickets, {remaining:.0f}-second remaining hard limit. No training.',flush=True)
    started=time.perf_counter();manifest['status']='running';save(run/'manifest.json',manifest)
    failure=None
    try:
        run_logged([sys.executable,str(Path(__file__).resolve()),'--source',str(source),'--output',str(run),
                    '--worker-seconds',str(remaining-15)],ROOT,run/f'pilot-{time.time_ns()}.log',remaining)
    except subprocess.TimeoutExpired:
        print('Pilot time limit reached. Partial predictions preserved; no automatic continuation.')
    except BaseException as exc:
        failure=repr(exc);raise
    finally:
        manifest['sessions'].append({'seconds':time.perf_counter()-started})
        result=report(source,run);save(run/'summary.json',result)
        manifest['status']='failed' if failure else ('review' if result['status']=='complete' else 'incomplete')
        if failure:manifest['error']=failure
        save(run/'manifest.json',manifest);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
