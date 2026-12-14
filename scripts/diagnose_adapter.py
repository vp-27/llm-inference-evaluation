#!/usr/bin/env python3
"""Inspect saved evidence on CPU; explicitly opt into a bounded adapter-thinking probe."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_study import run_logged,save
from study.task import LABELS,route
from study.runtime import evaluation_plan,completed_rows
from study.economics import gate


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def predictions(source,split,phase):
    gold={r['id']:r for r in json.loads((source/'data'/f'{split}.json').read_text())}
    rows=[json.loads(line) for line in (source/split/f'{phase}.jsonl').read_text().splitlines()]
    keys=set()
    for row in rows:
        key=(row['id'],row['arm'],row['repeat'])
        target=gold.get(row['id'])
        if (key in keys or target is None or row['ticket']!=target['ticket'] or
                row['expected']!=route(row['ticket']) or row['expected']!=target['expected'] or
                row['correct']!=(row['prediction'].strip()==row['expected'])):
            raise ValueError('Invalid saved source evidence')
        keys.add(key)
    arms=('lora',) if phase=='lora' else ('context','cached')
    if keys!={(case,arm,0) for case in gold for arm in arms}:
        raise ValueError('Source evidence is not complete and singly repeated')
    return rows


def offline_report(source):
    result={}
    for split in ('train','validation'):
        rows=predictions(source,split,'lora')
        result[split]={'correct':sum(r['correct'] for r in rows),'total':len(rows),
            'by_issue':{issue:{'correct':sum(r['correct'] for r in rows if r['ticket']['issue']==issue),
                               'total':sum(r['ticket']['issue']==issue for r in rows)}
                        for issue in sorted({r['ticket']['issue'] for r in rows})},
            'confusions':dict(Counter(f'{r["expected"]}->{r["prediction"]}' for r in rows if not r['correct'])),
            'errors':[{'ticket':r['ticket'],'expected':r['expected'],'prediction':r['prediction']}
                      for r in rows if not r['correct']]}
    return result


def prepare_probe(source,run):
    """Copy only validation inputs; reference and hash the existing frozen adapter."""
    original=json.loads((source/'manifest.json').read_text())
    if original['status']!='stopped_adapter_quality':raise ValueError('Expected the completed failed-quality calibration')
    for name in ('train.json','validation.json','train.jsonl'):
        if sha(source/'data'/name)!=original['data_sha256'][name]:raise ValueError('Source data changed')
    for name,version in original['environment'].items():
        if importlib.metadata.version(name)!=version:raise ValueError(f'Runtime version changed: {name}')
    report=offline_report(source)
    predictions(source,'validation','base')
    # Verify format alignment using tokenizer operations only, never model execution.
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(original['checkpoint'],local_files_only=True)
    training_lines=(source/'data/train.jsonl').read_text().splitlines()
    for line in training_lines:
        messages=json.loads(line)['messages']
        full=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False)
        prefix=tokenizer.apply_chat_template(messages[:-1],tokenize=True,return_dict=False,
                                             add_generation_prompt=True,enable_thinking=False)
        if full[:len(prefix)]!=prefix:raise ValueError('Training/inference prefix mismatch')
    report['training_format']={'checked_examples':len(training_lines),'nonthinking_inference_prefix_matches_training':True}
    provenance={str(p.relative_to(source)):sha(p) for p in
                [source/'manifest.json',source/'train/lora.jsonl',source/'validation/lora.jsonl',
                 source/'validation/base.jsonl',source/'adapter/adapters.safetensors',
                 source/'adapter/adapter_config.json',source/'data/validation.json']}
    manifest={**original,'status':'prepared','source_run':str(source),'source_evidence_sha256':provenance,
              'adapter_path':str(source/'adapter'),'arm_config':{'lora':{'thinking':True,'max_tokens':2048}},
              'purpose':'Development diagnostic: saved LoRA with reasoning enabled; no retraining, test queries or break-even claim',
              'pilot_cases':24,'pilot_limit_seconds':240,'validation_limit_seconds':600,
              'promotion_rule':'All 24 pilot cases complete; more newly correct than regressed; no length stops; mean request time below saved cached baseline on those same cases'}
    # Keep original preparation metadata under source_run; do not misattribute old stage timings.
    for key in ('stage_process_seconds','training_exact_accuracy','source_sha256','created_utc'):
        manifest.pop(key,None)
    if run.exists():
        saved=json.loads((run/'manifest.json').read_text())
        for key in ('source_run','source_evidence_sha256','checkpoint','arm_config','environment'):
            if saved[key]!=manifest[key]:raise ValueError('Probe inputs changed; keep evidence in separate directories')
        if sha(run/'data/validation.json')!=original['data_sha256']['validation.json']:
            raise ValueError('Probe data changed')
        return saved
    run.mkdir(parents=True)
    (run/'data').mkdir()
    (run/'data/validation.json').write_bytes((source/'data/validation.json').read_bytes())
    manifest['data_sha256']={'validation.json':sha(run/'data/validation.json')}
    save(run/'manifest.json',manifest)
    save(run/'offline-analysis.json',report)
    return manifest


def probe_summary(source,run):
    _,_,jobs,fingerprint=evaluation_plan(run,'validation','lora',1)
    rows=list(completed_rows(run/'validation/lora.jsonl',jobs,fingerprint,resume=True).values())
    if not rows:return {'completed':0,'pilot_promotes':False,'decision':'No completed probe predictions yet.'}
    ids={r['id'] for r in rows}
    old=[r for r in predictions(source,'validation','lora') if r['id'] in ids]
    base=[r for r in predictions(source,'validation','base') if r['id'] in ids]
    lookup={r['id']:r for r in old}
    fixed=sum(r['correct'] and not lookup[r['id']]['correct'] for r in rows)
    regressed=sum(not r['correct'] and lookup[r['id']]['correct'] for r in rows)
    mean=statistics.mean(r['seconds'] for r in rows)
    cached=statistics.mean(r['seconds'] for r in base if r['arm']=='cached')
    length=sum(r['finish_reason']=='length' for r in rows)
    _,_,pilot_jobs,_=evaluation_plan(run,'validation','lora',1,24)
    pilot_ids={job[0]['id'] for job in pilot_jobs}
    pilot_rows=[r for r in rows if r['id'] in pilot_ids]
    pilot_fixed=sum(r['correct'] and not lookup[r['id']]['correct'] for r in pilot_rows)
    pilot_regressed=sum(not r['correct'] and lookup[r['id']]['correct'] for r in pilot_rows)
    pilot_mean=statistics.mean(r['seconds'] for r in pilot_rows) if pilot_rows else None
    pilot_cached=statistics.mean(r['seconds'] for r in base if r['arm']=='cached' and r['id'] in pilot_ids) if pilot_rows else None
    promotes=(len(pilot_rows)==24 and pilot_fixed>pilot_regressed and
              not any(r['finish_reason']=='length' for r in pilot_rows) and pilot_mean<pilot_cached)
    return {'completed':len(rows),'total_validation_cases':96,
            'correct':sum(r['correct'] for r in rows),'old_adapter_correct_same_cases':sum(r['correct'] for r in old),
            'newly_correct':fixed,'regressed':regressed,'length_stops':length,
            'mean_request_seconds':mean,'saved_cached_mean_seconds_same_cases':cached,
            'mean_generated_tokens':statistics.mean(r['output_tokens'] for r in rows),
            'pilot_promotes':promotes,'pilot':{'completed':len(pilot_rows),'newly_correct':pilot_fixed,
                'regressed':pilot_regressed,'mean_seconds':pilot_mean,'cached_mean_seconds':pilot_cached},
            'by_queue':{label:{'correct':sum(r['correct'] for r in rows if r['expected']==label),
                       'total':sum(r['expected']==label for r in rows)} for label in LABELS},
            'validation_gate':gate(base+rows) if len(rows)==96 else None,
            'decision':'Development evidence only. Review before any further experiment; no test or cost claim.',
            'timing_limit':'Saved baseline and new probe ran in different sessions; these times screen feasibility only.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'results/policy-8b-calibration-001')
    parser.add_argument('--output',type=Path,default=ROOT/'results/policy-8b-thinking-probe-001')
    parser.add_argument('--action',choices=('prepare','pilot','validation'),default='prepare')
    args=parser.parse_args();source=args.source.resolve();run=args.output.resolve()
    manifest=prepare_probe(source,run)
    if args.action=='prepare':
        print(f'Offline analysis and fixed probe prepared in {run}. No GPU run.');return
    if args.action=='validation':
        pilot=probe_summary(source,run)
        if not pilot['pilot_promotes']:raise ValueError('Pilot did not meet the fixed promotion rule; stop and inspect summary.json')
    limit=24 if args.action=='pilot' else 96
    budget=manifest['pilot_limit_seconds'] if args.action=='pilot' else manifest['validation_limit_seconds']
    # Verify any saved rows before the process starts, including an already complete stage.
    _,_,all_jobs,fingerprint=evaluation_plan(run,'validation','lora',1)
    _,_,jobs,_=evaluation_plan(run,'validation','lora',1,limit)
    done=completed_rows(run/'validation/lora.jsonl',all_jobs,fingerprint,resume=True)
    if all((row['id'],arm,repeat) in done for row,arm,repeat in jobs):
        save(run/'summary.json',probe_summary(source,run))
        print('Requested stage already complete; no model loaded.');return
    command=[sys.executable,'-m','study.runtime','--run',str(run),'--split','validation','--phase','lora',
             '--case-limit',str(limit),'--seconds',str(budget-15),'--resume']
    print(f'{args.action}: saved adapter, {limit} target tickets, {budget}-second hard limit; '
          f'{len(done)} predictions already saved. No training or context rerun.',flush=True)
    started=time.perf_counter();manifest['status']='running_'+args.action;save(run/'manifest.json',manifest)
    try:
        run_logged(command,ROOT,run/f'{args.action}-{time.time_ns()}.log',budget)
        manifest['status']='review_'+args.action
    except subprocess.TimeoutExpired:
        manifest['status']='budget_paused'
        print(f'{budget}-second limit reached. Completed predictions are preserved; no automatic continuation.')
    except BaseException:
        manifest['status']='interrupted';raise
    finally:
        manifest.setdefault('sessions',[]).append({'action':args.action,'seconds':time.perf_counter()-started})
        save(run/'manifest.json',manifest)
        summary=probe_summary(source,run);save(run/'summary.json',summary)
        print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
