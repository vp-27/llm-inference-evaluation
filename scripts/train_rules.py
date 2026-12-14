#!/usr/bin/env python3
"""One staged rationale-supervision revision, using the existing model and adapter."""
import argparse
from datetime import datetime,timezone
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
from scripts.diagnose_adapter import sha,predictions
from study.teaching import example
from study.answers import extract_answer
from study.runtime import evaluation_plan,completed_rows
from study.economics import gate

STAGES={'train-pilot':{'steps':50,'seconds':240,'adapter':'adapter-pilot'},
        'train':{'steps':150,'seconds':600,'adapter':'adapter'}}
EVALUATION_SECONDS=300


def config(run,checkpoint,stage,initial):
    return {'model':checkpoint,'train':True,'test':False,'fine_tune_type':'lora','data':str(run/'data'),
            'seed':17,'num_layers':4,'batch_size':2,'iters':STAGES[stage]['steps'],'learning_rate':1e-4,
            'val_batches':6,'steps_per_report':10,'steps_per_eval':1000,'save_every':25,
            'max_seq_length':256,'mask_prompt':True,'adapter_path':str(run/STAGES[stage]['adapter']),
            'resume_adapter_file':str(initial),'lora_parameters':{'rank':8,'dropout':0.0,'scale':20.0}}


def verify_inputs(source,run):
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['source_run']!=str(source):raise ValueError('Source run changed')
    for name,digest in manifest['source_evidence_sha256'].items():
        if sha(source/name)!=digest:raise ValueError(f'Source evidence changed: {name}')
    for name,digest in manifest['data_sha256'].items():
        if sha(run/'data'/name)!=digest:raise ValueError(f'Prepared data changed: {name}')
    for name,digest in manifest['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Implementation changed: {name}; preserve this run separately')
    for name,version in manifest['environment'].items():
        if importlib.metadata.version(name)!=version:raise ValueError(f'Package version changed: {name}')
    for stage,digest in manifest['config_sha256'].items():
        if sha(run/f'{stage}-config.json')!=digest:raise ValueError(f'Training config changed: {stage}')
    return manifest


def prepare(source,run):
    if run.exists():return verify_inputs(source,run)
    original=json.loads((source/'manifest.json').read_text())
    if original['status']!='stopped_adapter_quality':raise ValueError('Expected completed label-only calibration')
    for name in ('train.json','validation.json'):
        if sha(source/'data'/name)!=original['data_sha256'][name]:raise ValueError('Source data changed')
    # Validate the existing baselines, without re-querying them or reading test inputs.
    predictions(source,'train','lora');predictions(source,'validation','lora');predictions(source,'validation','base')
    splits={split:json.loads((source/'data'/f'{split}.json').read_text()) for split in ('train','validation')}
    supervised={split:[example(row) for row in rows] for split,rows in splits.items()}
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(original['checkpoint'],local_files_only=True)
    lengths=[];outputs=[]
    for items in supervised.values():
        for item in items:
            ms=item['messages']
            tokens=tokenizer.apply_chat_template(ms,tokenize=True,return_dict=False)
            prefix=tokenizer.apply_chat_template(ms[:-1],tokenize=True,return_dict=False,
                                                 add_generation_prompt=True,enable_thinking=True)
            target=tokenizer.decode(tokens[len(prefix):])
            # Require actual reasoning supervision in the pinned tokenizer, not a dropped JSON field.
            expected=ms[-1]['content'];reason=ms[-1]['reasoning_content']
            final,reasoning=extract_answer(target.split('<|im_end|>')[0],True)
            if tokens[:len(prefix)]!=prefix or final!=expected or reasoning!=reason:
                raise ValueError('Rationale target or generation-prefix mismatch')
            lengths.append(len(tokens));outputs.append(len(tokens)-len(prefix))
    if max(lengths)>256 or max(outputs)>128:raise ValueError('Fixed token budget would truncate examples')
    run.mkdir(parents=True);(run/'data').mkdir()
    for split in splits:
        (run/'data'/f'{split}.json').write_bytes((source/'data'/f'{split}.json').read_bytes())
        filename='train.jsonl' if split=='train' else 'valid.jsonl'
        (run/'data'/filename).write_text(''.join(json.dumps(item)+'\n' for item in supervised[split]))
    provenance=[source/'manifest.json',source/'train/lora.jsonl',source/'validation/lora.jsonl',
                source/'validation/base.jsonl',source/'adapter/adapters.safetensors',source/'adapter/adapter_config.json',
                source/'data/train.json',source/'data/validation.json']
    manifest={'status':'prepared','created_utc':datetime.now(timezone.utc).isoformat(),
              'question':original['question'],'purpose':'One bounded warm-start revision with short oracle-generated rule explanations',
              'source_run':str(source),'source_evidence_sha256':{str(p.relative_to(source)):sha(p) for p in provenance},
              'model':original['model'],'resolved_revision':original['resolved_revision'],'checkpoint':original['checkpoint'],
              'environment':original['environment'],'training_seed':17,'data_seed':original['data_seed'],
              'arm_config':{'lora':{'thinking':True,'max_tokens':128}},
              'training_recipe':'50 updates from original adapter, then 150 from fixed step-50 weights; fresh Adam and seed 17 at each stage; not exact optimizer resume',
              'stage_plan':STAGES,'evaluation_seconds':EVALUATION_SECONDS,
              'original_training_seconds':original['training_process_seconds'],
              'tokenizer_audit':{'checked_examples':len(lengths),'longest_sequence':max(lengths),
                                  'longest_supervised_output':max(outputs),'reasoning_targets_verified':True},
              'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in
                              [Path(__file__).resolve(),ROOT/'scripts/run_study.py',ROOT/'scripts/diagnose_adapter.py',
                               *sorted((ROOT/'study').glob('*.py'))]},
              'data_sha256':{p.name:sha(p) for p in (run/'data').iterdir()},'stages':{}}
    configs={'train-pilot':config(run,original['checkpoint'],'train-pilot',source/'adapter/adapters.safetensors'),
             'train':config(run,original['checkpoint'],'train',run/'adapter-pilot/0000050_adapters.safetensors')}
    for stage,cfg in configs.items():save(run/f'{stage}-config.json',cfg)
    manifest['config_sha256']={stage:sha(run/f'{stage}-config.json') for stage in configs}
    save(run/'manifest.json',manifest)
    return verify_inputs(source,run)


def verify_checkpoint(run,manifest,stage):
    record=manifest['stages'].get(stage,{})
    if record.get('status')!='complete':raise ValueError(f'{stage} has not completed; inspect its log before continuing')
    folder=run/STAGES[stage]['adapter']
    for name,digest in record['checkpoint_sha256'].items():
        if sha(folder/name)!=digest:raise ValueError(f'Saved {stage} checkpoint changed: {name}')


def train_stage(run,manifest,stage):
    record=manifest['stages'].get(stage)
    if record is not None:
        verify_checkpoint(run,manifest,stage)
        print(f'{stage} already complete; no model loaded.');return
    if stage=='train':
        verify_checkpoint(run,manifest,'train-pilot')
        projected=3*manifest['stages']['train-pilot']['seconds']+30
        if projected>600:raise ValueError(f'Pilot projects {projected:.0f}s for the next stage, above its 600s budget; stop for review')
    plan=STAGES[stage];started=time.perf_counter()
    manifest['stages'][stage]={'status':'running'};manifest['status']=stage
    save(run/'manifest.json',manifest)
    print(f'{stage}: {plan["steps"]} updates, {plan["seconds"]}-second hard limit. '
          'Weights saved every 25 steps. Stops before answer evaluation.',flush=True)
    try:
        run_logged([sys.executable,'-m','mlx_lm','lora','--config',str(run/f'{stage}-config.json')],
                   ROOT,run/f'{stage}.log',plan['seconds'])
        folder=run/plan['adapter'];final=f'{plan["steps"]:07d}_adapters.safetensors'
        if sha(folder/final)!=sha(folder/'adapters.safetensors'):raise ValueError('Final checkpoint mismatch')
        record={'status':'complete','checkpoint_sha256':{name:sha(folder/name) for name in
                (final,'adapters.safetensors','adapter_config.json')}}
        manifest['status']='review_'+stage
    except subprocess.TimeoutExpired:
        record={'status':'budget_exhausted'};manifest['status']='stopped_training_budget'
        print('Training budget reached. Partial weights preserved; no automatic restart, continuation or evaluation.')
    except BaseException:
        record={'status':'interrupted'};manifest['status']='stopped_training_error';raise
    finally:
        record['seconds']=time.perf_counter()-started
        manifest['stages'][stage]=record;save(run/'manifest.json',manifest)
    print(json.dumps(record,indent=2))


def saved_evaluation(run,split,limit=None):
    _,_,jobs,fingerprint=evaluation_plan(run,split,'lora',1,limit)
    return list(completed_rows(run/split/'lora.jsonl',jobs,fingerprint,resume=True).values())


def summary(source,run,manifest):
    train=saved_evaluation(run,'train',48);rows=saved_evaluation(run,'validation')
    ids={r['id'] for r in rows}
    base=[r for r in predictions(source,'validation','base') if r['id'] in ids]
    old=[r for r in predictions(source,'validation','lora') if r['id'] in ids]
    baseline={r['id']:r for r in old}
    result={'status':'validation_complete' if len(rows)==96 else 'evaluation_incomplete',
            'training_probe':{'completed':len(train),'target':48,'correct':sum(r['correct'] for r in train)},
            'validation':{'completed':len(rows),'target':96,'correct':sum(r['correct'] for r in rows),
                          'old_adapter_correct_same_cases':sum(r['correct'] for r in old),
                          'newly_correct':sum(r['correct'] and not baseline[r['id']]['correct'] for r in rows),
                          'regressed':sum(not r['correct'] and baseline[r['id']]['correct'] for r in rows)},
            'validation_gate':gate(base+rows) if len(rows)==96 else None,
            'revision_training_seconds':sum(r['seconds'] for r in manifest['stages'].values()),
            'original_training_seconds':manifest['original_training_seconds'],
            'decision':'Development evidence only. Stop for review; no test queries, economic claim or automatic tuning.'}
    result['total_adapter_training_seconds']=result['original_training_seconds']+result['revision_training_seconds']
    for name,items in (('training_probe',train),('validation',rows)):
        result[name]['nonempty_reasoning']=sum(bool(r['thinking'].strip()) for r in items)
        result[name]['length_stops']=sum(r['finish_reason']=='length' for r in items)
        result[name]['invalid_outputs']=sum(r['prediction'].strip() not in ('SEC','INC','BIL','SHP','TEC','CAR') for r in items)
        result[name]['mean_seconds']=statistics.mean(r['seconds'] for r in items) if items else None
        result[name]['mean_output_tokens']=statistics.mean(r['output_tokens'] for r in items) if items else None
    return result


def evaluate(source,run,manifest):
    verify_checkpoint(run,manifest,'train')
    started=time.perf_counter();manifest['status']='evaluating';save(run/'manifest.json',manifest)
    try:
        for split,limit in (('train',48),('validation',96)):
            if len(saved_evaluation(run,split,limit))==limit:continue
            remaining=EVALUATION_SECONDS-(time.perf_counter()-started)
            if remaining<=15:break
            run_logged([sys.executable,'-m','study.runtime','--run',str(run),'--split',split,'--phase','lora',
                        '--case-limit',str(limit),'--seconds',str(remaining-15),'--resume'],
                       ROOT,run/f'evaluate-{split}-{time.time_ns()}.log',remaining)
    except subprocess.TimeoutExpired:
        print('Five-minute evaluation budget reached; completed predictions preserved. No automatic continuation.')
    finally:
        report=summary(source,run,manifest);save(run/'summary.json',report)
        manifest['status']=report['status']
        manifest.setdefault('evaluation_sessions',[]).append({'seconds':time.perf_counter()-started})
        save(run/'manifest.json',manifest);print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'results/policy-8b-calibration-001')
    parser.add_argument('--output',type=Path,default=ROOT/'results/policy-8b-rule-training-001')
    parser.add_argument('--action',choices=('prepare','train-pilot','train','evaluate'),default='prepare')
    args=parser.parse_args();source=args.source.resolve();run=args.output.resolve()
    manifest=prepare(source,run)
    if args.action=='prepare':
        print(f'Rule-supervision data and fixed staged plan prepared: {run}. No GPU run.')
        print(json.dumps(manifest['tokenizer_audit'],indent=2))
    elif args.action in STAGES:train_stage(run,manifest,args.action)
    else:evaluate(source,run,manifest)


if __name__=='__main__':main()
