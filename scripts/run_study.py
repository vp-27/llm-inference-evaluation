#!/usr/bin/env python3
"""Run the fixed support-policy study; stop if validation quality is inadequate."""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
import threading
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from study.task import prepare,messages,POLICY
from study.economics import gate,costs,quality

MODEL='mlx-community/Qwen3-1.7B-4bit'
REVISION='3b1b1768f8f8cf8351c712464f906e86c2b8269e'
PROFILES={
    'legacy':{'model':MODEL,'revision':REVISION,'deadline':1800,'stage_timeout':600,'calibration_only':False,
              'arms':{arm:{'thinking':False,'max_tokens':16} for arm in ('context','cached','lora')}},
    '8b-thinking':{'model':'mlx-community/Qwen3-8B-4bit','revision':'main','deadline':5400,
                   'stage_timeout':3600,'calibration_only':True,
                   'arms':{'context':{'thinking':True,'max_tokens':2048},
                           'cached':{'thinking':True,'max_tokens':2048},
                           'lora':{'thinking':False,'max_tokens':16}}}}


def run_logged(command,cwd,log,timeout):
    """Stream useful progress while preserving logs and enforcing a hard timeout."""
    expired=threading.Event()
    with log.open('w') as output:
        with subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1) as process:
            def kill():
                expired.set();process.kill()
            timer=threading.Timer(timeout,kill);timer.start()
            try:
                for line in process.stdout:
                    output.write(line);output.flush();print(line,end='',flush=True)
                code=process.wait()
                if expired.is_set():raise subprocess.TimeoutExpired(command,timeout)
                if code:raise subprocess.CalledProcessError(code,command)
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=3)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                raise
            finally:timer.cancel()


def save(path,obj): path.write_text(json.dumps(obj,indent=2)+'\n')

def read_rows(run,split):
    return [json.loads(line) for phase in ('base','lora') if (run/split/f'{phase}.jsonl').exists()
            for line in (run/split/f'{phase}.jsonl').read_text().splitlines()]


def audit(data,checkpoint):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    splits={split:json.loads((data/f'{split}.json').read_text()) for split in ('train','validation','test')}
    prefix=tokenizer.apply_chat_template(messages(splits['train'][0]['ticket'],True)[:1],tokenize=True,return_dict=False,add_generation_prompt=False)
    for rows in splits.values():
        for row in rows:
            for thinking in (False,True):
                full=tokenizer.apply_chat_template(messages(row['ticket'],True),tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=thinking)
                if full[:len(prefix)]!=prefix: raise ValueError('Shared cache prefix is not exact')
    lengths=[]
    for line in (data/'train.jsonl').read_text().splitlines():
        lengths.append(len(tokenizer.apply_chat_template(json.loads(line)['messages'],tokenize=True,return_dict=False)))
    if max(lengths)>256: raise ValueError('Training sequence would be truncated')
    return {'policy_prefix_tokens':len(prefix),'longest_training_sequence':max(lengths),
            'checked_prompt_prefixes':2*sum(map(len,splits.values()))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/policy-study-001')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--allow-long-run',action='store_true',help='Explicitly reproduce the historical all-in-one 8B calibration, which took 34 minutes')
    parser.add_argument('--profile',choices=PROFILES,default='legacy',help='8b-thinking downloads the MLX model and runs calibration only; legacy reproduces the original 1.7B pilot')
    parser.add_argument('--screen-ollama',metavar='MODEL',help='Validation-only capability check of an installed model; no training or cost comparison')
    parser.add_argument('--thinking',action='store_true',help='Enable thinking for the Qwen3 8B validation follow-up, with a fixed 2048-token generation budget')
    parser.add_argument('--endpoint',default='http://127.0.0.1:11434',help='Ollama endpoint, used only by --screen-ollama')
    args=parser.parse_args()
    if args.thinking and args.screen_ollama!='qwen3:8b':
        parser.error('--thinking is only supported for this fixed --screen-ollama qwen3:8b follow-up')
    if args.profile=='8b-thinking' and args.screen_ollama:parser.error('Choose an MLX profile or an Ollama screen')
    if args.profile=='8b-thinking' and not (args.prepare_only or args.allow_long_run):
        parser.error('The historical all-in-one run requires --allow-long-run. Use scripts/diagnose_adapter.py for the bounded next diagnostic.')
    if args.profile=='8b-thinking' and args.output==ROOT/'results/policy-study-001':
        args.output=ROOT/'results/policy-8b-calibration-001'
    profile=PROFILES[args.profile]
    run=args.output.resolve(); run.mkdir(parents=True,exist_ok=False)
    manifest={'status':'preparing','created_utc':datetime.now(timezone.utc).isoformat(),
              'question':'When can LoRA replace reusable policy context at comparable quality and recover its upfront wall-time cost?',
              'model':profile['model'],'revision':profile['revision'],'training_seed':17,'data_seed':20261028,
              'profile':args.profile,'arm_config':profile['arms'],
              'scope':'templated synthetic customer messages with known latent fields; balanced labels; one policy and model; local sequential warm serving',
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [Path(__file__).resolve(),*sorted((ROOT/'study').glob('*.py'))]},
              'deadline_seconds':profile['deadline'],'calibration_only':profile['calibration_only']}
    save(run/'manifest.json',manifest)
    deadline=time.monotonic()+profile['deadline']
    def execute(command,log,timeout=None):
        remaining=deadline-time.monotonic()
        if remaining<=0: raise TimeoutError('Fixed execution budget exhausted')
        started=time.perf_counter()
        try:
            run_logged(command,ROOT,log,min(timeout or profile['stage_timeout'],remaining))
        finally:
            manifest.setdefault('stage_process_seconds',{})[log.stem]=time.perf_counter()-started
            save(run/'manifest.json',manifest)
    def evaluate(split,phase,repeats=1):
        print(f'Evaluating {split}: {phase}...',flush=True)
        execute([sys.executable,'-m','study.runtime','--run',str(run),'--split',split,'--phase',phase,'--repeats',str(repeats)],
                run/f'{split}-{phase}.log')
    try:
        if args.screen_ollama:
            from study.screen import screen
            if args.prepare_only:raise ValueError('Choose either prepare-only or screen-ollama')
            manifest.update(status='screening',model=args.screen_ollama,
                            scope='Ollama validation-only capability check; not an MLX cost study',revision=None)
            save(run/'manifest.json',manifest)
            baseline=ROOT/'results/policy-screen-8b-001' if args.thinking else None
            manifest.update(thinking=args.thinking,generation_budget=2048 if args.thinking else 16,
                            baseline_run=str(baseline) if baseline else None)
            save(run/'manifest.json',manifest)
            report=screen(run,args.screen_ollama,args.endpoint,deadline,thinking=args.thinking,baseline=baseline)
            manifest['status']='screen_complete'
            manifest['passes_quality_floor']=report['passes_quality_floor']
            return
        from huggingface_hub import snapshot_download
        print(f"Resolving {profile['model']} (8B MLX files are a separate download from Ollama)...",flush=True)
        setup_started=time.perf_counter()
        manifest['checkpoint']=snapshot_download(profile['model'],revision=profile['revision'],local_files_only=args.profile=='legacy')
        manifest['resolved_revision']=Path(manifest['checkpoint']).name
        manifest['checkpoint_setup_seconds']=time.perf_counter()-setup_started
        prepare(run/'data')
        manifest['data_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (run/'data').iterdir()}
        manifest['environment']={name:importlib.metadata.version(name) for name in ('mlx','mlx-lm','transformers')}
        (run/'environment.txt').write_text(subprocess.run([sys.executable,'-m','pip','freeze'],
            check=True,capture_output=True,text=True).stdout)
        manifest['tokenizer_audit']=audit(run/'data',manifest['checkpoint'])
        cfg={'model':manifest['checkpoint'],'train':True,'fine_tune_type':'lora','data':str(run/'data'),
             'seed':17,'num_layers':4,'batch_size':2,'iters':500,'learning_rate':1e-4,
             'val_batches':-1,'steps_per_report':25,'steps_per_eval':100,'save_every':100,
             'max_seq_length':256,'mask_prompt':True,'adapter_path':str(run/'adapter'),
             'lora_parameters':{'rank':8,'dropout':0.0,'scale':20.0}}
        save(run/'train-config.json',cfg)
        if args.prepare_only:
            manifest['status']='prepared'
            print(f'Data and tokenizer checks complete: {run}. No model run.')
            return
        # Model download and CPU preparation are recorded separately from compute budget.
        deadline=time.monotonic()+profile['deadline']
        manifest['status']='validation_context'; save(run/'manifest.json',manifest)
        evaluate('validation','base')
        baseline=read_rows(run,'validation')
        baseline_scores=gate(baseline)['accuracy']
        if min(baseline_scores['context'],baseline_scores['cached'])<.90:
            manifest['status']='stopped_context_quality'
            save(run/'summary.json',{'validation':gate(baseline),'decision':'Context baseline below fixed 90% threshold. No training or test evaluation.'})
            print('Stopped: context validation below quality floor. Results saved; no automatic tuning.')
            return
        manifest['status']='training'; save(run/'manifest.json',manifest)
        print('Training one fixed 500-step adapter...',flush=True)
        started=time.perf_counter()
        execute([sys.executable,'-m','mlx_lm.lora','--config',str(run/'train-config.json')],run/'training.log',timeout=1200 if args.profile=='8b-thinking' else 600)
        manifest['training_process_seconds']=time.perf_counter()-started
        manifest['status']='validation_adapter'; save(run/'manifest.json',manifest)
        if profile['calibration_only']:
            evaluate('train','lora')
            manifest['training_exact_accuracy']=quality(read_rows(run,'train'))
        evaluate('validation','lora')
        validation=gate(read_rows(run,'validation'))
        save(run/'validation-summary.json',validation)
        if not validation['passes']:
            manifest['status']='stopped_adapter_quality'
            save(run/'summary.json',{'validation':validation,'decision':'Adapter validation failed comparable-quality screen. Test remains unqueried; no break-even claim.'})
            print('Stopped: adapter validation did not meet the fixed quality screen. No automatic tuning.')
            return
        if profile['calibration_only']:
            manifest['status']='calibrated'
            save(run/'summary.json',{'validation':validation,'training_exact_accuracy':manifest['training_exact_accuracy'],
                 'training_process_seconds':manifest['training_process_seconds'],
                 'decision':'Calibration passed. Test predictions remain unqueried; review quality and timing before a separate benchmark.'})
            print(f'Calibration passed. Review {run / "summary.json"}. Test set remains unqueried.')
            return
        manifest['status']='test'; save(run/'manifest.json',manifest)
        evaluate('test','base',3); evaluate('test','lora',3)
        cache=json.loads((run/'test/base-setup.json').read_text())['cache_build_seconds']
        report=costs(read_rows(run,'test'),manifest['training_process_seconds'],cache)
        report['validation']=validation
        save(run/'summary.json',report)
        manifest['status']='complete'
        print(f'Study complete. See {run / "summary.json"}')
    except BaseException as exc:
        manifest.update(failed_stage=manifest['status'],status='failed',error=repr(exc))
        print(f'Study stopped; inspect logs in {run}',file=sys.stderr)
        raise
    finally: save(run/'manifest.json',manifest)

if __name__=='__main__': main()
