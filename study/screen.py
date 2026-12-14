"""A validation-only capability screen through an existing Ollama model."""
import json
import time
import urllib.request
from .task import LABELS,messages,prepare


def request(endpoint,path,payload=None,timeout=120):
    data=json.dumps(payload).encode() if payload is not None else None
    req=urllib.request.Request(endpoint.rstrip('/')+path,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)


def screen(output,model,endpoint,deadline,thinking=False,baseline=None):
    # Generation writes a reserved test file, but this path never reads or queries it.
    rows=prepare(output/'data')['validation']
    tags=request(endpoint,'/api/tags')
    installed=next((r for r in tags['models'] if r.get('name')==model or r.get('model')==model),None)
    if installed is None:raise ValueError(f'{model} is not installed; this screen never pulls models')
    budget=2048 if thinking else 16
    previous=None
    if baseline is not None:
        previous_metadata=json.loads((baseline/'screen-metadata.json').read_text())
        if installed['digest']!=previous_metadata['model']['digest']:
            raise ValueError('Model digest differs from the original screen; comparison stopped')
        if (output/'data/validation.json').read_bytes()!=(baseline/'data/validation.json').read_bytes():
            raise ValueError('Validation tickets differ from the original screen')
        previous={r['id']:r for r in map(json.loads,(baseline/'predictions.jsonl').read_text().splitlines())}
    support=None
    if thinking:
        support=request(endpoint,'/api/show',{'model':model}).get('thinking')
        if support is not None and True not in support.get('values',[]):
            raise ValueError('Model does not advertise boolean thinking support')
    metadata={'model':installed,'ollama_version':request(endpoint,'/api/version'),
              'scope':'validation capability only; different runtime/quantization from MLX; not a cost comparison',
              'quality_floor':.90,'n':len(rows),'max_generation_tokens':budget,'think':thinking,'temperature':0,
              'thinking_support':support,'baseline_run':str(baseline) if baseline else None,
              'budget_note':'Single total generation budget for thinking plus answer; no retries or budget escalation'}
    (output/'screen-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    results=[]
    with (output/'predictions.jsonl').open('x') as out:
        for i,row in enumerate(rows,1):
            if time.monotonic()>=deadline:raise TimeoutError('Screen execution budget exhausted')
            started=time.perf_counter()
            response=request(endpoint,'/api/chat',{'model':model,'messages':messages(row['ticket'],context=True),
                    'stream':False,'think':thinking,'options':{'temperature':0,'num_predict':budget,'seed':17}},
                    timeout=min(120,max(.1,deadline-time.monotonic())))
            prediction=response.get('message',{}).get('content','')
            record={**row,'prediction':prediction,'correct':prediction.strip()==row['expected'],
                    'seconds':time.perf_counter()-started,'output_tokens':response.get('eval_count'),
                    'done_reason':response.get('done_reason'),
                    'thinking':response.get('message',{}).get('thinking',''),
                    'ollama_timings_ns':{key:response.get(key) for key in
                        ('total_duration','load_duration','prompt_eval_duration','eval_duration')},
                    'prompt_tokens':response.get('prompt_eval_count')}
            out.write(json.dumps(record)+'\n');out.flush();results.append(record)
            if thinking or i%16==0:print(f'Capability screen: {i}/{len(rows)}',flush=True)
    accuracy=sum(r['correct'] for r in results)/len(results)
    report={'accuracy':accuracy,'correct':sum(r['correct'] for r in results),'n':len(results),
            'passes_quality_floor':accuracy>=.90,'invalid_outputs':sum(r['prediction'].strip() not in LABELS for r in results),
            'length_stops':sum(r['done_reason']=='length' for r in results),
            'empty_final_answers':sum(not r['prediction'].strip() for r in results),
            'requests_with_thinking':sum(bool(r['thinking']) for r in results),
            'total_request_seconds':sum(r['seconds'] for r in results),
            'reported_generated_tokens':sum(r['output_tokens'] or 0 for r in results),
            'correct_by_queue':{label:sum(r['correct'] for r in results if r['expected']==label) for label in LABELS},
            'decision':'Candidate for a separate same-runtime MLX study; no training or test data was queried.' if accuracy>=.90
                       else 'Available stronger model also failed this validation screen; no automatic prompt/model search.',
            'scope':metadata['scope']}
    if previous is not None:
        if set(previous)!={r['id'] for r in results}:raise ValueError('Baseline request IDs are not paired')
        report['paired_comparison']={'baseline_run':str(baseline),
            'baseline_correct':sum(r['correct'] for r in previous.values()),
            'newly_correct':sum(r['correct'] and not previous[r['id']]['correct'] for r in results),
            'newly_incorrect':sum(not r['correct'] and previous[r['id']]['correct'] for r in results),
            'scope':'Thinking-enabled serving mode plus a larger generation budget; not an isolated budget or thinking effect'}
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"Screen finished: {report['correct']}/{report['n']} correct. See {output/'summary.json'}")
    return report
