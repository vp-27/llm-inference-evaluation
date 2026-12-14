import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from contextlib import redirect_stdout

import numpy as np
from scripts import check_compact_policy as runner
from study.runtime import completed_rows
from study.task import generate,LABELS


class CompactPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);self.run=root/'run';self.source=root/'source'
        for folder in (self.run/'data',self.source/'data',self.source/'validation'):
            folder.mkdir(parents=True)
        self.rows=generate()['validation']
        text=json.dumps(self.rows)
        (self.run/'data/validation.json').write_text(text)
        (self.source/'data/validation.json').write_text(text)
        (self.run/'data/compact.txt').write_text(runner.POLICY_FILE.read_text())
        self.manifest={'checkpoint':'fixed-snapshot','resolved_revision':'fixed-sha',
                       'arm_config':{arm:{'thinking':True,'max_tokens':2048} for arm in ('context','cached')},
                       'sessions':[]}
        runner.save(self.run/'manifest.json',self.manifest)
        baseline=[{**row,'arm':arm,'repeat':0,'correct':True,'prediction':row['expected'],
                   'seconds':5.0,'output_tokens':250} for row in self.rows for arm in ('context','cached')]
        (self.source/'validation/base.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in baseline))

    def record(self,job,fp):
        row,arm,repeat=job
        return {**row,'arm':arm,'repeat':repeat,'correct':True,'prediction':row['expected'],
                'seconds':2.0,'output_tokens':100,'finish_reason':'stop','execution_sha256':fp}

    def test_table_is_equivalent_and_detects_changed_boundaries_or_missing_exceptions(self):
        policy=runner.POLICY_FILE.read_text()
        audit=runner.audit_policy(policy)
        self.assertEqual(audit['field_combinations_checked'],3904)
        self.assertTrue(audit['all_match_oracle'])
        with self.assertRaises(ValueError):runner.audit_policy(policy.replace('age_days>30','age_days>31'))
        with self.assertRaises(ValueError):runner.audit_policy(policy.replace('issue=refund & age_days>30 -> CAR\n',''))

    def test_plan_is_one_cached_base_arm_balanced_without_adapters_or_test_inputs(self):
        _,jobs,_=runner.plan(self.run)
        self.assertEqual(len(jobs),24)
        self.assertEqual({arm for _,arm,_ in jobs},{'cached'})
        for label in LABELS:self.assertEqual(sum(row['expected']==label for row,_,_ in jobs),4)
        self.assertFalse((self.run/'adapter').exists())
        self.assertFalse((self.run/'data/test.json').exists())

    def test_policy_change_rejects_reuse_of_predictions(self):
        _,jobs,fp=runner.plan(self.run);folder=self.run/'validation';folder.mkdir()
        path=folder/'compact.jsonl';path.write_text(json.dumps(self.record(jobs[0],fp))+'\n')
        with (self.run/'data/compact.txt').open('a') as output:output.write('\nChanged prompt.\n')
        _,jobs,new_fp=runner.plan(self.run)
        self.assertNotEqual(fp,new_fp)
        with self.assertRaises(ValueError):completed_rows(path,jobs,new_fp,resume=True)

    def test_timeout_uses_up_cumulative_budget_without_automatic_extension(self):
        def timeout(command,cwd,log,seconds):
            self.assertEqual(seconds,240)
            self.assertNotIn('lora',command)
            _,jobs,fp=runner.plan(self.run);folder=self.run/'validation';folder.mkdir()
            (folder/'compact.jsonl').write_text(''.join(json.dumps(self.record(j,fp))+'\n' for j in jobs[:8]))
            raise subprocess.TimeoutExpired(command,seconds)
        with patch.object(runner,'prepare',return_value=self.manifest), \
             patch.object(runner,'run_logged',side_effect=timeout) as execute, \
             patch.object(runner.time,'perf_counter',side_effect=[0,240]), \
             patch.object(sys,'argv',['check_compact_policy.py','--source',str(self.source),'--output',str(self.run),'--action','pilot']), \
             redirect_stdout(io.StringIO()):
            runner.main()
            with self.assertRaises(ValueError):runner.main()
            self.assertEqual(execute.call_count,1)
        report=json.loads((self.run/'summary.json').read_text())
        self.assertEqual(report['completed'],8)
        self.assertEqual(report['status'],'incomplete')

    def test_worker_uses_compact_prompt_unadapted_model_and_immutable_real_cache_path(self):
        policy=(self.run/'data/compact.txt').read_text()
        by_id={row['id']:index for index,row in enumerate(self.rows)}
        class Tokenizer:
            def apply_chat_template(inner,messages,**kwargs):
                self.assertEqual(messages[0]['content'],policy)
                return [10,11] if len(messages)==1 else [10,11,1000+by_id[messages[1]['content']]]
            def rfind_think_start(inner,tokens):return -1
            def rfind_think_end(inner,tokens):return -1
        class Model:
            def parameters(inner):return []
            def __call__(inner,tokens,cache):
                cache[0].offset+=len(tokens[0])
        cache=[SimpleNamespace(offset=0,state=[])]
        generated=[]
        def stream(model,tokenizer,tokens,**kwargs):
            self.assertEqual(kwargs['prompt_cache'][0].offset,2)
            self.assertEqual(kwargs['max_tokens'],2048)
            kwargs['prompt_cache'][0].offset+=1
            row=self.rows[tokens[0]-1000];generated.append(row['id'])
            yield SimpleNamespace(text='<think>SEC</think>\n'+row['expected'],generation_tokens=20,
                                  finish_reason='stop',peak_memory=5.0)
        load=Mock(return_value=(Model(),Tokenizer()))
        mx=SimpleNamespace(array=np.array,eval=lambda *args:None,synchronize=lambda:None,get_peak_memory=lambda:5e9)
        modules={'mlx':SimpleNamespace(core=mx),'mlx.core':mx,
                 'mlx_lm':SimpleNamespace(load=load,stream_generate=stream),
                 'mlx_lm.models.cache':SimpleNamespace(make_prompt_cache=lambda model:cache),
                 'mlx_lm.sample_utils':SimpleNamespace(make_sampler=lambda **kwargs:None)}
        with patch.dict(sys.modules,modules),redirect_stdout(io.StringIO()):runner.worker(self.run,225)
        load.assert_called_once_with('fixed-snapshot')
        self.assertEqual(cache[0].offset,2)
        self.assertEqual(len(generated),25)  # One unscored warm-up, then 24 requests.
        report=runner.report(self.source,self.run)
        self.assertEqual(report['correct'],24)
        self.assertEqual(report['saved_cached_correct_same_cases'],24)
        with patch.dict(sys.modules,{'mlx':None}),redirect_stdout(io.StringIO()):runner.worker(self.run,225)
        self.assertFalse((self.run/'test').exists())


if __name__=='__main__':unittest.main()
