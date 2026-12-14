import json
from pathlib import Path
import tempfile
import unittest
import io
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

from study.runtime import evaluation_plan,completed_rows,worker
from study.task import generate,LABELS
from scripts.diagnose_adapter import probe_summary
from scripts import diagnose_adapter as diagnostic


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.run=Path(self.tmp.name)
        (self.run/'data').mkdir();(self.run/'adapter').mkdir();(self.run/'validation').mkdir()
        for name in ('adapters.safetensors','adapter_config.json'):
            (self.run/'adapter'/name).write_text('fixed adapter fixture')
        self.rows=generate()['validation']
        (self.run/'data/validation.json').write_text(json.dumps(self.rows))
        (self.run/'manifest.json').write_text(json.dumps({'checkpoint':'fixed-snapshot',
            'arm_config':{'lora':{'thinking':True,'max_tokens':2048}}}))

    def plan(self,limit=None):return evaluation_plan(self.run,'validation','lora',1,limit)

    def record(self,job,fingerprint):
        row,arm,repeat=job
        return {**row,'arm':arm,'repeat':repeat,'prediction':row['expected'],'correct':True,
                'execution_sha256':fingerprint,'seconds':.3,'output_tokens':3,'finish_reason':'stop'}

    def test_balanced_pilot_is_a_nested_outcome_independent_subset(self):
        _,_,pilot,fp=self.plan(24);_,_,full,full_fp=self.plan()
        self.assertEqual(fp,full_fp)
        self.assertEqual(len(pilot),24)
        self.assertTrue({j[0]['id'] for j in pilot}<={j[0]['id'] for j in full})
        for label in LABELS:self.assertEqual(sum(j[0]['expected']==label for j in pilot),4)

    def test_resume_recovers_torn_tail_and_rejects_mixed_or_duplicate_evidence(self):
        _,_,jobs,fp=self.plan(24);path=self.run/'validation/lora.jsonl'
        record=self.record(jobs[0],fp);line=json.dumps(record)+'\n'
        path.write_text(line+'{"id":')
        self.assertEqual(len(completed_rows(path,jobs,fp,True)),1)
        self.assertEqual(path.read_text(),line)
        with self.assertRaises(FileExistsError):completed_rows(path,jobs,fp)
        with self.assertRaises(ValueError):completed_rows(path,jobs,'different-checkpoint',True)
        path.write_text(line+line)
        with self.assertRaises(ValueError):completed_rows(path,jobs,fp,True)
        path.write_text(line+'bad\n'+line)
        with self.assertRaises(ValueError):completed_rows(path,jobs,fp,True)

    def test_adapter_or_generation_change_prevents_resume(self):
        _,_,jobs,fp=self.plan(24);path=self.run/'validation/lora.jsonl'
        path.write_text(json.dumps(self.record(jobs[0],fp))+'\n')
        (self.run/'adapter/adapters.safetensors').write_text('changed weights')
        _,_,new_jobs,new_fp=self.plan(24)
        self.assertNotEqual(fp,new_fp)
        with self.assertRaises(ValueError):completed_rows(path,new_jobs,new_fp,True)

    def test_complete_stage_skips_gpu_initialization(self):
        _,_,jobs,fp=self.plan(24)
        (self.run/'validation/lora.jsonl').write_text(''.join(json.dumps(self.record(job,fp))+'\n' for job in jobs))
        with patch.dict('sys.modules',{'mlx':None}):
            worker(self.run,'validation','lora',1,case_limit=24,seconds=1,resume=True)

    def test_full_validation_preserves_fixed_pilot_promotion(self):
        _,_,jobs,fp=self.plan();_,_,pilot,_=self.plan(24)
        pilot_ids={j[0]['id'] for j in pilot}
        # Improve every pilot case, regress every remaining case. The initial
        # promotion decision must remain fixed while a full-stage resume proceeds.
        new=[];old=[];base=[]
        for job in jobs:
            record=self.record(job,fp);in_pilot=record['id'] in pilot_ids
            previous={**record,'correct':not in_pilot,'prediction':record['expected'] if not in_pilot else 'wrong'}
            record.update(correct=in_pilot,prediction=record['expected'] if in_pilot else 'wrong')
            new.append(record);old.append(previous)
            base.extend({**self.record(job,fp),'arm':arm,'seconds':5.0} for arm in ('context','cached'))
        (self.run/'validation/lora.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in new))
        def saved(source,split,phase):return old if phase=='lora' else base
        with patch('scripts.diagnose_adapter.predictions',side_effect=saved):
            summary=probe_summary(self.run,self.run)
        self.assertTrue(summary['pilot_promotes'])
        self.assertEqual(summary['pilot']['completed'],24)
        self.assertFalse(summary['validation_gate']['passes'])

    def test_pilot_command_is_bounded_and_does_not_train_or_query_test(self):
        manifest=json.loads((self.run/'manifest.json').read_text())
        manifest.update(pilot_limit_seconds=240,validation_limit_seconds=600)
        old=[self.record((row,'lora',0),'original') for row in self.rows]
        base=[{**r,'arm':arm,'seconds':5.0} for r in old for arm in ('context','cached')]
        calls=[]
        def fake_process(command,cwd,log,timeout):
            calls.append(command)
            self.assertEqual(timeout,240)
            self.assertEqual(command[command.index('--case-limit')+1],'24')
            self.assertEqual(command[command.index('--split')+1],'validation')
            _,_,jobs,fp=self.plan(24)
            (self.run/'validation/lora.jsonl').write_text(''.join(json.dumps(self.record(j,fp))+'\n' for j in jobs))
        with patch.object(sys,'argv',['diagnose_adapter.py','--source',str(self.run),'--output',str(self.run),'--action','pilot']), \
             patch.object(diagnostic,'prepare_probe',return_value=manifest), \
             patch.object(diagnostic,'predictions',side_effect=lambda source,split,phase:old if phase=='lora' else base), \
             patch.object(diagnostic,'run_logged',side_effect=fake_process),redirect_stdout(io.StringIO()):
            diagnostic.main()
            diagnostic.main()  # Completed stage must not start another worker.
        self.assertEqual(len(calls),1)
        self.assertFalse((self.run/'test').exists())
        self.assertEqual(json.loads((self.run/'summary.json').read_text())['completed'],24)


if __name__=='__main__':unittest.main()
