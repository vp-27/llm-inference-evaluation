import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts import train_rules as runner
from study.runtime import evaluation_plan
from study.task import generate,SHORT
from study.teaching import example,explanation


class RuleTeachingTests(unittest.TestCase):
    def test_explanations_teach_boundaries_precedence_and_conjunctions(self):
        ticket={'issue':'refund','age_days':30,'tier':'enterprise','scope':'organization','impact':'blocked'}
        self.assertIn('<= 30',explanation(ticket))
        self.assertIn('billing',explanation(ticket))
        self.assertIn('policy review',explanation({**ticket,'age_days':31}))
        self.assertIn('does not apply',explanation({**ticket,'issue':'charge','age_days':60}))
        self.assertIn('overrides tier and impact',explanation({**ticket,'issue':'outage','impact':'minor'}))
        self.assertIn('do not both hold',explanation({**ticket,'issue':'bug','impact':'minor'}))
        self.assertIn('use incidents',explanation({**ticket,'issue':'bug'}))
        self.assertIn('use technical support',explanation({**ticket,'issue':'access'}))
        self.assertIn('use customer care',explanation({**ticket,'issue':'access','tier':'individual'}))

    def test_targets_do_not_inject_explanations_into_inputs(self):
        for split in ('train','validation'):
            for row in generate()[split]:
                result=example(row)['messages']
                self.assertEqual(result[0],{'role':'system','content':SHORT})
                self.assertEqual(result[1]['content'],row['id'])
                self.assertNotIn('reasoning_content',result[1])
                self.assertEqual(result[2]['content'],row['expected'])
                self.assertTrue(result[2]['reasoning_content'])
        wrong={**generate()['train'][0],'expected':'wrong'}
        with self.assertRaises(ValueError):example(wrong)


class RuleRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);self.source=root/'source';self.run=root/'run'
        for folder in (self.source/'data',self.source/'train',self.source/'validation',self.source/'adapter',self.run/'data'):
            folder.mkdir(parents=True)
        splits=generate()
        for split in ('train','validation'):
            content=json.dumps(splits[split])
            (self.source/'data'/f'{split}.json').write_text(content)
            (self.run/'data'/f'{split}.json').write_text(content)
            arms=('lora',) if split=='train' else ('context','cached','lora')
            for phase in ('lora',) if split=='train' else ('base','lora'):
                rows=[{**r,'arm':arm,'repeat':0,'prediction':r['expected'],'correct':True,'seconds':5.0}
                      for r in splits[split] for arm in arms if (arm=='lora')==(phase=='lora')]
                (self.source/split/f'{phase}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (self.source/'adapter/adapters.safetensors').write_text('original frozen weights')
        self.manifest={'checkpoint':'fixed-checkpoint','resolved_revision':'fixed-revision',
                       'arm_config':{'lora':{'thinking':True,'max_tokens':128}},
                       'original_training_seconds':641.5,'stages':{}}
        runner.save(self.run/'manifest.json',self.manifest)
        for stage in runner.STAGES:
            initial=self.source/'adapter/adapters.safetensors' if stage=='train-pilot' else self.run/'adapter-pilot/0000050_adapters.safetensors'
            runner.save(self.run/f'{stage}-config.json',runner.config(self.run,'fixed-checkpoint',stage,initial))

    def fake_training(self,command,cwd,log,timeout):
        cfg=json.loads(Path(command[-1]).read_text());folder=Path(cfg['adapter_path']);folder.mkdir()
        for name in ('adapters.safetensors',f'{cfg["iters"]:07d}_adapters.safetensors'):
            (folder/name).write_text('new fixed weights')
        (folder/'adapter_config.json').write_text(json.dumps(cfg))
        self.assertFalse(cfg['test'])
        self.assertEqual(cfg['save_every'],25)
        self.assertEqual(cfg['num_layers'],4)
        self.assertEqual(cfg['lora_parameters']['rank'],8)
        self.assertEqual(timeout,240 if cfg['iters']==50 else 600)

    def test_training_is_staged_and_completed_stages_are_not_repeated(self):
        original=runner.sha(self.source/'adapter/adapters.safetensors')
        with patch.object(runner,'run_logged',side_effect=self.fake_training) as execute,redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):runner.train_stage(self.run,self.manifest,'train')
            runner.train_stage(self.run,self.manifest,'train-pilot')
            runner.train_stage(self.run,self.manifest,'train-pilot')
            runner.train_stage(self.run,self.manifest,'train')
            self.assertEqual(execute.call_count,2)
        self.assertEqual(original,runner.sha(self.source/'adapter/adapters.safetensors'))
        self.assertFalse((self.run/'validation').exists())  # Training does not generate answers.

    def test_timeout_does_not_silently_restart_or_promote_partial_weights(self):
        with patch.object(runner,'run_logged',side_effect=subprocess.TimeoutExpired('fake',240)) as execute,redirect_stdout(io.StringIO()):
            runner.train_stage(self.run,self.manifest,'train-pilot')
            self.assertEqual(self.manifest['stages']['train-pilot']['status'],'budget_exhausted')
            with self.assertRaises(ValueError):runner.train_stage(self.run,self.manifest,'train-pilot')
            with self.assertRaises(ValueError):runner.train_stage(self.run,self.manifest,'train')
            self.assertEqual(execute.call_count,1)

    def test_slow_pilot_blocks_the_next_training_stage(self):
        with patch.object(runner,'run_logged',side_effect=self.fake_training) as execute,redirect_stdout(io.StringIO()):
            runner.train_stage(self.run,self.manifest,'train-pilot')
            self.manifest['stages']['train-pilot']['seconds']=200
            with self.assertRaises(ValueError):runner.train_stage(self.run,self.manifest,'train')
            self.assertEqual(execute.call_count,1)

    def test_evaluation_reuses_baselines_and_predictions_and_never_queries_test(self):
        with patch.object(runner,'run_logged',side_effect=self.fake_training),redirect_stdout(io.StringIO()):
            runner.train_stage(self.run,self.manifest,'train-pilot');runner.train_stage(self.run,self.manifest,'train')
        splits=[]
        def fake_evaluation(command,cwd,log,timeout):
            self.assertLessEqual(timeout,300)
            split=command[command.index('--split')+1];splits.append(split)
            self.assertIn(split,('train','validation'))
            self.assertEqual(command[command.index('--phase')+1],'lora')
            limit=int(command[command.index('--case-limit')+1])
            _,_,jobs,fp=evaluation_plan(self.run,split,'lora',1,limit)
            folder=self.run/split;folder.mkdir(exist_ok=True)
            rows=[{**r,'arm':arm,'repeat':repeat,'prediction':r['expected'],'correct':True,
                   'seconds':.8,'thinking':'A generated rule explanation.','output_tokens':30,
                   'finish_reason':'stop','execution_sha256':fp} for r,arm,repeat in jobs]
            (folder/'lora.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        with patch.object(runner,'run_logged',side_effect=fake_evaluation) as execute,redirect_stdout(io.StringIO()):
            runner.evaluate(self.source,self.run,self.manifest)
            runner.evaluate(self.source,self.run,self.manifest)
            self.assertEqual(execute.call_count,2)
        self.assertEqual(splits,['train','validation'])
        report=json.loads((self.run/'summary.json').read_text())
        self.assertEqual(report['training_probe']['completed'],48)
        self.assertEqual(report['validation']['completed'],96)
        self.assertTrue(report['validation_gate']['passes'])
        self.assertEqual(report['validation']['nonempty_reasoning'],96)
        self.assertEqual(report['original_training_seconds'],641.5)
        self.assertFalse((self.run/'test').exists())
        self.assertNotIn('break_even',report)


if __name__=='__main__':unittest.main()
