import tempfile
import time
import unittest
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from unittest.mock import patch
from study.screen import screen
from study.task import generate,messages
from study.economics import gate


class ScreenTests(unittest.TestCase):
    def test_queries_only_validation_and_never_trains_or_pulls(self):
        validation=generate()['validation'];calls=[]
        def fake_request(endpoint,path,payload=None,timeout=120):
            calls.append((path,payload))
            if path=='/api/tags':return {'models':[{'name':'qwen3:8b','digest':'test-digest'}]}
            if path=='/api/version':return {'version':'test-version'}
            self.assertEqual(path,'/api/chat')
            i=sum(p=='/api/chat' for p,_ in calls)-1
            self.assertEqual(payload['messages'],messages(validation[i]['ticket'],context=True))
            return {'message':{'content':validation[i]['expected']},'done_reason':'stop','eval_count':2}
        with tempfile.TemporaryDirectory() as tmp,patch('study.screen.request',side_effect=fake_request),redirect_stdout(io.StringIO()):
            result=screen(Path(tmp),'qwen3:8b','http://localhost',time.monotonic()+60)
            self.assertEqual(result['correct'],96)
            self.assertTrue(result['passes_quality_floor'])
        self.assertEqual(sum(path=='/api/chat' for path,_ in calls),96)
        self.assertTrue(all(path in ('/api/tags','/api/version','/api/chat') for path,_ in calls))

    def test_missing_arm_is_unmeasured_rather_than_zero_accuracy(self):
        rows=[dict(id='a',arm=arm,expected='SEC',correct=True,seconds=.1) for arm in ('context','cached')]
        result=gate(rows)
        self.assertIsNone(result['accuracy']['lora'])
        self.assertFalse(result['passes'])

    def test_thinking_uses_larger_budget_but_scores_only_final_answer(self):
        validation=generate()['validation']; counter=0
        def fake_request(endpoint,path,payload=None,timeout=120):
            nonlocal counter
            if path=='/api/tags':return {'models':[{'name':'qwen3:8b','digest':'same-model'}]}
            if path=='/api/version':return {'version':'test-version'}
            if path=='/api/show':return {'thinking':{'values':[False,True],'default':True}}
            self.assertEqual(path,'/api/chat')
            self.assertTrue(payload['think'])
            self.assertEqual(payload['options']['num_predict'],2048)
            self.assertEqual(payload['messages'],messages(validation[counter]['ticket'],context=True))
            expected=validation[counter]['expected'];counter+=1
            return {'message':{'content':expected,'thinking':'Draft reasoning mentioning an incorrect queue.'},
                    'eval_count':100,'done_reason':'stop','eval_duration':10}
        with tempfile.TemporaryDirectory() as tmp,patch('study.screen.request',side_effect=fake_request),redirect_stdout(io.StringIO()):
            result=screen(Path(tmp),'qwen3:8b','http://localhost',time.monotonic()+60,thinking=True)
            self.assertEqual(result['correct'],96)
            self.assertEqual(result['requests_with_thinking'],96)
            self.assertEqual(result['reported_generated_tokens'],9600)
            saved=json.loads((Path(tmp)/'predictions.jsonl').read_text().splitlines()[0])
            self.assertIn('incorrect queue',saved['thinking'])

    def test_thinking_does_not_treat_reasoning_as_a_final_answer(self):
        def fake_request(endpoint,path,payload=None,timeout=120):
            if path=='/api/tags':return {'models':[{'name':'qwen3:8b'}]}
            if path=='/api/version':return {'version':'test-version'}
            if path=='/api/show':return {'thinking':{'values':[False,True]}}
            return {'message':{'content':'','thinking':'SEC'},'eval_count':2048,'done_reason':'length'}
        with tempfile.TemporaryDirectory() as tmp,patch('study.screen.request',side_effect=fake_request),redirect_stdout(io.StringIO()):
            result=screen(Path(tmp),'qwen3:8b','http://localhost',time.monotonic()+60,thinking=True)
            self.assertEqual(result['correct'],0)
            self.assertEqual(result['empty_final_answers'],96)
            self.assertEqual(result['length_stops'],96)

    def test_changed_model_digest_stops_the_paired_followup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);baseline=root/'baseline';baseline.mkdir()
            (baseline/'screen-metadata.json').write_text(json.dumps({'model':{'digest':'old'}}))
            with patch('study.screen.request',return_value={'models':[{'name':'qwen3:8b','digest':'new'}]}) as mocked:
                with self.assertRaisesRegex(ValueError,'digest differs'):
                    screen(root/'new','qwen3:8b','http://localhost',time.monotonic()+60,thinking=True,baseline=baseline)
                self.assertEqual(mocked.call_count,1)

if __name__=='__main__':unittest.main()
