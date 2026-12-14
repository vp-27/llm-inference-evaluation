import io
import subprocess
import sys
import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import redirect_stdout
from pathlib import Path
from study.answers import extract_answer
from scripts.run_study import PROFILES,run_logged
from scripts import run_study as driver


class CalibrationTests(unittest.TestCase):
    def test_reasoning_is_never_used_as_the_final_label(self):
        self.assertEqual(extract_answer('<think>CAR</think>\nBIL',True),('BIL','CAR'))
        self.assertEqual(extract_answer('<think>SEC',True),('','SEC'))
        self.assertEqual(extract_answer('SEC',True,prefix_thinking=True),('','SEC'))
        self.assertEqual(extract_answer('CAR</think>SEC',True,prefix_thinking=True),('SEC','CAR'))
        self.assertEqual(extract_answer('SEC',True),('SEC',''))
        self.assertEqual(extract_answer('<think>CAR</think>BIL',False),('<think>CAR</think>BIL',''))

    def test_profile_preserves_quality_comparison_and_reserves_test(self):
        profile=PROFILES['8b-thinking']
        self.assertTrue(profile['calibration_only'])
        self.assertEqual(profile['arms']['context'],profile['arms']['cached'])
        self.assertTrue(profile['arms']['context']['thinking'])
        self.assertEqual(profile['arms']['context']['max_tokens'],2048)
        self.assertFalse(profile['arms']['lora']['thinking'])
        self.assertEqual(profile['arms']['lora']['max_tokens'],16)
        self.assertEqual(profile['deadline'],5400)

    def test_stage_logs_output_and_enforces_timeout(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp)
            run_logged([sys.executable,'-c','print("progress")'],root,root/'ok.log',3)
            self.assertIn('progress',(root/'ok.log').read_text())
            with self.assertRaises(subprocess.TimeoutExpired):
                run_logged([sys.executable,'-c','import time; time.sleep(5)'],root,root/'timeout.log',.05)

    def test_successful_calibration_never_queries_test(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root=Path(tmp);run=root/'run';checkpoint=root/'snapshot-sha';checkpoint.mkdir()
            splits_queried=[]
            def fake_execute(command,cwd,log,timeout):
                log.write_text('mock worker\n')
                if 'mlx_lm.lora' in command:return
                split=command[command.index('--split')+1]
                phase=command[command.index('--phase')+1]
                splits_queried.append(split)
                self.assertNotEqual(split,'test')
                cases=json.loads((run/'data'/f'{split}.json').read_text())
                rows=[{**r,'arm':arm,'correct':True,'seconds':.1}
                      for r in cases for arm in (['context','cached'] if phase=='base' else ['lora'])]
                (run/split).mkdir(exist_ok=True)
                (run/split/f'{phase}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            hub=SimpleNamespace(snapshot_download=lambda *a,**k:str(checkpoint))
            with patch.dict(sys.modules,{'huggingface_hub':hub}), \
                 patch.object(sys,'argv',['run_study.py','--profile','8b-thinking','--allow-long-run','--output',str(run)]), \
                 patch.object(driver,'run_logged',side_effect=fake_execute), \
                 patch.object(driver,'audit',return_value={'checked_prompt_prefixes':1344}), \
                 patch.object(driver.importlib.metadata,'version',return_value='test-version'), \
                 patch.object(driver.subprocess,'run',return_value=SimpleNamespace(stdout='test environment')):
                driver.main()
            self.assertEqual(splits_queried,['validation','train','validation'])
            self.assertEqual(json.loads((run/'manifest.json').read_text())['status'],'calibrated')
            self.assertFalse((run/'test').exists())
            self.assertTrue((run/'data/test.json').exists())
            self.assertEqual(json.loads((run/'train-config.json').read_text())['save_every'],100)


if __name__=='__main__':unittest.main()
