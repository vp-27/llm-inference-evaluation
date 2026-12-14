import unittest
from study.task import route,generate,LABELS
from study.economics import break_even,gate,quality,costs


def ticket(**changes):
    return dict(dict(issue='howto',tier='individual',scope='one_user',age_days=0,impact='minor'),**changes)


class TaskTests(unittest.TestCase):
    def test_precedence_and_boundary_cases(self):
        t=ticket();t.update(issue='security',scope='organization',tier='enterprise',impact='blocked')
        self.assertEqual(route(t),'SEC')
        t.update(issue='outage');self.assertEqual(route(t),'INC')
        t.update(issue='refund',age_days=30);self.assertEqual(route(t),'BIL')
        t['age_days']=31;self.assertEqual(route(t),'CAR')
        t['issue']='charge';self.assertEqual(route(t),'BIL')
        t['issue']='delivery';self.assertEqual(route(t),'CAR')
        t['age_days']=30;self.assertEqual(route(t),'SHP')
        t['issue']='bug';self.assertEqual(route(t),'INC')
        t['impact']='minor';self.assertEqual(route(t),'TEC')
        t['issue']='access';self.assertEqual(route(t),'CAR')
        t['impact']='blocked';self.assertEqual(route(t),'TEC')

    def test_splits_unique_balanced_and_deterministic(self):
        splits=generate();self.assertEqual(splits,generate())
        ids=[]
        for split,n in [('train',384),('validation',96),('test',192)]:
            rows=splits[split];self.assertEqual(len(rows),n)
            ids.extend(r['id'] for r in rows)
            for label in LABELS:self.assertEqual(sum(r['expected']==label for r in rows),n//6)
            self.assertTrue(all(route(r['ticket'])==r['expected'] for r in rows))
        self.assertEqual(len(ids),len(set(ids)))

    def test_break_even_never_invents_savings(self):
        self.assertIsNone(break_even(600,.1,.2))
        self.assertIsNone(break_even(600,.1,.1))
        self.assertEqual(break_even(600,.3,.1),3001)

    def test_repeats_not_independent_quality_samples(self):
        rows=[dict(id='a',arm=arm,expected='SEC',correct=True,seconds=.1) for arm in ('context','cached','lora')]
        rows+= [{**rows[-1],'correct':False}]
        self.assertEqual(quality([r for r in rows if r['arm']=='lora']),0)
        self.assertFalse(gate(rows)['passes'])

    def test_caching_can_remove_the_break_even(self):
        rows=[dict(id=str(i),expected=LABELS[i%6],prediction=LABELS[i%6],correct=True,
                   arm=arm,seconds=seconds,finish_reason='stop')
              for i in range(12) for arm,seconds in [('context',.2),('cached',.05),('lora',.1)]]
        result=costs(rows,600,.5)
        self.assertTrue(result['quality_gate']['passes'])
        self.assertIsNotNone(result['scenarios'][0]['first_strictly_cheaper_request'])
        self.assertIsNone(result['scenarios'][-1]['first_strictly_cheaper_request'])
        self.assertFalse(result['scenarios'][-1]['positive_saving_supported'])


if __name__=='__main__':unittest.main()
