import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from FitnessFunction import FitnessFunction
from MazeGeometry import MazeGeometry
from TrialEvaluator import TrialEvaluator

class Tests(unittest.TestCase):
    def test_geometry(self):
        g=MazeGeometry()
        for target,d in [('left',-1),('right',1)]:
            self.assertEqual(g.progress(.007,.35,target),0)
            self.assertEqual(g.progress(d*.36,-.16,target),1)
            self.assertLess(g.progress(-d*.36,-.16,target),g.progress(.0085,-.16,target))
            self.assertEqual(g.goal(d*.359,-.16),'')
    def test_recovery(self):
        t=TrialEvaluator('left')
        for x in (.13,.0,-.36): t.update(x,-.16,False,0,0,[0]*8)
        self.assertEqual(t.reason,'success'); self.assertTrue(t.wrong_turn)
        self.assertEqual(t.wrong_entries,1)
        with self.assertRaises(RuntimeError): t.update(0,0,False,0,0,[0]*8)
    def test_timeout_contact(self):
        t=TrialEvaluator('left',limit=.128)
        for c in (True,False,True,True): t.update(.007,.35,c,0,0,[0]*8)
        m=t.metrics(); self.assertEqual(m['reason'],'timeout'); self.assertEqual(m['contact_events'],2)
        self.assertAlmostEqual(m['contact_seconds'],.096); self.assertAlmostEqual(m['longest_contact'],.064)
    def test_bounds(self):
        f=FitnessFunction()
        self.assertEqual(f.aggregate([130],[10]),40)
        self.assertEqual(f.aggregate([107.5],[107.5]),107.5)
        m=dict(reason='timeout',elapsed=60,limit=60,max_progress=.4,final_progress=0,contact_seconds=0,behavior=0,wrong_turn=False)
        self.assertEqual(f.score(m)['fitness'],-6)
        m.update(reason='wrong_goal',elapsed=15)
        self.assertEqual(f.score(m)['fitness'],-16)
        m.update(reason='success',wrong_turn=True,contact_seconds=3)
        self.assertAlmostEqual(f.score(m)['fitness'],124.5)
    def test_invalid(self):
        with self.assertRaises(ValueError): FitnessFunction().score({'reason':'invalid'})
        with self.assertRaises(ValueError): TrialEvaluator('left').update(float('nan'),0,False,0,0,[0]*8)

if __name__=='__main__': unittest.main()
