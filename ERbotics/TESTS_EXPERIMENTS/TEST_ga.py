import sys, unittest, json
from pathlib import Path
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from GeneticAlgorithm import GAConfig, GeneticAlgorithm

class Tests(unittest.TestCase):
    def test_initialization(self):
        for method in ('uniform','narrow','gaussian'):
            c=GAConfig(initialization=method)
            a=GeneticAlgorithm(72,c).initialize()
            np.testing.assert_array_equal(a,GeneticAlgorithm(72,c).initialize())
            self.assertEqual(a.shape,(50,72)); self.assertTrue(np.all(np.abs(a)<=1))
            if method=='narrow': self.assertTrue(np.all(np.abs(a)<=.3))
    def test_selection(self):
        ga=GeneticAlgorithm(72)
        f=np.arange(50)-25
        counts=np.bincount([ga.select_parent(f) for _ in range(30000)],minlength=50)/30000
        expected=(np.arange(1,51)/50)**5-(np.arange(50)/50)**5
        self.assertLess(np.max(np.abs(counts-expected)),.01)
    def test_mutation(self):
        for method in ('gaussian','uniform','replacement'):
            for boundary in ('clip','reflect'):
                c=GAConfig(mutation=method,boundary=boundary,strength=5,mutation_probability=1)
                ga=GeneticAlgorithm(72,c); a=np.zeros(72); b,m=ga.mutate(a)
                self.assertEqual(m['selected'],72); self.assertTrue(np.all(np.abs(b)<=1)); self.assertTrue(np.all(a==0))
        ga=GeneticAlgorithm(72,GAConfig(mutation_probability=0)); a=np.linspace(-1,1,72)
        np.testing.assert_allclose(ga.mutate(a)[0],a,atol=1e-15)
    def test_crossover(self):
        for method in ('single_point','midpoint','uniform','arithmetic'):
            ga=GeneticAlgorithm(72,GAConfig(crossover=method)); a=np.ones(72); b=-a; child=ga.cross(a,b)
            self.assertTrue(np.all(np.abs(child)<=1))
            if method!='arithmetic': self.assertTrue(np.all(np.abs(child)==1))
            if method=='midpoint': np.testing.assert_array_equal(child,np.r_[a[:36],b[36:]])
    def test_elites_and_mutation_only(self):
        ga=GeneticAlgorithm(72,GAConfig(crossover_probability=0,mutation_probability=1)); p=ga.initialize(); original=p.copy(); f=np.arange(50)
        child,records=ga.reproduce(p,f)
        np.testing.assert_array_equal(child[:2],p[[49,48]]); np.testing.assert_array_equal(p,original)
        self.assertTrue(all(not r['crossed'] and r['selected']==72 for r in records[2:]))
    def test_resume(self):
        ga=GeneticAlgorithm(72); p=ga.initialize(); f=np.arange(50); p,_=ga.reproduce(p,f)
        state=json.loads(json.dumps(ga.state())); other=GeneticAlgorithm(72); other.restore(state)
        a,r=ga.reproduce(p,f); b,s=other.reproduce(p,f)
        np.testing.assert_array_equal(a,b); self.assertEqual(r,s)
    def test_budget(self):
        ga=GeneticAlgorithm(4,GAConfig(final_generation=1)); p=ga.initialize(); f=np.zeros(50); ga.reproduce(p,f)
        with self.assertRaises(RuntimeError): ga.reproduce(p,f)
    def test_statistics(self):
        s=GeneticAlgorithm.statistics(np.array([[-1.,-1.],[1.,1.]]),[-10,10]); self.assertAlmostEqual(s['diversity'],1); self.assertEqual(s['mean'],0)

if __name__=='__main__': unittest.main()
