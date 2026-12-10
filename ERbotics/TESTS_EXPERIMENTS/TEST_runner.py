import sys, tempfile, unittest, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ExperimentRunner import run_experiment

class TestRunner(unittest.TestCase):
    def test_resume(self):
        config=dict(ga=dict(population_size=3,elite=1,final_generation=2),limit=5)
        calls=[]
        def evaluate(trial,maze,arch,genome,limit,net,norm,detail,key):
            calls.append(key)
            return dict(maze=maze,fitness=float(genome.sum())*(1 if maze=='A' else -1),S=0)
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            def interrupted(*args):
                if len(calls)==7: raise RuntimeError('simulated interruption')
                return evaluate(*args)
            with self.assertRaises(RuntimeError): run_experiment(config,a,interrupted)
            self.assertEqual(len(calls),7)
            run_experiment(config,a,evaluate)
            self.assertEqual(len(calls),18); self.assertEqual(len(set(calls)),18)
            run_experiment(config,b,evaluate)
            for name in ('history.json','best_genome.json','generation_0002/population.json'):
                self.assertEqual(json.loads((Path(a)/name).read_text()),json.loads((Path(b)/name).read_text()))
            with self.assertRaises(ValueError): run_experiment(dict(config,limit=6),a,evaluate)

if __name__=='__main__': unittest.main()
