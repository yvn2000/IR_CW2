import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path
import random
import zipfile


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BBRController


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('original', type=Path)
    parser.add_argument('results_zip', type=Path)
    args = parser.parse_args()
    old = load(args.original, 'original')
    new = load(Path(__file__).resolve().parents[1] / 'BBRController.py', 'merged')
    a, b = old(), new()
    count = trials = logged_mismatches = 0
    max_logged_error = 0.0
    with zipfile.ZipFile(args.results_zip) as z:
        config = json.loads(z.read('full_001/config.json'))
        for i, trial in enumerate(config['plan'], 1):
            if trial['approach'] != 'BBR':
                continue
            a.reset(); b.reset(); trials += 1
            for row in csv.DictReader(io.StringIO(z.read(f'full_001/traces/trial_{i:03}.csv').decode())):
                ps = [float(row[f'ps{j}']) for j in range(8)]
                gs = [float(row[f'gs{j}']) for j in range(3)]
                x, y = a.step(ps, gs), b.step(ps, gs)
                assert x == y, (i, row['seq'], x, y)
                error = max(abs(x[j]-float(row[k])) for j,k in enumerate(('left','right')))
                max_logged_error = max(max_logged_error, error)
                logged_mismatches += error > 1e-12
                count += 1
    print(f'recorded trials={trials}, samples={count}, original/merged mismatches=0')
    print(f'original vs logged motor discrepancies >1e-12={logged_mismatches}, max={max_logged_error:.17g}')
    rng = random.Random(42)
    for threshold in (.1,.5,1.):
        a,b = old(threshold),new(threshold)
        for i in range(10000):
            if i % 20 == 0:
                a.reset(); b.reset()
            ps = [rng.choice([0.,600.,2000.,rng.uniform(-100,4000)]) for _ in range(8)]
            gs = [rng.choice([300.,573.,846.,rng.uniform(0,1000)]) for _ in range(3)]
            assert a.step(ps,gs) == b.step(ps,gs)
    print('synthetic samples=30000, mismatches=0')


if __name__ == '__main__':
    main()
