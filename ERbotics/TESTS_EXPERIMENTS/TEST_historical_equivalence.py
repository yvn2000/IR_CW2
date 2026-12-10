import sys, json, csv, zipfile, importlib.util, pathlib, numpy as np
root=pathlib.Path(sys.argv[1]); new=pathlib.Path(sys.argv[2]); archive=sys.argv[3]
def load(root,name,tag):
 s=importlib.util.spec_from_file_location(tag,root/'ERbotics'/f'{name}.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return getattr(m,name)
c=json.loads((root/'controllers/ER_final/genome.json').read_text()); assert (root/'controllers/ER_final/genome.json').read_bytes()==(new/'controllers/ER_final/genome.json').read_bytes()
a,b=[load(r,'MLP',t)(**c['network']) for r,t in [(root,'old'),(new,'new')]]
n,m=[load(r,'SensorNormalizer',t)(**c['normalizer']) for r,t in [(root,'normold'),(new,'normnew')]]
for net in (a,b): net.set_genome(c['genome'])
count=trials=0
with zipfile.ZipFile(archive) as z:
 for f in z.namelist():
  if not f.startswith('full_001/trial_') or not f.endswith('.json'): continue
  meta=json.loads(z.read(f))
  if meta['approach']!='ER': continue
  trials+=1; a.reset(); b.reset()
  for row in csv.DictReader(z.read(f"full_001/traces/trial_{meta['trial']:03d}.csv").decode().splitlines()):
   p=[float(row[f'ps{i}']) for i in range(8)]; g=[float(row[f'gs{i}']) for i in range(3)]
   x=n.normalize(p,g); y=m.normalize(p,g); assert np.array_equal(x,y)
   u=a.step(x); v=b.propagate_forward(y); assert np.array_equal(u,v) and np.array_equal(a.hidden,b.hidden)
   assert np.array_equal(np.clip(v,-1,1)*6.28,[float(row['left']),float(row['right'])]); count+=1
print(f'Historical replay: {trials} trials, {count} samples, exact sensor, hidden, output and historical wheel matches')
