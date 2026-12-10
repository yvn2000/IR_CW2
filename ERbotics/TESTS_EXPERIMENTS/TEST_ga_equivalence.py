import sys, pathlib, importlib.util, itertools, numpy as np
mods=[]
for tag,r in zip(('oldga','newga'),sys.argv[1:]):
 s=importlib.util.spec_from_file_location(tag,pathlib.Path(r)/'ERbotics/GeneticAlgorithm.py'); m=importlib.util.module_from_spec(s); sys.modules[tag]=m;s.loader.exec_module(m);mods.append(m)
count=0
for cross,mut,bound in itertools.product(('single_point','midpoint','uniform','arithmetic'),('gaussian','uniform','replacement'),('clip','reflect')):
 a,b=[m.GeneticAlgorithm(72,m.GAConfig(population_size=20,final_generation=5,crossover=cross,mutation=mut,boundary=bound)) for m in mods]; p=a.initialize(); q=b.initialize(); assert np.array_equal(p,q)
 for i in range(5):
  f=np.random.default_rng(i).normal(size=20); p,r=a.reproduce(p,f);q,s=b.population_reproduce(q,f);assert np.array_equal(p,q) and r==s and a.state()==b.state();count+=1
print('GA exact transitions:',count)
