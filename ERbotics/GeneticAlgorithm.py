from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
#defaults are shared by experiments and individual configuration files override them
class GAConfig:
    population_size: int = 50
    final_generation: int = 50
    elite: int = 2
    tournament_size: int = 5
    initialization: str = 'uniform'
    init_scale: float = .3
    mutation: str = 'gaussian'
    expected_mutations: float = 3.
    mutation_probability: float | None = None
    strength: float = .2
    crossover: str = 'single_point'
    crossover_probability: float = .8
    boundary: str = 'clip'
    seed: int = 42

class GeneticAlgorithm:
    def __init__(self, genome_size, config=None):
        self.config = c = config or GAConfig()
        self.genome_size = genome_size
        if genome_size < 1 or c.population_size < 2 or not 0 <= c.elite < c.population_size or c.tournament_size < 1 or c.final_generation < 0:
            raise ValueError('invalid population configuration')
        if c.initialization not in ('uniform','narrow','gaussian') or c.mutation not in ('gaussian','uniform','replacement') or c.crossover not in ('single_point','midpoint','uniform','arithmetic') or c.boundary not in ('clip','reflect'):
            raise ValueError('invalid operator')
        if not all(np.isfinite(v) for v in (c.init_scale,c.expected_mutations,c.strength,c.crossover_probability)) or not 0 < c.init_scale <= 1 or c.expected_mutations < 0 or c.strength < 0 or not 0 <= c.crossover_probability <= 1 or (c.mutation_probability is not None and not 0 <= c.mutation_probability <= 1):
            raise ValueError('invalid operator parameter')
        self.rng = np.random.default_rng(c.seed)
        self.generation = 0

    @property
    def mutation_probability(self):
        c=self.config
        return min(1.,c.expected_mutations/self.genome_size) if c.mutation_probability is None else c.mutation_probability

    #the selected run uses uniform initialization across the full gene range to explore diverse controllers
    def initialize(self):
        c=self.config
        shape=(c.population_size,self.genome_size)
        if c.initialization=='gaussian':
            return np.clip(self.rng.normal(0,c.init_scale,shape),-1,1)
        a=1. if c.initialization=='uniform' else c.init_scale
        return self.rng.uniform(-a,a,shape)

    #tournament selection samples candidates with replacement and chooses the fittest of the sampled group
    def select_parent(self, fitness):
        indices=self.rng.integers(0,len(fitness),self.config.tournament_size)
        return int(indices[np.argmax(np.asarray(fitness)[indices])])

    #the selected run uses a random single cut to combine parts of two parent genomes
    def cross(self,a,b):
        method=self.config.crossover
        if method=='uniform':
            return np.where(self.rng.random(self.genome_size)<.5,a,b)
        if method=='arithmetic':
            mix=self.rng.random()
            return mix*a+(1-mix)*b
        if self.genome_size==1:
            return (a if self.rng.random()<.5 else b).copy()
        cut=self.genome_size//2 if method=='midpoint' else self.rng.integers(1,self.genome_size)
        return np.concatenate((a[:cut],b[cut:]))

    #the selected run adds gaussian noise to randomly selected genes to explore nearby solutions
    #the expected number of selected genes is three and clipping keeps genes within the permitted range
    def mutate(self,genome):
        c=self.config
        child=genome.copy()
        mask=self.rng.random(self.genome_size)<self.mutation_probability
        n=int(mask.sum())
        if c.mutation=='replacement':
            child[mask]=self.rng.uniform(-1,1,n)
        else:
            noise=self.rng.normal(0,c.strength,n) if c.mutation=='gaussian' else self.rng.uniform(-np.sqrt(3)*c.strength,np.sqrt(3)*c.strength,n)
            child[mask]+=noise
        exceeded=int(np.count_nonzero(np.abs(child)>1))
        child=np.clip(child,-1,1) if c.boundary=='clip' else 1-np.abs((child+1)%4-2)
        delta=np.abs(child-genome)
        return child,dict(selected=n,changed=int(np.count_nonzero(delta>1e-12)),absolute_change=float(delta.sum()),boundary_repairs=exceeded)

    #elitism copies the best two genomes unchanged and mutation applies to every nonelite child
    #the selected run uses tournaments of three and crossover probability of 0.8
    def reproduce(self,population,fitness):
        c=self.config
        population=np.asarray(population,dtype=float); fitness=np.asarray(fitness,dtype=float)
        if population.shape!=(c.population_size,self.genome_size) or fitness.shape!=(c.population_size,) or not np.isfinite(population).all() or not np.isfinite(fitness).all() or np.any(np.abs(population)>1):
            raise ValueError('invalid evaluated population')
        if self.generation>=c.final_generation:
            raise RuntimeError('generation budget exhausted')
        children=[]; records=[]
        #randomize equal-fitness ordering to avoid systematic index preference
        order=self.rng.permutation(c.population_size)
        order=order[np.argsort(-fitness[order],kind='stable')]
        for i in order[:c.elite]:
            children.append(population[i].copy())
            records.append(dict(elite=True,parent_a=int(i),parent_b=None,crossed=False,selected=0,changed=0,absolute_change=0.,boundary_repairs=0))
        while len(children)<c.population_size:
            a=self.select_parent(fitness)
            crossed=bool(self.rng.random()<c.crossover_probability)
            b=self.select_parent(fitness) if crossed else None
            child=self.cross(population[a],population[b]) if crossed else population[a].copy()
            child,metrics=self.mutate(child)
            children.append(child)
            records.append(dict(elite=False,parent_a=a,parent_b=b,crossed=crossed,**metrics))
        self.generation+=1
        return np.stack(children),records

    def state(self):
        return dict(generation=self.generation,rng=self.rng.bit_generator.state)

    def restore(self,state):
        g=state['generation']
        if not isinstance(g,int) or not 0<=g<=self.config.final_generation:
            raise ValueError('invalid generation')
        self.rng.bit_generator.state=state['rng']
        self.generation=g

    @staticmethod
    #track fitness spread and normalized pairwise genome distance to study convergence
    def statistics(population,fitness):
        p=np.asarray(population); f=np.asarray(fitness)
        i,j=np.triu_indices(len(p),1)
        diversity=np.linalg.norm(p[i]-p[j],axis=1).mean()/(2*np.sqrt(p.shape[1])) if len(i) else 0.
        return dict(best=float(f.max()),worst=float(f.min()),mean=float(f.mean()),median=float(np.median(f)),std=float(f.std()),q25=float(np.quantile(f,.25)),q75=float(np.quantile(f,.75)),diversity=float(diversity),unique=int(len(np.unique(p,axis=0))),boundary_fraction=float(np.mean(np.abs(p)>=.999)))

    #lab 4 naming adapters retain the validated operators and random generator
    def selectParent(self, fitness):
        return self.select_parent(fitness)

    def crossover(self, parent1, parent2):
        return self.cross(parent1, parent2)

    def mutation(self, child):
        return self.mutate(child)

    def population_reproduce(self, population, fitness):
        return self.reproduce(population, fitness)
