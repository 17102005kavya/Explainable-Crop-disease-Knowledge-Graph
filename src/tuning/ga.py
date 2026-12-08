"""A small, seedable genetic algorithm for expensive fitness functions.

Operators: random init in the configured ranges, tournament selection, blend crossover (BLX-alpha),
Gaussian mutation with clipping to the range, elitism, and a fitness cache keyed on the decoded
values (so a re-visited configuration is never trained twice).
"""
import json
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from src.tuning.space import Gene


@dataclass
class Individual:
    coords: List[float]
    values: Dict[str, object] = field(default_factory=dict)
    fitness: Optional[float] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    cached: bool = False

    def key(self) -> str:
        return json.dumps(self.values, sort_keys=True)


class GeneticAlgorithm:
    def __init__(self, genes: Sequence[Gene], fitness_fn: Callable[[List[Dict]], List[Dict]],
                 population: int = 8, generations: int = 5, elite: int = 2, tournament: int = 2,
                 crossover_rate: float = 0.9, blend_alpha: float = 0.5, mutation_rate: float = 0.3,
                 mutation_sigma: float = 0.15, seed: int = 0, on_generation: Optional[Callable] = None,
                 initial: Optional[List[Dict]] = None):
        """fitness_fn(list of value dicts) -> list of metric dicts, each containing key 'J'."""
        self.genes, self.fitness_fn = list(genes), fitness_fn
        self.population, self.generations = population, generations
        self.elite, self.tournament = elite, tournament
        self.crossover_rate, self.blend_alpha = crossover_rate, blend_alpha
        self.mutation_rate, self.mutation_sigma = mutation_rate, mutation_sigma
        self.rng = random.Random(seed)
        self.cache: Dict[str, Dict] = {}
        self.on_generation = on_generation
        self.initial = initial or []
        self.history: List[List[Individual]] = []

    # ---- operators -------------------------------------------------------------------
    def _decode(self, coords) -> Individual:
        coords = [min(max(c, g.bounds[0]), g.bounds[1]) for c, g in zip(coords, self.genes)]
        return Individual(coords, {g.name: g.decode(c) for g, c in zip(self.genes, coords)})

    def random_individual(self) -> Individual:
        return self._decode([self.rng.uniform(*g.bounds) for g in self.genes])

    def from_values(self, values: Dict) -> Individual:
        return self._decode([g.encode(values[g.name]) for g in self.genes])

    def select(self, pop: List[Individual]) -> Individual:
        group = self.rng.sample(pop, min(self.tournament, len(pop)))
        return max(group, key=lambda ind: ind.fitness)

    def crossover(self, a: Individual, b: Individual) -> List[float]:
        if self.rng.random() > self.crossover_rate:
            return list(a.coords)
        child = []
        for x, y in zip(a.coords, b.coords):
            lo, hi = min(x, y), max(x, y)
            d = hi - lo
            child.append(self.rng.uniform(lo - self.blend_alpha * d, hi + self.blend_alpha * d))
        return child

    def mutate(self, coords: List[float]) -> List[float]:
        out = []
        for c, g in zip(coords, self.genes):
            lo, hi = g.bounds
            if self.rng.random() < self.mutation_rate:
                c = c + self.rng.gauss(0.0, self.mutation_sigma * (hi - lo))
            out.append(min(max(c, lo), hi))
        return out

    # ---- evaluation ------------------------------------------------------------------
    def evaluate(self, pop: List[Individual]) -> None:
        todo, seen = [], set()
        for ind in pop:
            k = ind.key()
            if k in self.cache:
                ind.metrics, ind.fitness, ind.cached = self.cache[k], self.cache[k]["J"], True
            elif k not in seen:
                todo.append(ind)
                seen.add(k)
        if todo:
            for ind, m in zip(todo, self.fitness_fn([ind.values for ind in todo])):
                self.cache[ind.key()] = m
        for ind in pop:
            if ind.fitness is None:
                m = self.cache[ind.key()]
                ind.metrics, ind.fitness = m, m["J"]

    def run(self) -> Individual:
        pop = [self.from_values(v) for v in self.initial][: self.population]
        while len(pop) < self.population:
            pop.append(self.random_individual())
        for gen in range(self.generations):
            self.evaluate(pop)
            pop.sort(key=lambda ind: ind.fitness, reverse=True)
            self.history.append(pop)
            if self.on_generation:
                self.on_generation(gen, pop)
            if gen == self.generations - 1:
                break
            nxt = [self._decode(list(ind.coords)) for ind in pop[: self.elite]]
            while len(nxt) < self.population:
                child = self._decode(self.mutate(self.crossover(self.select(pop), self.select(pop))))
                nxt.append(child)
            pop = nxt
        return max((ind for gen in self.history for ind in gen), key=lambda ind: ind.fitness)
