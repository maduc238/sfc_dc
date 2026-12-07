"""Pack complete SFC placements on a shared residual-capacity snapshot."""

from collections import Counter, defaultdict
from itertools import combinations
from math import fsum
import time

from virne.distributed.hybrid.backends import qaoa_sample
from virne.distributed.hybrid.qubo import BinaryQUBO, incremental_placement_power
from virne.distributed.model import EPSILON


class PackingProblem:
    def __init__(self, groups, demands, free, linear, *, quadratic=None):
        self.groups = groups
        self.demands = demands
        self.free = free
        self.owners = {i: j for j, group in enumerate(groups) for i in group}
        n = len(demands)
        if quadratic is None:
            quadratic = {}
            for i, j in combinations(range(n), 2):
                a, b = demands[i], demands[j]
                if self.owners[i] == self.owners[j] or any(
                        amount + b[key] > free[key] + EPSILON for key, amount in a.items() if key in b):
                    quadratic[i, j] = n + 1.0
        self.shared_conflicts = sum(self.owners[i] != self.owners[j] for i, j in quadratic)
        self.qubo = BinaryQUBO(list(range(n)), linear, quadratic, 0.0)

    def snapshot(self):
        demands = [{str(key): value for key, value in row.items()} for row in self.demands]
        return {'groups': self.groups, 'free': self.free, 'demands': demands,
                'linear': list(self.qubo.linear.values())}

    @classmethod
    def from_snapshot(cls, snapshot):
        # JSON object keys are strings. Resource indices are local to this snapshot.
        demands = [{int(key): value for key, value in row.items()} for row in snapshot['demands']]
        return cls(snapshot['groups'], demands, snapshot['free'], dict(enumerate(snapshot['linear'])))

    def binding_resources(self, budget=None):
        users = defaultdict(dict)
        for group, options in enumerate(self.groups):
            if budget is not None:
                budget.check()
            for i in options:
                for resource, amount in self.demands[i].items():
                    if amount > 0:
                        maxima = users[resource]
                        maxima[group] = max(maxima.get(group, 0), amount)

        for resource, maxima in users.items():
            if budget is not None:
                budget.check()
            # Only one option per SFC can be selected. Use its maximum demand
            # rather than summing incompatible alternatives for that SFC.
            if fsum(maxima.values()) > self.free[resource] + EPSILON:
                yield resource, tuple(maxima)

    def components(self, budget=None):
        """Join SFCs only through resources whose residual capacity can bind."""
        neighbors = [set() for _ in self.groups]
        for _, (first, *rest) in self.binding_resources(budget):
            neighbors[first].update(rest)
            for other in rest:
                neighbors[other].add(first)
        # Preserve the exact phase and mixer even at floating-point boundaries.
        for i, j in self.qubo.quadratic:
            left, right = self.owners[i], self.owners[j]
            if left != right:
                neighbors[left].add(right)
                neighbors[right].add(left)

        parts = []
        visited = set()
        for root in range(len(neighbors)):
            if root in visited:
                continue
            stack, groups = [root], set()
            visited.add(root)
            while stack:
                group = stack.pop()
                groups.add(group)
                unseen = neighbors[group] - visited
                stack.extend(unseen)
                visited.update(unseen)
            parts.append(tuple(sorted(i for group in groups for i in self.groups[group])))
        return parts

    def split(self, indices):
        if len(indices) == len(self.demands):
            return self
        local = {i: j for j, i in enumerate(indices)}
        groups = [[local[i] for i in group] for group in self.groups if group[0] in local]
        return PackingProblem(groups, [self.demands[i] for i in indices], self.free,
                              {local[i]: self.qubo.linear[i] for i in indices}, quadratic={
                                  (local[i], local[j]): cost for (i, j), cost in self.qubo.quadratic.items()
                                  if i in local and j in local})

    def cx_per_draw(self, layers):
        # Pair penalties vanish in the reachable space. The remaining CX are
        # from ancilla-free mixer rotations, with 2**k CX for k > 0 controls.
        degrees = Counter(i for edge in self.qubo.quadratic for i in edge)
        return layers * sum(2 ** k for k in degrees.values())

    def fits(self, indices):
        if len({self.owners[i] for i in indices}) != len(indices):
            return False
        used = Counter()
        for i in indices:
            for key, amount in self.demands[i].items():
                used[key] += amount
                if used[key] > self.free[key] + EPSILON:
                    return False
        return True

    def rank(self, indices):
        # Candidate coefficients rank by SFC count, then by incremental power.
        return sum(self.qubo.linear[i] for i in indices), indices

    def greedy(self, budget=None):
        chosen = ()
        for i in sorted(self.qubo.variables, key=self.qubo.linear.__getitem__):
            if budget is not None and budget.expired:
                break
            proposal = tuple(sorted((*chosen, i)))
            if self.fits(proposal):
                chosen = proposal
        return chosen

    def branch_and_bound(self, budget, incumbent=()):
        """Keep a feasible incumbent and certify it only after a complete search."""
        groups = [sorted(group, key=self.qubo.linear.__getitem__) for group in self.groups]
        lower_bounds = [0.0] * (len(groups) + 1)
        for depth in reversed(range(len(groups))):
            lower_bounds[depth] = lower_bounds[depth + 1] + min(0.0, self.qubo.linear[groups[depth][0]])
        best = self.rank(incumbent)

        def visit(depth, selected, score):
            nonlocal best
            budget.check()
            if score + lower_bounds[depth] > best[0] + 1e-12:
                return
            best = min(best, self.rank(selected))
            if depth == len(groups):
                return
            for i in groups[depth]:
                proposal = tuple(sorted((*selected, i)))
                if self.fits(proposal):
                    visit(depth + 1, proposal, score + self.qubo.linear[i])
            visit(depth + 1, selected, score)

        try:
            visit(0, (), 0.0)
        except TimeoutError:
            return best[1], False
        return best[1], True

    def beam_search(self, budget, width, incumbent):
        """Expand feasible packs, retaining several alternatives for each prefix."""
        beam, best = [()], self.rank(incumbent)
        # Explore requests with fewer choices first. The beam always includes
        # the option of deferring a request for a more compatible combination.
        for group in sorted(self.groups, key=len):
            next_beam = []
            for selected in beam:
                if budget.expired:
                    return best[1]
                next_beam.append(self.rank(selected))
                for i in group:
                    proposal = tuple(sorted((*selected, i)))
                    if self.fits(proposal):
                        rank = self.rank(proposal)
                        next_beam.append(rank)
                        best = min(best, rank)
            beam = [selected for _, selected in sorted(next_beam)[:width]]
        return best[1]

    def qaoa(self, settings, seed, budget, stats, incumbent):
        sampler_budget = budget.fraction(settings['sampling_budget_fraction'])
        started = time.perf_counter()
        result = qaoa_sample(self.qubo, settings, seed, sampler_budget, preserve_conflicts=True)
        width = len(self.demands)
        stats['repacking_qaoa_wall_ms'] += (time.perf_counter() - started) * 1000
        stats['repacking_qaoa_calls'] += 1
        stats['repacking_qaoa_sampled_calls'] += int(bool(result.samples))
        stats['repacking_qaoa_variables'] += width
        stats['optimizer_evaluations'] += result.metadata.get('optimizer_evaluations', 0)
        shots = result.metadata.get('shots', 0)
        stats['sampled_shots'] += shots
        if shots:
            gates = self.cx_per_draw(settings['layers'])
            stats['peak_logical_qubits'] = max(stats['peak_logical_qubits'], width)
            stats['cx_per_round'] += gates
            stats['sampled_cx'] += gates * shots
        best = self.rank(incumbent)
        has_nonempty_sample = False
        for sample in result.samples:
            if budget.expired:
                break
            selected = tuple(i for i, bit in enumerate(sample.bits) if bit)
            stats['repacking_qaoa_shots'] += sample.occurrences
            if self.fits(selected):
                has_nonempty_sample |= bool(selected)
                stats['repacking_qaoa_feasible_shots'] += sample.occurrences
                rank = self.rank(selected)
                if rank < best:
                    stats['qaoa_score_improvements'] += int(rank[0] < best[0] - 1e-12)
                    best = rank
                    stats['repacking_qaoa_improved_packs'] += 1
        return best[1], has_nonempty_sample

    def solve_components(self, backend, settings, seed, budget, stats, incumbent, *, beam_width=32):
        """Solve independent components sequentially with one shared allowance."""
        parts = self.components(budget)
        subproblems = [(indices, self.split(indices)) for indices in parts]
        quantum = [indices for indices, part in subproblems if backend == 'qaoa' and len(part.groups) > 1
                   and len(indices) <= settings['max_variables']]
        quantum_left = len(quantum)
        evals_left, shots_left = settings['evaluations'], settings['shots']
        chosen = set(incumbent)
        complete = True
        for position, (indices, part) in enumerate(subproblems):
            if budget.expired:
                return tuple(sorted(chosen)), False
            warm = tuple(j for j, i in enumerate(indices) if i in chosen)
            if backend == 'exact' or len(part.groups) == 1:
                local, finished = part.branch_and_bound(budget, warm)
                complete &= finished
            elif indices in quantum:
                evaluations = (evals_left + quantum_left - 1) // quantum_left
                shots = (shots_left + quantum_left - 1) // quantum_left
                quantum_left -= 1
                evals_left -= evaluations
                shots_left -= shots
                local = warm
                if evaluations and shots:
                    local, _ = part.qaoa({**settings, 'evaluations': evaluations, 'shots': shots},
                                         seed + 97 * position, budget.fraction(1 / (quantum_left + 1)),
                                         stats, warm)
            else:
                if backend == 'qaoa':
                    stats['size_limited_components'] += 1
                local = part.beam_search(budget, beam_width, warm)
            chosen.difference_update(indices)
            chosen.update(indices[i] for i in local)
        return tuple(sorted(chosen)), complete


class ProbePacking(PackingProblem):
    def __init__(self, substrate, candidate_groups):
        self.allocations = []
        groups, demands, free = [], [], []
        resources = {}
        for group in candidate_groups:
            indices = []
            for allocation in group:
                indices.append(len(self.allocations))
                self.allocations.append(allocation)
                demand = {}
                for kind, amounts, used, capacity in (
                    ('cpu', allocation.cpu, substrate.cpu, lambda h: substrate.graph.nodes[h]['cpu']),
                    ('memory', allocation.memory, substrate.memory, lambda h: substrate.graph.nodes[h]['memory_gb']),
                    ('bandwidth', allocation.bandwidth, substrate.bandwidth,
                     lambda e: substrate.graph.edges[e]['capacity_mbps']),
                ):
                    for resource, value in amounts.items():
                        key = kind, resource
                        if key not in resources:
                            limit = capacity(resource)
                            if limit is None:
                                continue
                            resources[key] = len(free)
                            free.append(limit - used[resource])
                        demand[resources[key]] = value
                demands.append(demand)
            if indices:
                groups.append(indices)
        powers = [max(0.0, incremental_placement_power(substrate, allocation))
                  for allocation in self.allocations]
        scale = max(1.0, sum(powers))
        linear = {i: -1.0 + 0.25 * power / scale for i, power in enumerate(powers)}
        self.resources = list(resources)
        super().__init__(groups, demands, free, linear)

    def exact(self, budget, incumbent=(), stats=None):
        if not self.allocations:
            return ()
        started = time.perf_counter()
        try:
            best, complete = self.branch_and_bound(budget, incumbent)
            if not complete:
                raise TimeoutError('Decision budget exhausted')
            return best
        finally:
            if stats is not None:
                stats['repacking_exact_calls'] += 1
                stats['repacking_exact_wall_ms'] += (time.perf_counter() - started) * 1000

    def solve(self, backend, settings, threshold, seed, budget, stats):
        width = len(self.allocations)
        if not width:
            return ()
        if backend == 'qaoa_components' and width >= threshold:
            incumbent = self.greedy(budget)
            chosen, _ = self.solve_components('qaoa', settings, seed, budget, stats, incumbent)
            return chosen if self.fits(chosen) else incumbent
        if (backend != 'qaoa_sim' or width < threshold or width > settings['max_variables']
                or not self.shared_conflicts):
            return self.exact(budget, stats=stats)
        chosen = self.greedy()
        chosen, sampled = self.qaoa(settings, seed, budget, stats, chosen)
        if not sampled:
            stats['repacking_qaoa_fallbacks'] += 1
            if not budget.expired:
                return self.exact(budget, incumbent=chosen, stats=stats)
        return chosen
