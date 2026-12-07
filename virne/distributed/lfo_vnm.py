"""Priority-aware Lagrangian fish swarm for Luo et al. (Computer Networks 2025)."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
import random
import time

import networkx as nx

from virne.distributed.migration import MigrationRejected, RateLimitedMigrationPlanner, score_plan
from virne.distributed.model import EPSILON, edge_key


@dataclass(frozen=True)
class Projection:
    costs: tuple
    cpu_slack: dict
    memory_slack: dict
    bandwidth_excess: float

    @property
    def feasible(self):
        return (self.bandwidth_excess <= EPSILON and max(self.cpu_slack.values(), default=0) <= EPSILON
                and max(self.memory_slack.values(), default=0) <= EPSILON)


class FishSwarm:
    """A fish assigns one target per selected VNF. Coordinates are categorical."""

    def __init__(self, substrate, rows, policy, rng, budget, stats):
        self.substrate, self.rows, self.policy = substrate, rows, policy
        self.rng, self.budget, self.stats = rng, budget, stats
        self.cpu_prices, self.memory_prices = Counter(), Counter()
        self.projections, self.front = {}, {}

    def project(self, position):
        cached = self.projections.get(position)
        if cached is not None:
            return cached
        self.budget.check()
        cpu, memory, bandwidth = Counter(), Counter(), Counter()
        costs = [0.0, 0.0, 0.0]
        for row, coordinate in zip(self.rows, position):
            plan, delta = row[coordinate]
            vnf = plan.request.vnfs[plan.vnf_index]
            cpu[plan.source] -= vnf.cpu
            cpu[plan.target] += vnf.cpu
            memory[plan.source] -= vnf.memory_gb
            memory[plan.target] += vnf.memory_gb
            bandwidth.subtract(plan.old.bandwidth)
            bandwidth.update(plan.new.bandwidth)
            for i, value in enumerate(delta):
                costs[i] += value
        s = self.substrate
        cpu_slack = {h: (s.cpu[h] + delta) / s.graph.nodes[h]['cpu'] - 1 for h, delta in cpu.items()}
        mem_slack = {h: (s.memory[h] + delta) / s.graph.nodes[h]['memory_gb'] - 1 for h, delta in memory.items()}
        excess = sum(max(0.0, (s.bandwidth[e] + delta) / capacity - 1)
                     for e, delta in bandwidth.items() if (capacity := s.graph.edges[e]['capacity_mbps']) is not None)
        projection = Projection(tuple(costs), cpu_slack, mem_slack, excess)
        self.projections[position] = projection
        self.stats['lfo_fitness_evaluations'] += 1
        if projection.feasible:
            self.remember(position, projection.costs)
        else:
            self.stats['lfo_relaxed_infeasible'] += 1
        return projection

    def remember(self, position, costs):
        if any(all(a <= b for a, b in zip(old, costs)) for old in self.front.values()):
            return
        dominated = [p for p, old in self.front.items() if all(a <= b for a, b in zip(costs, old))]
        for p in dominated:
            del self.front[p]
        self.front[position] = costs

    def fitness(self, position):
        projection = self.project(position)
        penalty = sum(prices[h] * max(0.0, slack) for values, prices in (
            (projection.cpu_slack, self.cpu_prices), (projection.memory_slack, self.memory_prices))
                      for h, slack in values.items())
        return projection.bandwidth_excess, sum(projection.costs) + penalty

    def move(self, current, target, step):
        changed = [i for i, (a, b) in enumerate(zip(current, target)) if a != b]
        directions = set(self.rng.sample(changed, min(step, len(changed))))
        return tuple(target[i] if i in directions else value for i, value in enumerate(current))

    def walk(self, current, radius):
        directions = set(self.rng.sample(range(len(current)), radius))
        return tuple(self.rng.randrange(len(row)) if i in directions else current[i]
                     for i, row in enumerate(self.rows))

    def search(self):
        # Eq. (46)-(47) in units of changed target choices, rather than server IDs.
        width = len(self.rows)
        population = [(0,) * width] + [tuple(self.rng.randrange(len(row)) for row in self.rows)
                                       for _ in range(self.policy['population'] - 1)]
        try:
            for iteration in range(self.policy['iterations']):
                fraction = 1 - iteration / max(1, self.policy['iterations'] - 1)
                visual = max(1, round(1 + (width - 1) * fraction))
                step = max(1, round(1 + (width // 2 - 1) * fraction))
                next_population = []
                for fish in population:
                    self.budget.check()
                    neighbors = [p for p in population if 0 < sum(a != b for a, b in zip(fish, p)) <= visual]
                    # Prey samples the neighborhood. Follow and swarm move toward
                    # the strongest neighbor and the categorical center respectively.
                    proposals = [self.move(fish, self.walk(fish, visual), step)]
                    if neighbors:
                        proposals.append(self.move(fish, min(neighbors, key=self.fitness), step))
                        if len(neighbors) / len(population) < self.policy['crowding_threshold']:
                            center = tuple(Counter(values).most_common(1)[0][0] for values in zip(*neighbors))
                            proposals.append(self.move(fish, center, step))
                    proposal = min(proposals, key=self.fitness)
                    next_population.append(proposal if self.fitness(proposal) < self.fitness(fish)
                                           else self.walk(fish, step))
                population = next_population
                best = self.project(min(population, key=self.fitness))
                factor = self.policy['penalty_step'] * self.policy['penalty_base'] * (
                    1 + self.policy['penalty_growth'] * iteration)
                for slacks, prices in ((best.cpu_slack, self.cpu_prices), (best.memory_slack, self.memory_prices)):
                    for host, slack in slacks.items():
                        price = max(0.0, prices[host] + factor * slack)
                        self.stats['lfo_dual_updates'] += int(abs(price - prices[host]) > EPSILON)
                        prices[host] = price
        except TimeoutError:
            pass  # Retain feasible incumbents found before the deadline.
        self.stats['lfo_pareto_solutions'] = len(self.front)
        return min(self.front, key=lambda p: (sum(self.front[p]), p), default=None)


class LfoVnmPlanner(RateLimitedMigrationPlanner):
    cost_limit_reason = 'lfo_cost_limit'

    def __init__(self, config, substrate, profiles):
        super().__init__(config, profiles, config['migration']['lfo'])
        self.rng = random.Random(config['experiment']['seed'] + 6_000_041)
        self.by_dc = defaultdict(list)
        for host in substrate.servers:
            self.by_dc[substrate.graph.nodes[host]['dc']].append(host)
        self.hops = {}
        self.connectivity = {}
        for hosts in self.by_dc.values():
            for host in hosts:
                paths = nx.single_source_shortest_path_length(substrate.graph, host)
                self.hops[host] = {h: paths[h] for h in hosts if h in paths}
                total = sum(self.hops[host].values())
                self.connectivity[host] = (len(self.hops[host]) - 1) / total if total else 1.0

    def skip_reason(self, now):
        return 'lfo_rate_limit' if self.available_cost(now) <= EPSILON else None

    def overload(self, substrate, host):
        attrs = substrate.graph.nodes[host]
        return max(substrate.cpu[host] / attrs['cpu'], substrate.memory[host] / attrs['memory_gb'])

    def node_priorities(self, substrate):
        graph = substrate.graph
        cpu = {h: substrate.cpu[h] / graph.nodes[h]['cpu'] for h in substrate.servers}
        memory = {h: substrate.memory[h] / graph.nodes[h]['memory_gb'] for h in substrate.servers}
        average_cpu = sum(cpu.values()) / len(cpu)
        average_mem = sum(memory.values()) / len(memory)
        result = {}
        for host in substrate.servers:
            links = [(edge_key(host, n), graph.edges[host, n]['capacity_mbps']) for n in graph.neighbors(host)]
            capacity = sum(cap for _, cap in links if cap is not None)
            bw_free = (1 - sum(substrate.bandwidth[e] for e, _ in links) / capacity
                       if capacity and all(cap is not None for _, cap in links) else 1.0)
            residual = (2 - cpu[host] - memory[host] + bw_free) / 3
            balance = 1 - abs(cpu[host] - average_cpu) - abs(memory[host] - average_mem)
            result[host] = (residual + balance + self.connectivity[host]) / 3
        return result

    def _sources(self, substrate, lookup, now, last_completed):
        hot = {h for h in substrate.servers if self.overload(substrate, h) > self.policy['overload_threshold']}
        if not hot:
            return []
        max_bw = max((max(lookup[rid].bandwidths) for rid in substrate.active), default=0.0)
        by_source = defaultdict(list)
        for rid, allocation in substrate.active.items():
            if now - last_completed.get(rid, -float('inf')) < self.settings['cooldown_s']:
                continue
            request = lookup[rid]
            bw_priority = 1 - max(request.bandwidths) / max_bw if max_bw else 1.0
            delay_priority = (1 - allocation.latency_ms / request.max_latency_ms
                              if request.max_latency_ms is not None else 1.0)
            priority = (bw_priority + delay_priority + 1 / len(request.vnfs)) / 3
            for index, host in allocation.placement.items():
                if host in hot:
                    vnf = request.vnfs[index]
                    attrs = substrate.graph.nodes[host]
                    contribution = max(vnf.cpu / attrs['cpu'], vnf.memory_gb / attrs['memory_gb'])
                    traffic = max(request.bandwidths[index:index + 2])
                    by_source[host].append((-contribution, -traffic, -priority, rid, index, host))
        # Try the dominant VNF of each overloaded server, ordered by SFC
        # priority, before checking the less demanding VNFs on that server.
        entries = [(rank, priority, rid, index, host)
                   for candidates in by_source.values()
                   for rank, (_, _, priority, rid, index, host) in enumerate(sorted(candidates))]
        return sorted(entries)

    def _route_cost(self, substrate, request, allocation):
        graph = substrate.graph
        delay_reference = self.settings['objective']['latency_reference_ms']
        total = 0.0
        for segment, path in allocation.paths.items():
            demand = request.bandwidths[segment]
            for u, v in pairwise(path):
                attrs = graph.edges[u, v]
                capacity = attrs['capacity_mbps']
                # Physical distances are unavailable. One hop stands for a unit of distance.
                total += ((demand / capacity if capacity is not None else 0.0)
                          + 1 + attrs['latency_ms'] / delay_reference) / 3
        return total

    def _costs(self, substrate, plan):
        objective = self.settings['objective']
        return (objective['migration_weight'] * plan.cost,
                objective['latency_weight'] * (self._route_cost(substrate, plan.request, plan.new)
                                               - self._route_cost(substrate, plan.request, plan.old)),
                -objective['energy_weight'] * plan.energy_saving_j / objective['energy_reference_j'])

    def score(self, substrate, plan, fit=None):
        score_plan(substrate, plan, self.settings, server_energy_only=True)
        plan.gain = -sum(self._costs(substrate, plan))
        return plan.gain

    def embed_move(self, substrate, request, placement, old, index):
        return self.audit.evaluate_move(substrate, request, placement, old, index)

    def completion_reason(self, substrate, plan):
        threshold = self.policy['overload_threshold']
        if self.overload(substrate, plan.source) <= threshold or self.overload(substrate, plan.target) > threshold:
            return 'lfo_pressure_changed'
        # The overload trigger calls for relief even if any viable move costs energy.
        self.score(substrate, plan)
        return None

    def choose(self, substrate, lookup, now, last_completed, downtime, budget):
        started = time.perf_counter()
        rejected, stats = Counter(), Counter(lfo_rounds=1)
        available = self.available_cost(now)
        candidates, rows = 0, []
        used_sources, used_requests = set(), set()
        preparation = budget.fraction(0.75)
        self.audit.budget = preparation
        row = []
        try:
            sources = self._sources(substrate, lookup, now, last_completed)
            scores = self.node_priorities(substrate) if sources else {}
            for _, _, rid, index, source in sources:
                preparation.check()
                if rid in used_requests or source in used_sources:
                    continue
                row = []
                old = substrate.active[rid]
                request = lookup[rid]
                vnf = request.vnfs[index]
                targets = []
                for h, hops in self.hops[source].items():
                    if (h == source or (not self.audit.settings['allow_colocation'] and h in old.placement.values())
                            or self.overload(substrate, h) > self.policy['overload_threshold']):
                        continue
                    cpu, memory = self.headroom(substrate, h)
                    if (cpu + EPSILON >= vnf.cpu + self.settings['copy_cpu']
                            and memory + EPSILON >= vnf.memory_gb + self.settings['copy_buffer_mb'] / 1000):
                        targets.append((-scores[h], hops, h))
                for _, _, target in sorted(targets):
                    preparation.check()
                    if candidates >= self.settings['max_candidates'] or len(row) >= self.policy['targets_per_vnf']:
                        break
                    candidates += 1
                    try:
                        plan = self.make_plan(substrate, request, index, target)
                    except MigrationRejected as error:
                        rejected[str(error)] += 1
                        continue
                    if plan.cost > available + EPSILON:
                        rejected[self.cost_limit_reason] += 1
                    elif downtime.get(rid, 0) + plan.transfer.downtime_s > self.settings['downtime_budget_s'] + EPSILON:
                        rejected['downtime_budget'] += 1
                    else:
                        row.append((plan, self._costs(substrate, plan)))
                if row:
                    rows.append(row)
                    used_sources.add(source)
                    used_requests.add(rid)
                    row = []
                if len(rows) >= self.policy['vnfs_per_round'] or candidates >= self.settings['max_candidates']:
                    break
        except TimeoutError:
            rejected['planning_budget'] += 1
            if row:
                rows.append(row)
        finally:
            self.audit.budget = None
        stats['lfo_slots'] = len(rows)
        selected = FishSwarm(substrate, rows, self.policy, self.rng, budget, stats).search() if rows else None
        self.last_search = {'candidates': candidates, 'rejected_candidates': dict(rejected),
                            'wall_time_ms': (time.perf_counter() - started) * 1000, **stats}
        if selected is not None:
            # Only one move is reserved now. Replan the rest using the next live ledger.
            return rows[0][selected[0]][0]
        return min(rows[0], key=lambda option: sum(option[1]))[0] if rows else None
