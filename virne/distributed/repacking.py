"""Rank single intra-DC moves by the number of recent SFCs that can fit together."""

from collections import Counter, defaultdict, deque
from dataclasses import replace
import time

from virne.distributed.fragmentation import can_fit, compute_matching, free_resources
from virne.distributed.hybrid.packing import ProbePacking
from virne.distributed.migration import MigrationRejected, RateLimitedMigrationPlanner
from virne.distributed.model import EPSILON
from virne.distributed.validation import EmbeddingValidator


class ChainRepackingPlanner(RateLimitedMigrationPlanner):
    cost_limit_reason = 'repacking_cost_limit'

    def __init__(self, config, substrate, profiles, *, observer=None):
        super().__init__(config, profiles, config['hybrid']['fragmentation'])
        self.qaoa = config['hybrid']['qaoa']
        self.seed = config['experiment']['seed']
        self.observer = observer
        self.by_dc = defaultdict(list)
        for host in substrate.servers:
            self.by_dc[substrate.graph.nodes[host]['dc']].append(host)
        self.history = defaultdict(lambda: deque(maxlen=4 * self.policy['max_probes']))
        # Two compute matchings per probe and one shortest path per segment.
        probe_config = {'solver': {**config['solver'], 'name': 'best_fit', 'k_paths': 1}}
        self.probe_audit = EmbeddingValidator(probe_config)

    def observe(self, request, now, decision, accepted_dc):
        if accepted_dc is not None:
            self.history[accepted_dc].append((now, request, False))
        elif decision.get('final_reason') == 'compute' and decision.get('compute_status') == 'compute_fragmentation':
            self.history[decision['fragmented_dc']].append((now, request, True))

    def _pressured_dcs(self, now):
        ranks = []
        for dc, samples in self.history.items():
            while samples and now - samples[0][0] > self.policy['history_s']:
                samples.popleft()
            failures = sum(failed for _, _, failed in samples)
            if failures >= self.policy['min_failures']:
                ranks.append((-failures, dc))
        return sorted(ranks)

    def skip_reason(self, now):
        if self.available_cost(now) <= EPSILON:
            return 'repacking_rate_limit'
        if not self._pressured_dcs(now):
            return 'no_fragmentation_pressure'
        return None

    def _probes(self, dc, free):
        records = list(reversed(self.history[dc]))
        limit = self.policy['max_probes']
        blocked = [r for _, r, failed in records if failed]
        other = [r for _, r, failed in records if not failed]
        ordered = blocked[:limit // 2] + other + blocked[limit // 2:]
        # These probe copies may have the same demands as a live SFC.
        # Use isolated IDs and leave the original ledger entries in place.
        probes = [replace(r, id=-(i + 2)) for i, r in enumerate(ordered[:limit])]
        failed_ids = {r.id for r in blocked}
        witnessed = [probe for source, probe in zip(ordered, probes)
                     if source.id in failed_ids and len(compute_matching(probe, free)) == len(probe.vnfs) - 1
                     and sum(c for c, _ in free.values()) + EPSILON >= sum(v.cpu for v in probe.vnfs)
                     and sum(m for _, m in free.values()) + EPSILON >= sum(v.memory_gb for v in probe.vnfs)]
        return probes, witnessed

    def _candidate_moves(self, substrate, lookup, dc, free, witnessed, now, last_completed, budget):
        graph = substrate.graph
        settings = self.settings
        copy_cpu = settings['copy_cpu']
        buffer = settings['copy_buffer_mb'] / 1000.0
        ranked = []
        for rid, allocation in substrate.active.items():
            if now - last_completed.get(rid, -float('inf')) < settings['cooldown_s']:
                continue
            hosts_in_chain = set(allocation.placement.values())
            for index, source in allocation.placement.items():
                if source not in free:
                    continue
                budget.check()
                src_cpu, src_mem = free[source]
                if src_cpu + EPSILON < copy_cpu or src_mem + EPSILON < buffer:
                    continue
                vnf = lookup[rid].vnfs[index]
                expanded = src_cpu + vnf.cpu, src_mem + vnf.memory_gb
                improved = [r for r in witnessed
                            if any(can_fit(v, expanded) and not can_fit(v, free[source]) for v in r.vnfs)]
                if not improved:
                    continue
                targets = []
                for target in self.by_dc[dc]:
                    if target in hosts_in_chain:
                        continue
                    cpu, mem = free[target]
                    if cpu + EPSILON < vnf.cpu + copy_cpu or mem + EPSILON < vnf.memory_gb + buffer:
                        continue
                    crossing = graph.nodes[source]['rack'] != graph.nodes[target]['rack']
                    idle = substrate.cpu[target] <= EPSILON and substrate.memory[target] <= EPSILON
                    targets.append((crossing, idle, cpu - vnf.cpu, target))
                for crossing, idle, remainder, target in sorted(targets)[:3]:
                    ranked.append((-len(improved), idle, crossing, self.profiles[rid, index].state_mb,
                                   remainder, rid, index, source, target, improved))

        for _, _, _, _, _, rid, index, source, target, improved in sorted(ranked)[:8 * self.policy['max_plans']]:
            budget.check()
            vnf = lookup[rid].vnfs[index]
            cpu, mem = free[source]
            dst_cpu, dst_mem = free[target]
            projected = {**free, source: (cpu + vnf.cpu, mem + vnf.memory_gb),
                         target: (dst_cpu - vnf.cpu, dst_mem - vnf.memory_gb)}
            if any(len(compute_matching(r, projected)) == len(r.vnfs) for r in improved):
                yield rid, index, target

    def build_packing(self, substrate, dc, probes, budget):
        graph = substrate.graph
        hosts = sorted(self.by_dc[dc], key=lambda host: (
            substrate.cpu[host] <= EPSILON, -substrate.cpu[host] / graph.nodes[host]['cpu'], host))
        free = free_resources(substrate, hosts)
        candidates = []
        for index, probe in enumerate(probes):
            budget.check()
            primary = compute_matching(probe, free)
            group = []
            if len(primary) == len(probe.vnfs):
                used = set(primary.values())
                # Spread alternate placements for similar demands over different servers.
                offset = index % len(hosts)
                rotated = hosts[offset:] + hosts[:offset]
                alternate = {h: free[h] for h in sorted(rotated, key=lambda host: host in used)}
                for placement in (primary, compute_matching(probe, alternate)):
                    if group and group[0].placement == placement:
                        continue
                    allocation, _ = self.probe_audit.evaluate(substrate, probe, placement)
                    if allocation is not None:
                        group.append(allocation)
            candidates.append(group)
        return ProbePacking(substrate, candidates)

    def score(self, substrate, plan, fit=None):
        super().score(substrate, plan, fit)
        if plan.repacking_probes:
            plan.gain += plan.repacking_probe_gain / plan.repacking_probes
        return plan.gain

    def choose(self, substrate, lookup, now, last_completed, downtime, budget):
        started = time.perf_counter()
        rejected, stats = Counter(), Counter()
        candidates = 0
        best = None
        self.audit.budget = self.probe_audit.budget = budget
        try:
            cap = self.available_cost(now)
            if cap <= EPSILON:
                return None
            for _, dc in self._pressured_dcs(now):
                budget.check()
                free = free_resources(substrate, self.by_dc[dc])
                probes, witnessed = self._probes(dc, free)
                if not witnessed:
                    rejected['no_single_move_witness'] += 1
                    continue
                baseline = self.build_packing(substrate, dc, probes, budget)
                before = len(baseline.exact(budget, stats=stats))
                witnessed_ids = {probe.id for probe in witnessed}
                for rid, index, target in self._candidate_moves(
                        substrate, lookup, dc, free, witnessed, now, last_completed, budget):
                    if candidates >= min(self.policy['max_plans'], self.settings['max_candidates']):
                        return best
                    candidates += 1
                    try:
                        plan = self.make_plan(substrate, lookup[rid], index, target)
                    except MigrationRejected as error:
                        rejected[str(error)] += 1
                        continue
                    if plan.cost > cap + EPSILON:
                        rejected['repacking_cost_limit'] += 1
                        continue
                    if downtime.get(rid, 0) + plan.transfer.downtime_s > self.settings['downtime_budget_s'] + EPSILON:
                        rejected['downtime_budget'] += 1
                        continue
                    after = substrate.without_request(rid)
                    after.commit(plan.new)
                    packing = self.build_packing(after, dc, probes, budget)
                    if (len(packing.groups) <= before
                            or not witnessed_ids.intersection(a.request_id for a in packing.allocations)):
                        rejected['no_chain_recovery'] += 1
                        continue
                    if self.observer is not None:
                        self.observer(packing, now, dc, rid, index, target)
                    improvements = stats['repacking_qaoa_improved_packs']
                    selected = packing.solve(self.policy['backend'], self.qaoa, self.policy['min_qaoa_variables'],
                                             self.seed + 1_000_003 * int(now) + candidates, budget, stats)
                    if len(selected) <= before or not witnessed_ids.intersection(
                            packing.allocations[i].request_id for i in selected):
                        rejected['no_chain_recovery'] += 1
                        continue
                    plan.repacking_version = substrate.version
                    plan.repacking_probes = len(probes)
                    plan.repacking_probe_gain = len(selected) - before
                    plan.repacking_qaoa_improved = stats['repacking_qaoa_improved_packs'] > improvements
                    plan.gain += plan.repacking_probe_gain / plan.repacking_probes
                    if plan.gain <= self.settings['objective']['minimum_improvement']:
                        rejected['no_improvement'] += 1
                    elif best is None or plan.gain > best.gain:
                        best = plan
                if best is not None:
                    break
        except TimeoutError:
            rejected['planning_budget'] += 1
        finally:
            self.audit.budget = self.probe_audit.budget = None
            self.last_search = {'candidates': candidates, 'rejected_candidates': dict(rejected),
                                'wall_time_ms': (time.perf_counter() - started) * 1000, 'repacking_rounds': 1,
                                **stats}
        return best
