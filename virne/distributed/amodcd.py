"""A-MODCD Algorithm III.1 on the distributed simulator's residual topology."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import nsmallest
from itertools import pairwise

import networkx as nx

from virne.distributed.amodcd_forecast import DemandForecaster, HORIZON
from virne.distributed.model import Allocation, EPSILON, edge_key
from virne.distributed.validation import EmbeddingValidator


@dataclass(frozen=True, slots=True)
class Route:
    nodes: list[str]
    links: tuple[tuple[tuple[str, str], float | None], ...]
    delay_ms: float


@dataclass(frozen=True, slots=True)
class Candidate:
    host: str
    latency_score: float
    forward: Route
    backward: Route | None = None
    deployability: int = 0


def select_pareto(candidates, latency_weight):
    """Maximize the paper's normalized score over the nondominated candidates."""
    frontier = []
    best_deployability = -1
    for candidate in sorted(candidates, key=lambda c: (c.latency_score, -c.deployability, c.host)):
        if candidate.deployability > best_deployability:
            frontier.append(candidate)
            best_deployability = candidate.deployability
    first, last = frontier[0], frontier[-1]
    delay_span = last.latency_score - first.latency_score
    deployability_span = last.deployability - first.deployability

    def score(candidate):
        delay = (candidate.latency_score - first.latency_score) / delay_span if delay_span else 0
        deployability = ((candidate.deployability - first.deployability) / deployability_span
                         if deployability_span else 0)
        return latency_weight * (1 - delay) + (1 - latency_weight) * deployability

    return max(frontier, key=score)


class AmodcdSolver(EmbeddingValidator):
    def __init__(self, config, substrate):
        super().__init__(config)
        self.options = config['amodcd']
        self.graph = substrate.graph
        self.host_domain = {host: self.graph.nodes[host]['dc'] for host in substrate.servers}
        self.host_capacity = {host: (self.graph.nodes[host]['cpu'], self.graph.nodes[host]['memory_gb'])
                              for host in substrate.servers}
        self.hosts = defaultdict(list)
        for host, dc in self.host_domain.items():
            self.hosts[dc].append(host)
        self.host_ports = {host: next(iter(self.graph[host])) for host in substrate.servers}
        self.switches = self.graph.subgraph(node for node in self.graph if node not in self.host_domain)
        self.route_endpoints = set(self.host_ports.values()) | {n for n in self.switches if n.startswith('wan/')}
        self.access_links = {host: self._describe([host, port]) for host, port in self.host_ports.items()}
        self.forecaster = DemandForecaster(config, substrate.graph)
        self.observe_arrival = self.forecaster.observe_arrival
        self.static_routes = lru_cache(maxsize=len(self.route_endpoints))(self._static_routes)
        self.stats = Counter(amodcd_projected_candidates=0, amodcd_forecast_tradeoff_steps=0)

    def _describe(self, nodes):
        links = []
        delay = 0.0
        for source, target in pairwise(nodes):
            attrs = self.graph.edges[source, target]
            links.append((edge_key(source, target), attrs['capacity_mbps']))
            delay += attrs['latency_ms']
        return Route(nodes, tuple(links), delay)

    def _static_routes(self, source):
        paths = nx.single_source_dijkstra_path(self.switches, source, weight='latency_ms')
        return {target: self._describe(path) for target, path in paths.items() if target in self.route_endpoints}

    @staticmethod
    def _communication_score(substrate, draft, route, demand):
        cost = 0.0
        for edge, capacity in route.links:
            if capacity is None:
                continue
            available = capacity - substrate.bandwidth[edge] - draft.bandwidth.get(edge, 0)
            if available + EPSILON < demand:
                return None
            cost += demand / max(available, EPSILON)
        return cost

    def _routes(self, substrate, draft, source, targets, demand):
        # Hosts are leaves. Hosts on the same switch share the middle of each path.
        start = self.access_links.get(source)
        start_cost = self._communication_score(substrate, draft, start, demand) if start else 0.0
        port = self.host_ports.get(source, source)
        static = None
        detours = None
        for target in targets:
            if target == source:
                yield target, Route([source], (), 0.0), 0.0
                continue
            end = self.access_links.get(target)
            end_cost = self._communication_score(substrate, draft, end, demand) if end else 0.0
            if start_cost is None or end_cost is None:
                continue
            if static is None:
                static = self.static_routes(port)
            target_port = self.host_ports.get(target, target)
            core = static[target_port]
            score = self._communication_score(substrate, draft, core, demand)
            if score is None:
                if detours is None:
                    residual = self._routing_view(substrate, draft, demand).subgraph(self.switches)
                    detours = nx.single_source_dijkstra_path(residual, port, weight='latency_ms')
                if target_port not in detours:
                    continue
                core = self._describe(detours[target_port])
                score = self._communication_score(substrate, draft, core, demand)
            nodes, links, delay = core.nodes, core.links, core.delay_ms
            if start is not None:
                nodes = [source, *nodes]
                links = start.links + links
                delay += start.delay_ms
            if end is not None:
                nodes = [*nodes, target]
                links += end.links
                delay += end.delay_ms
            yield target, Route(nodes, links, delay), start_cost + score + end_cost

    def _eligible(self, substrate, draft, vnf, hosts):
        result = {}
        for host in hosts:
            if not self.settings['allow_colocation'] and host in draft.cpu:
                continue
            cpu, memory = self.host_capacity[host]
            cpu -= substrate.cpu[host] + draft.cpu.get(host, 0)
            memory -= substrate.memory[host] + draft.memory.get(host, 0)
            if cpu + EPSILON >= vnf.cpu and memory + EPSILON >= vnf.memory_gb:
                result[host] = cpu, memory
        return result

    def _connections(self, substrate, request, draft, index, targets):
        if self.budget is not None:
            self.budget.check()
        source = request.ingress if index == 0 else draft.placement[index - 1]
        demand = request.bandwidths[index]
        returning = request.return_to_ingress and index + 1 == len(request.vnfs)
        for host, forward, score in self._routes(substrate, draft, source, targets, demand):
            backward = None
            if returning:
                # The forward and return segments can compete for the same uplink.
                hold = Allocation(request.id, bandwidth=draft.bandwidth.copy())
                hold.reserve_path(index, forward.nodes, demand)
                path = next(self._routes(substrate, hold, host, (request.ingress,), request.bandwidths[-1]), None)
                if path is None:
                    continue
                _, backward, backward_score = path
                score += backward_score
            yield Candidate(host, score, forward, backward)

    def _reserve(self, draft, request, index, candidate):
        draft.reserve_server(index, candidate.host, request.vnfs[index])
        draft.reserve_path(index, candidate.forward.nodes, request.bandwidths[index])
        draft.latency_ms += candidate.forward.delay_ms
        source_dc = self.host_domain.get(candidate.forward.nodes[0])
        if source_dc is not None and source_dc != self.host_domain[candidate.host]:
            draft.inter_dc_virtual_links += 1
        if candidate.backward is not None:
            draft.reserve_path(index + 1, candidate.backward.nodes, request.bandwidths[-1])
            draft.latency_ms += candidate.backward.delay_ms

    def _shortlist(self, substrate, request, draft, index, hosts):
        vnf = request.vnfs[index]
        eligible = self._eligible(substrate, draft, vnf, hosts)
        if not eligible:
            return [], 'compute'
        groups = defaultdict(list)
        reason = 'bandwidth'
        for candidate in self._connections(substrate, request, draft, index, eligible):
            latency = draft.latency_ms + candidate.forward.delay_ms
            if candidate.backward is not None:
                latency += candidate.backward.delay_ms
            if request.max_latency_ms is not None and latency > request.max_latency_ms + EPSILON:
                reason = 'latency'
                continue
            cpu, memory = eligible[candidate.host]
            computation = vnf.cpu / (cpu + EPSILON) + vnf.memory_gb / (memory + EPSILON)
            groups[self.host_domain[candidate.host]].append(
                replace(candidate, latency_score=candidate.latency_score + computation))
        return [candidate for group in groups.values()
                for candidate in nsmallest(self.options['candidates_per_dc'], group,
                                           key=lambda c: (c.latency_score, c.host))], reason

    def _greedy_embed(self, substrate, request, hosts):
        """Pack one projected chain in order, preferring just-sufficient servers."""
        draft = Allocation(request.id, latency_ms=len(request.vnfs) * request.processing_delay_ms)
        for index, vnf in enumerate(request.vnfs):
            eligible = self._eligible(substrate, draft, vnf, hosts)

            def slack(host):
                cpu, memory = eligible[host]
                cpu_capacity, memory_capacity = self.host_capacity[host]
                return (cpu - vnf.cpu) / cpu_capacity + (memory - vnf.memory_gb) / memory_capacity, host

            targets = sorted(eligible, key=slack)
            candidate = next(self._connections(substrate, request, draft, index, targets), None)
            if candidate is None:
                return None
            self._reserve(draft, request, index, candidate)
        return draft

    def _deployability(self, substrate, request, draft, index, candidate, forecasts):
        view = substrate.fork()
        # The test includes bandwidth and compute already claimed by the prefix.
        tentative = replace(draft, placement=draft.placement.copy(), paths=draft.paths.copy(),
                            cpu=draft.cpu.copy(), memory=draft.memory.copy(), bandwidth=draft.bandwidth.copy())
        self._reserve(tentative, request, index, candidate)
        view.commit(tentative)
        dc = self.host_domain[candidate.host]
        count = 0
        for probe in forecasts[dc]:
            allocation = self._greedy_embed(view, probe, self.hosts[dc])
            if allocation is not None:
                view.commit(allocation)
                count += 1
        return count

    def _select(self, substrate, request, draft, index, candidates, forecasts):
        scored = []
        for candidate in sorted(candidates, key=lambda c: (c.latency_score, c.host)):
            deployability = self._deployability(substrate, request, draft, index, candidate, forecasts)
            self.stats['amodcd_projected_candidates'] += 1
            scored.append(replace(candidate, deployability=deployability))
            # A full forecast fit dominates all later candidates with higher latency.
            if deployability == HORIZON:
                break
        chosen = select_pareto(scored, self.options['latency_weight'])
        self.stats['amodcd_forecast_tradeoff_steps'] += int(chosen.latency_score > scored[0].latency_score)
        return chosen

    def solve(self, substrate, request, budget=None):
        self.budget = budget
        forecasts = self.forecaster.predict()
        domains = set(self.hosts)
        reasons = {'compute'}
        while domains:
            available = domains
            selected_dc = None
            draft = Allocation(request.id, latency_ms=len(request.vnfs) * request.processing_delay_ms)
            for index in range(len(request.vnfs)):
                hosts = (host for dc in sorted(available) for host in self.hosts[dc])
                candidates, reason = self._shortlist(substrate, request, draft, index, hosts)
                if not candidates:
                    reasons.add(reason)
                    break
                candidate = self._select(substrate, request, draft, index, candidates, forecasts)
                self._reserve(draft, request, index, candidate)
                if self.settings['scope'] == 'single_dc':
                    selected_dc = self.host_domain[candidate.host]
                    available = {selected_dc}
            else:
                return draft, None
            if selected_dc is None:
                break
            # If the chosen DC cannot finish the chain, retry another eligible DC.
            domains.remove(selected_dc)
        return None, next(reason for reason in ('latency', 'bandwidth', 'compute') if reason in reasons)
