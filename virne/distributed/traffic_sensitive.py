"""Dynamic segmental packing and greedy mapping from Mao et al. (ToN 2025)."""

from itertools import pairwise

import networkx as nx

from virne.distributed.model import Allocation, EPSILON, VNF
from virne.distributed.solver import HeuristicSolver


def pack_segments(request, capacities, allow_colocation):
    """Find the least expensive cuts in the ordered chain (DSP Algorithm 1)."""
    if not allow_colocation:
        return [(i, i + 1) for i in range(len(request.vnfs))]
    best = [None] * (len(request.vnfs) + 1)
    best[0] = (0.0, 0, 0)
    for stop in range(1, len(best)):
        cpu = memory = 0.0
        for start in range(stop - 1, -1, -1):
            vnf = request.vnfs[start]
            cpu += vnf.cpu
            memory += vnf.memory_gb
            if not any(cpu <= c + EPSILON and memory <= m + EPSILON for c, m in capacities):
                break
            if best[start] is not None:
                # Propagation is fixed in this simulator. Use offered bit rate
                # as the increasing cost of a transmitting internal flow.
                burden = request.bandwidths[start] if start else 0.0
                candidate = (best[start][0] + burden, best[start][1] + 1, start)
                if best[stop] is None or candidate < best[stop]:
                    best[stop] = candidate
    if best[-1] is None:
        return []
    segments = []
    stop = len(request.vnfs)
    while stop:
        start = best[stop][2]
        segments.append((start, stop))
        stop = start
    return list(reversed(segments))


def segment_demands(request, segments):
    return tuple(VNF(sum(v.cpu for v in request.vnfs[start:stop]),
                     sum(v.memory_gb for v in request.vnfs[start:stop])) for start, stop in segments)


def server_capacities(substrate, hosts):
    return {(substrate.graph.nodes[h]['cpu'], substrate.graph.nodes[h]['memory_gb']) for h in hosts}


class DspGmSolver(HeuristicSolver):
    """ICM tracks actual admissions and departures, including vacancies within the order."""

    def __init__(self, config):
        super().__init__(config)
        self.order = []
        self.vacancies = set()
        self.last_decision = {}

    def observe_completion(self, decision):
        if not decision['admitted']:
            return
        request_id, vacancy = decision['request_id'], decision.get('dsp_vacancy')
        if vacancy in self.vacancies:
            self.order[self.order.index(vacancy)] = request_id
            self.vacancies.remove(vacancy)
        else:
            self.order.append(request_id)

    def observe_departure(self, request_id):
        if request_id not in self.order:
            return
        self.vacancies.add(request_id)
        while self.order and self.order[-1] in self.vacancies:
            self.vacancies.remove(self.order.pop())
        while self.order and self.order[0] in self.vacancies:
            self.vacancies.remove(self.order.pop(0))

    def _neighbors(self, substrate):
        vacancy = self.rng.choice(sorted(self.vacancies)) if self.vacancies else None
        position = len(self.order) if vacancy is None else self.order.index(vacancy)
        before = substrate.active.get(self.order[position - 1]) if position else None
        after = substrate.active.get(self.order[position + 1]) if position + 1 < len(self.order) else None
        return vacancy, (before.placement[max(before.placement)] if before else None), (
            after.placement[0] if after else None)

    @staticmethod
    def _idle(substrate, host):
        return substrate.cpu[host] <= EPSILON and substrate.memory[host] <= EPSILON

    @staticmethod
    def _reserve_segment(trial, request, segment, host):
        for index in range(*segment):
            trial.reserve_server(index, host, request.vnfs[index])

    def _map_between(self, substrate, request, segments, demands, hosts, left, right):
        """Both ends fixed by ICM. Insert idle hosts by shortest-path detour."""
        if len(segments) == 1:
            if left != right:
                return None, 'compute'
            order = [left]
        else:
            order = [left, right]
        idle = {h for h in hosts if h not in order and self._idle(substrate, h)}
        graph = substrate.graph
        distances = {}
        while len(order) < len(segments):
            if self.budget is not None:
                self.budget.check()
            for host in order:
                if host not in distances:
                    distances[host] = nx.single_source_shortest_path_length(graph, host)
            choices = ((distances[a][h] + distances[b][h] - distances[a][b], h, i)
                       for i, (a, b) in enumerate(pairwise(order), 1) for h in idle
                       if h in distances[a] and h in distances[b])
            choice = min(choices, default=None)
            if choice is None:
                return None, 'compute'
            _, host, position = choice
            idle.remove(host)
            order.insert(position, host)
        trial = Allocation(request.id)
        for segment, demand, host in zip(segments, demands, order):
            if not substrate.can_host(host, demand, trial):
                return None, 'compute'
            self._reserve_segment(trial, request, segment, host)
        reason = self._route(substrate, request, trial)
        return (None, reason) if reason else (trial, None)

    def _greedy(self, substrate, request, segments, demands, hosts, left, right):
        """Bidirectional nearest-neighbor mapping with incremental link reservations."""
        trial = Allocation(request.id)
        backward = right is not None
        sequence = range(len(segments) - 1, -1, -1) if backward else range(len(segments))
        previous = None
        for group in sequence:
            if self.budget is not None:
                self.budget.check()
            pinned = (right if backward else left) if previous is None else None
            eligible = [h for h in ((pinned,) if pinned is not None else hosts)
                        if (pinned is not None or self._idle(substrate, h)) and h not in trial.cpu
                        and substrate.can_host(h, demands[group], trial)]
            if not eligible:
                return None, 'compute'
            start, stop = segments[group]
            if previous is None:
                host = self.rng.choice(eligible)
            else:
                index = stop if backward else start
                demand = request.bandwidths[index]
                paths = nx.single_source_shortest_path(self._routing_view(substrate, trial, demand), previous)
                host = min((h for h in eligible if h in paths), key=lambda h: (len(paths[h]), h), default=None)
                if host is None:
                    return None, 'bandwidth'
                path = list(reversed(paths[host])) if backward else paths[host]
                trial.reserve_path(index, path, demand)
            self._reserve_segment(trial, request, segments[group], host)
            for index in range(start + 1, stop):
                trial.reserve_path(index, [host], request.bandwidths[index])
            previous = host
        boundary = [(0, request.ingress, trial.placement[0])]
        if request.return_to_ingress:
            boundary.append((len(request.vnfs), trial.placement[len(request.vnfs) - 1], request.ingress))
        for index, source, target in boundary:
            path = self._path(substrate, trial, source, target, request.bandwidths[index])
            if path is None:
                return None, 'bandwidth'
            trial.reserve_path(index, path, request.bandwidths[index])
        graph = substrate.graph
        trial.latency_ms = len(request.vnfs) * request.processing_delay_ms + sum(
            graph.edges[u, v]['latency_ms'] for path in trial.paths.values() for u, v in pairwise(path))
        trial.inter_dc_virtual_links = sum(graph.nodes[a]['dc'] != graph.nodes[b]['dc']
                                           for a, b in pairwise(trial.placement[i] for i in range(len(request.vnfs))))
        if request.max_latency_ms is not None and trial.latency_ms > request.max_latency_ms + EPSILON:
            return None, 'latency'
        return trial, None

    def solve(self, substrate, request, budget=None):
        self.budget = budget
        vacancy, before, after = self._neighbors(substrate)
        self.last_decision = {'dsp_vacancy': vacancy}
        empty = Allocation(request.id)
        reasons = {'compute'}
        for hosts in self._groups(substrate, request):
            if budget is not None:
                budget.check()
            segments = pack_segments(request, server_capacities(substrate, hosts), self.settings['allow_colocation'])
            if not segments:
                continue
            demands = segment_demands(request, segments)
            left = before if before in hosts and substrate.can_host(before, demands[0], empty) else None
            right = after if after in hosts and substrate.can_host(after, demands[-1], empty) else None
            for a, b in dict.fromkeys(((left, right), (left, None), (None, right), (None, None))):
                mapper = self._map_between if a is not None and b is not None else self._greedy
                trial, reason = mapper(substrate, request, segments, demands, hosts, a, b)
                if trial is not None:
                    self.last_decision.update(dsp_segments=len(segments), dsp_icm_merges=int(a is not None)
                                              + int(b is not None))
                    return trial, None
                reasons.add(reason)
        return None, 'latency' if 'latency' in reasons else 'bandwidth' if 'bandwidth' in reasons else 'compute'
