"""Placement QUBO with one-hot or two-server choices and routing surrogates."""

from dataclasses import dataclass
from itertools import combinations, pairwise

import networkx as nx

from virne.distributed.hybrid.candidates import incremental_server_power


@dataclass
class BinaryQUBO:
    variables: list
    linear: dict
    quadratic: dict
    offset: float

    @property
    def normalization_floor(self):
        return 1e-12

    def energy(self, bits):
        return (self.offset + sum(value * bits[i] for i, value in self.linear.items())
                + sum(value * bits[i] * bits[j] for (i, j), value in self.quadratic.items()))


@dataclass
class PlacementQUBO(BinaryQUBO):
    penalty: float
    neighborhood: object
    zero_placement: dict | None = None

    @property
    def normalization_floor(self):
        return 1.0 if self.zero_placement is None else super().normalization_floor

    def encode(self, placement):
        return tuple(int(placement.get(v) == s) for v, s in self.variables)

    def decode(self, bits):
        if len(bits) != len(self.variables) or any(b not in (0, 1) for b in bits):
            return None
        result = dict(self.neighborhood.fixed)
        if self.zero_placement is not None:
            result.update(self.zero_placement)
        for bit, (v, host) in zip(bits, self.variables):
            if bit:
                if self.zero_placement is None and v in result:
                    return None
                result[v] = host
        if not self.neighborhood.candidates.keys() <= result.keys() or len(set(result.values())) != len(result):
            return None
        return result

    def as_qubo(self):
        return {**{(i, i): value for i, value in self.linear.items()}, **self.quadratic}


def build_qubo(substrate, request, neighborhood, settings, budget, host_cost=None, pair_costs=None,
               distance_from=None, binary_choices=False, segment_cost=None):
    variables = [(v, h) for v, hosts in sorted(neighborhood.candidates.items()) for h in hosts]
    linear = dict.fromkeys(range(len(variables)), 0.0)
    quadratic = {}
    index = {var: i for i, var in enumerate(variables)}
    objective = settings['objective']
    for i, (v, h) in enumerate(variables):
        linear[i] = (objective['power_weight'] * incremental_server_power(substrate, h, request.vnfs[v].cpu)
                     / objective['power_reference_w'])
        if host_cost is not None:
            linear[i] += host_cost(v, h)
    graph = substrate.graph
    distances = {}

    def delay(source, target):
        # Server leaves cannot be intermediate nodes in these generated fabrics.
        if source not in distances:
            budget.check()
            distances[source] = (distance_from(source) if distance_from is not None else
                                 nx.single_source_dijkstra_path_length(graph, source, weight='latency_ms'))
        return distances[source][target] * objective['latency_weight'] / objective['latency_reference_ms']

    def choices(v):
        if v == -1:
            return [(request.ingress, None)]
        if v in neighborhood.fixed:
            return [(neighborhood.fixed[v], None)]
        return [(h, index[v, h]) for h in neighborhood.candidates[v]]

    chain = [-1] + list(range(len(request.vnfs))) + ([-1] if request.return_to_ingress else [])
    for segment, (left, right) in enumerate(pairwise(chain)):
        for source, i in choices(left):
            for target, j in choices(right):
                cost = delay(source, target)
                if segment_cost is not None:
                    cost += segment_cost(segment, source, target)
                if i is not None and j is not None:
                    key = tuple(sorted((i, j)))
                    quadratic[key] = quadratic.get(key, 0.0) + cost
                elif i is not None or j is not None:
                    k = i if i is not None else j
                    linear[k] += cost
                # Constant fixed placement/processing cost does not affect ranking.
    for (left, source, right, target), cost in (pair_costs or {}).items():
        terms = []
        applicable = True
        for v, host in ((left, source), (right, target)):
            if v == -1:
                applicable = applicable and host == request.ingress
            elif v in neighborhood.fixed:
                applicable = applicable and neighborhood.fixed[v] == host
            elif (v, host) in index:
                terms.append(index[v, host])
            else:
                applicable = False
        if applicable and len(terms) == 1:
            linear[terms[0]] += cost
        elif applicable and len(terms) == 2:
            key = tuple(sorted(terms))
            quadratic[key] = quadratic.get(key, 0.0) + cost
    # One violation costs more than the entire range of the soft objective.
    bound = sum(abs(v) for v in linear.values()) + sum(abs(v) for v in quadratic.values())
    penalty = bound + 1.0
    offset = 0.0
    if not binary_choices:
        offset = penalty * len(neighborhood.candidates)
        for v, hosts in neighborhood.candidates.items():
            indices = [index[v, h] for h in hosts]
            for i in indices:
                linear[i] -= penalty
            for i, j in combinations(indices, 2):
                key = tuple(sorted((i, j)))
                quadratic[key] = quadratic.get(key, 0.0) + 2 * penalty
    for i, (v, host) in enumerate(variables):
        for j in range(i + 1, len(variables)):
            w, other = variables[j]
            if v != w and host == other:
                quadratic[i, j] = quadratic.get((i, j), 0.0) + penalty
    if binary_choices:
        return _binary_qubo(neighborhood, variables, linear, quadratic, penalty)
    return PlacementQUBO(variables, linear, quadratic, offset, penalty, neighborhood)


def _binary_qubo(neighborhood, indicators, linear, quadratic, penalty):
    """Substitute x[v,0] = 1 - b[v] and x[v,1] = b[v], or x[v,0] = 1."""
    variables, zero_placement, terms = [], {}, {}
    for v, hosts in sorted(neighborhood.candidates.items()):
        if len(hosts) not in (1, 2):
            raise ValueError('Binary choices require one or two servers for each VNF')
        zero_placement[v] = hosts[0]
        terms[v, hosts[0]] = [((), 1)]
        if len(hosts) == 2:
            bit = len(variables)
            variables.append((v, hosts[1]))
            terms[v, hosts[0]].append(((bit,), -1))
            terms[v, hosts[1]] = [((bit,), 1)]
    substitutions = [terms[indicator] for indicator in indicators]
    coefficients = {(): 0.0, **{(i,): 0.0 for i in range(len(variables))}}
    for i, value in linear.items():
        for key, scale in substitutions[i]:
            coefficients[key] += value * scale
    for (i, j), value in quadratic.items():
        for a, s in substitutions[i]:
            for b, t in substitutions[j]:
                key = tuple(sorted(set(a + b)))
                coefficients[key] = coefficients.get(key, 0.0) + value * s * t
    fields = {key[0]: value for key, value in coefficients.items() if len(key) == 1}
    couplers = {key: value for key, value in coefficients.items() if len(key) == 2 and value != 0}
    return PlacementQUBO(variables, fields, couplers, coefficients[()], penalty, neighborhood, zero_placement)


def incremental_placement_power(substrate, allocation):
    """Incremental power of the union of allocated resources, with no live mutation."""
    p = substrate.power_config
    delta = sum(incremental_server_power(substrate, h, cpu) for h, cpu in allocation.cpu.items())
    switches = {n for e in allocation.bandwidth for n in e if substrate.graph.nodes[n]['kind'] == 'switch'}
    for node in switches:
        if not substrate.switch_is_active(node):
            delta += p['switch_idle_w'] - p['switch_off_w']
    for edge in allocation.bandwidth:
        if substrate.bandwidth[edge] <= 1e-8:
            delta += p['switch_port_w'] * sum(substrate.graph.nodes[n]['kind'] == 'switch' for n in edge)
    return delta


def true_objective(substrate, allocation, settings):
    obj = settings['objective']
    return (obj['power_weight'] * incremental_placement_power(substrate, allocation) / obj['power_reference_w']
            + obj['latency_weight'] * allocation.latency_ms / obj['latency_reference_ms'])
