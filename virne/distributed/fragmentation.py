"""Compute feasibility for multi-VNF chains with distinct servers in one DC."""

from virne.distributed.model import EPSILON


def free_resources(substrate, hosts):
    return {h: (substrate.graph.nodes[h]['cpu'] - substrate.cpu[h],
                substrate.graph.nodes[h]['memory_gb'] - substrate.memory[h]) for h in hosts}


def can_fit(vnf, free):
    return free[0] + EPSILON >= vnf.cpu and free[1] + EPSILON >= vnf.memory_gb


def compute_matching(request, free):
    """Deterministic maximum matching. The order of hosts controls tie breaks."""
    choices = [[host for host, room in free.items() if can_fit(vnf, room)] for vnf in request.vnfs]
    assigned = {}

    def augment(index, visited):
        for host in choices[index]:
            if host in visited:
                continue
            visited.add(host)
            if host not in assigned or augment(assigned[host], visited):
                assigned[host] = index
                return True
        return False

    for index in sorted(range(len(choices)), key=lambda i: (len(choices[i]), i)):
        augment(index, set())
    return {index: host for host, index in assigned.items()}


def diagnose_compute(substrate, request, topology, budget):
    """Classify CPU/RAM across the full DCs before trying additional routing."""
    cpu = sum(vnf.cpu for vnf in request.vnfs)
    memory = sum(vnf.memory_gb for vnf in request.vnfs)
    distance = topology.distances(request.ingress)
    best = None
    for dc, hosts in topology.by_dc.items():
        budget.check()
        free = free_resources(substrate, hosts)
        if (sum(c for c, _ in free.values()) + EPSILON < cpu
                or sum(m for _, m in free.values()) + EPSILON < memory):
            continue
        gap = len(request.vnfs) - len(compute_matching(request, free))
        if gap == 0:
            return 'placement_search', None, 0
        # Prefer a DC where moving one VNF can change a single missing match.
        candidate = gap, min(distance[h] for h in hosts), dc
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return 'capacity_shortage', None, 0
    gap, _, dc = best
    return 'compute_fragmentation', dc, gap
