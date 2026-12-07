"""Compare the PACE mapper on the same contiguous DSP placement groups."""

from dataclasses import replace

from virne.distributed.hybrid.pace import PaceSolver
from virne.distributed.model import Allocation
from virne.distributed.traffic_sensitive import pack_segments, segment_demands, server_capacities


class SegmentedPaceSolver(PaceSolver):
    def __init__(self, config):
        # The inner solver still assigns distinct hosts to distinct packages.
        super().__init__({**config, 'solver': {**config['solver'], 'name': 'pace_sfc', 'allow_colocation': False}})
        self.allow_colocation = config['solver']['allow_colocation']

    def solve(self, substrate, request, budget=None):
        segments = pack_segments(request, server_capacities(substrate, substrate.servers), self.allow_colocation)
        if not segments:
            self.last_calls, self.last_decision, self.fallback_allocations = [], {}, []
            return None, 'compute'
        boundaries = [start for start, _ in segments]
        if request.return_to_ingress:
            boundaries.append(len(request.vnfs))
        packed = replace(request, vnfs=segment_demands(request, segments),
                         bandwidths=tuple(request.bandwidths[i] for i in boundaries),
                         processing_delay_ms=request.processing_delay_ms * len(request.vnfs) / len(segments))
        proposal, reason = super().solve(substrate, packed, budget)

        def expand(allocation):
            expanded = Allocation(request.id)
            for j, (start, stop) in enumerate(segments):
                host = allocation.placement[j]
                for i in range(start, stop):
                    expanded.reserve_server(i, host, request.vnfs[i])
                for i in range(start + 1, stop):
                    expanded.reserve_path(i, [host], request.bandwidths[i])
            for packed_index, index in enumerate(boundaries):
                expanded.reserve_path(index, allocation.paths[packed_index], request.bandwidths[index])
            expanded.latency_ms = allocation.latency_ms
            expanded.inter_dc_virtual_links = allocation.inter_dc_virtual_links
            return expanded

        self.fallback_allocations = [expand(allocation) for allocation in self.fallback_allocations]
        return (expand(proposal), None) if proposal is not None else (None, reason)
