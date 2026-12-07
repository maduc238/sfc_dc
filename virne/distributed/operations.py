"""Time-weighted operating windows: exclude warm-up and post-arrival drain.

Admission metrics use the arrival cohort in [start, end); power and active
service metrics use overlap with that time window, including services admitted
before warm-up ended. Migration bytes follow their actual serialization phases.
"""

from collections import defaultdict
import math

from virne.distributed.model import DEMAND_CLASSES

REJECTION_REASONS = ('compute', 'bandwidth', 'latency', 'budget', 'deadline', 'stale')
STATE_METRICS = ('power_w', 'cpu_utilization', 'memory_utilization', 'wan_utilization',
                 'active_servers', 'active_requests', 'queued_requests', 'busy_workers',
                 'peak_fabric_link_utilization', 'peak_rack_uplink_utilization')
REGIMES = ('calm', 'burst')
PRESSURE_COUNTERS = ('persistence_waits', 'sustained_searches', 'protected_rescue_searches',
                     'protected_bandwidth_searches', 'incumbent_timeouts_with_reserve', 'probe_eligible',
                     'probe_selected')
QAOA_COUNTERS = ('qaoa_probe_calls', 'qaoa_sim_sampled_calls', 'qaoa_sa_fallback_calls',
                 'qaoa_committed_improvements', 'qaoa_committed_rescues')
QAOA_SAMPLE_COUNTS = ('qaoa_shots', 'qaoa_placement_feasible_shots', 'qaoa_logical_variables', 'qaoa_couplers')
QAOA_SAMPLE_METRICS = ('qaoa_placement_feasible_ratio', 'qaoa_mean_logical_variables', 'qaoa_mean_couplers')
REGIONAL_COUNTS = (tuple(f'{state}_{kind}_requests' for state in REGIMES for kind in ('offered', 'accepted'))
                   + tuple('pace_' + key for key in PRESSURE_COUNTERS) + QAOA_COUNTERS + QAOA_SAMPLE_COUNTS)
REGIONAL_RATIOS = tuple(state + '_acceptance_ratio' for state in REGIMES)
DEMAND_COUNTS = tuple(f'{label}_{kind}_requests' for label in DEMAND_CLASSES for kind in ('offered', 'accepted'))
DEMAND_VOLUMES = ('offered_cpu_hours', 'offered_memory_gb_hours', 'offered_bandwidth_mbps_hours')
DEMAND_RATIOS = tuple(label + '_acceptance_ratio' for label in DEMAND_CLASSES)
REPACKING_PLANNING_METRICS = (
    'repacking_rounds', 'repacking_exact_calls', 'repacking_exact_wall_ms',
    'repacking_qaoa_calls', 'repacking_qaoa_sampled_calls', 'repacking_qaoa_variables',
    'repacking_qaoa_wall_ms', 'repacking_qaoa_shots', 'repacking_qaoa_feasible_shots',
    'repacking_qaoa_improved_packs', 'repacking_qaoa_fallbacks',
)
FRAGMENTATION_METRICS = (
    'fast_admissions', 'capacity_shortage_rejections', 'fragmentation_rejections', 'fragmentation_matching_gap',
    'repacking_pressure_skips', 'repacking_budget_skips', 'repacking_migrations',
    'repacking_predicted_probe_gain', 'repacking_qaoa_migrations',
    *REPACKING_PLANNING_METRICS,
)
DSP_METRICS = ('dsp_segments', 'dsp_icm_merges')
LFO_METRICS = ('lfo_rounds', 'lfo_slots', 'lfo_fitness_evaluations', 'lfo_relaxed_infeasible',
               'lfo_dual_updates', 'lfo_pareto_solutions', 'lfo_budget_skips')


def _demand_window(result, rows, index):
    """Measure complete offered lifetimes for arrivals in the window, including rejected SFCs."""
    fields = (*DEMAND_COUNTS, *DEMAND_VOLUMES, 'adjacent_class_pairs', 'same_class_pairs')
    accepted = {r['request_id'] for r in result['records'] if r['accepted']}
    for row in rows:
        row.update(dict.fromkeys(fields, 0))
    previous = None
    for demand in result['workload']:
        i = index(demand['arrival'])
        if i is None:
            continue
        row = rows[i]
        rid = demand['id']
        label = result['demand_classes'][rid]
        row[label + '_offered_requests'] += 1
        row[label + '_accepted_requests'] += int(rid in accepted)
        hours = demand['lifetime'] / 3600
        row['offered_cpu_hours'] += hours * sum(v['cpu'] for v in demand['vnfs'])
        row['offered_memory_gb_hours'] += hours * sum(v['memory_gb'] for v in demand['vnfs'])
        row['offered_bandwidth_mbps_hours'] += hours * sum(demand['bandwidths'])
        if previous is not None:
            row['adjacent_class_pairs'] += 1
            row['same_class_pairs'] += int(label == previous)
        previous = label
    total = {key: sum(row[key] for row in rows) for key in fields}
    for row in (*rows, total):
        for label in DEMAND_CLASSES:
            n = row[label + '_offered_requests']
            row[label + '_acceptance_ratio'] = row[label + '_accepted_requests'] / n if n else None
        pairs = row['adjacent_class_pairs']
        row['same_class_pair_ratio'] = row['same_class_pairs'] / pairs if pairs else None
    return {'window_' + key: value for key, value in total.items()}


def _regional_window(result, rows, index):
    """Attribute calls and commits to the measured arrival cohort, including queue expirations."""
    for row in rows:
        row.update(dict.fromkeys(REGIONAL_COUNTS, 0))
    measured = {}
    for record in result['records']:
        i = index(record['arrival_s'])
        if i is None:
            continue
        rid = record['request_id']
        row = measured[rid] = rows[i]
        state = 'burst' if rid in result['burst_ids'] else 'calm'
        row[state + '_offered_requests'] += 1
        row[state + '_accepted_requests'] += int(record['accepted'])
    for call in result['backend_calls']:
        row = measured.get(call['request_id'])
        if row is None:
            continue
        if call['backend'] == 'qaoa_sim':
            row['qaoa_probe_calls'] += int(call.get('selection_reason') == 'scheduled_qaoa_probe')
            row['qaoa_sim_sampled_calls'] += int(call['samples'] > 0)
            if call['samples']:
                row['qaoa_shots'] += call['samples']
                row['qaoa_placement_feasible_shots'] += call['placement_feasible_samples']
                row['qaoa_logical_variables'] += call['variables']
                row['qaoa_couplers'] += call['couplers']
        elif call['backend'] == 'sa' and call.get('selection_reason') == 'backend_fallback':
            row['qaoa_sa_fallback_calls'] += 1
    for decision in result['decisions']:
        row = measured.get(decision['request_id'])
        if row is None:
            continue
        for key in PRESSURE_COUNTERS:
            row['pace_' + key] += decision.get('pace_stats', {}).get(key, 0)
        if decision.get('proposal_backend') == 'qaoa_sim' and decision['admitted'] and not decision['fallback_used']:
            row['qaoa_committed_improvements'] += int(decision['improved'])
            row['qaoa_committed_rescues'] += int(decision['rescued'])
    total = {key: sum(row[key] for row in rows) for key in REGIONAL_COUNTS}
    for row in (*rows, total):
        for state in REGIMES:
            offers = row[state + '_offered_requests']
            row[state + '_acceptance_ratio'] = row[state + '_accepted_requests'] / offers if offers else None
        shots, calls = row['qaoa_shots'], row['qaoa_sim_sampled_calls']
        row['qaoa_placement_feasible_ratio'] = row['qaoa_placement_feasible_shots'] / shots if shots else None
        row['qaoa_mean_logical_variables'] = row['qaoa_logical_variables'] / calls if calls else None
        row['qaoa_mean_couplers'] = row['qaoa_couplers'] / calls if calls else None
    return {'window_' + key: value for key, value in total.items()}


def operating_window(config, result):
    work = config['workload']
    start = config['measurement']['warmup_hours'] * 3600
    end = (work['duration_hours'] * 3600 if work['duration_hours'] is not None
           else max((r['arrival'] for r in result['workload']), default=0.0))
    width = config['measurement']['bin_s']
    m = config['migration']
    dsp = DSP_METRICS if config['solver']['name'] == 'dsp_gm' else ()
    lfo = LFO_METRICS if m.get('strategy') == 'lfo_vnm' else ()
    count = max(0, math.ceil((end - start) / width))
    if count > 1_000_000:
        raise ValueError('Measurement would create more than one million time bins')
    rows = []
    areas = [defaultdict(float) for _ in range(count)]
    weights = [defaultdict(float) for _ in range(count)]
    delays = [[] for _ in range(count)]
    for i in range(count):
        rows.append({'start_s': start + i * width, 'end_s': min(end, start + (i + 1) * width),
                     'offered_requests': 0, 'accepted_requests': 0, 'solver_wall_ms': 0.0,
                     'started_decisions': 0, 'queue_expirations': 0,
                     **{'rejected_' + reason: 0 for reason in REJECTION_REASONS},
                     'served_vnf_hours': 0.0,
                     'migrations_completed': 0, 'migrations_aborted': 0,
                     'migration_predicted_compatible_host_gain': 0.0,
                     'migration_data_mbit_hops': 0.0, 'migration_downtime_s': 0.0,
                     'migration_route_changes': 0, 'migration_planning_wall_ms': 0.0,
                     **dict.fromkeys((*FRAGMENTATION_METRICS, *dsp, *lfo), 0)})

    def index(t):
        return int((t - start) // width) if start <= t < end else None

    def spread(a, b, name, value=1.0, integral=False):
        a, b = max(a, start), min(b, end)
        if a >= b or value is None:
            return
        i = int((a - start) // width)
        while i < count and rows[i]['start_s'] < b:
            overlap = max(0.0, min(b, rows[i]['end_s']) - max(a, rows[i]['start_s']))
            if integral:
                rows[i][name] += overlap * value
            else:
                areas[i][name] += overlap * value
                weights[i][name] += overlap
            i += 1

    for a, b in zip(result['events'], result['events'][1:]):
        for name in STATE_METRICS:
            spread(a['time_s'], b['time_s'], name, a.get(name))
    for record in result['records']:
        i = index(record['arrival_s'])
        if i is not None:
            rows[i]['offered_requests'] += 1
            rows[i]['accepted_requests'] += int(record['accepted'])
            rows[i]['solver_wall_ms'] += record['placement_time_ms']
            started = record.get('solver_started', record['accepted'] or record['placement_time_ms'] > 0)
            rows[i]['started_decisions'] += int(started)
            reason = record.get('reason')
            rows[i]['queue_expirations'] += int(reason == 'deadline' and not started)
            if reason in REJECTION_REASONS and not record['accepted']:
                rows[i]['rejected_' + reason] += 1
            if record['accepted']:
                delays[i].append(record['admission_delay_ms'])
    if config['hybrid']['fragmentation']['enabled']:
        measured = {r['request_id']: index(r['arrival_s']) for r in result['records']}
        for decision in result['decisions']:
            i = measured[decision['request_id']]
            if i is None:
                continue
            if decision['admitted'] and decision.get('guided_stop_reason') == 'fast_admission':
                rows[i]['fast_admissions'] += 1
            if decision.get('final_reason') == 'compute':
                if decision.get('compute_status') == 'capacity_shortage':
                    rows[i]['capacity_shortage_rejections'] += 1
                elif decision.get('compute_status') == 'compute_fragmentation':
                    rows[i]['fragmentation_rejections'] += 1
                    rows[i]['fragmentation_matching_gap'] += decision['matching_gap']
    if dsp:
        measured = {r['request_id']: index(r['arrival_s']) for r in result['records']}
        for decision in result['decisions']:
            i = measured[decision['request_id']]
            if i is not None and decision['admitted']:
                for key in dsp:
                    rows[i][key] += decision.get(key, 0)
    outages = defaultdict(list)
    for outage in result['outages']:
        outages[outage['request_id']].append((outage['start_s'], outage['end_s']))
        spread(outage['start_s'], outage['end_s'], 'migration_downtime_s', integral=True)
    for allocation in result['allocations']:
        def service(a, b):
            spread(a, b, 'service_latency_ms', allocation['latency_ms'])
            spread(a, b, 'served_vnf_hours', len(allocation['placement']) / 3600, integral=True)
        cursor, stop = max(start, allocation['start_s']), min(end, allocation['end_s'])
        for a, b in sorted(outages[allocation['request_id']]):
            if b <= cursor:
                continue
            service(cursor, min(a, stop))
            cursor = max(cursor, b)
            if cursor >= stop:
                break
        service(cursor, stop)
    for record in result['migrations']:
        committed = record['cutover_s']
        i = index(committed) if committed is not None else None
        if i is not None:
            rows[i]['migrations_completed'] += 1
            rows[i]['migration_route_changes'] += record['applied_route_changes']
            rows[i]['migration_predicted_compatible_host_gain'] += record.get('predicted_compatible_host_gain', 0.0)
            if record.get('repacking_probe_gain'):
                rows[i]['repacking_migrations'] += 1
                rows[i]['repacking_predicted_probe_gain'] += record['repacking_probe_gain']
                rows[i]['repacking_qaoa_migrations'] += int(record['repacking_qaoa_improved'])
        i = index(record['end_s'])
        if i is not None and not record['committed']:
            rows[i]['migrations_aborted'] += 1
        position = record['start_s'] + m['setup_s']
        volumes = [(r['volume_mbit'], r['duration_s']) for r in record['rounds']]
        remaining = max(0.0, record['predicted_transferred_mbit'] - sum(v for v, _ in volumes))
        volumes.append((remaining, 0.0))
        for volume, duration in volumes:
            if record['bandwidth_mbps'] > 0:
                wire_end = min(record['end_s'], position + volume / record['bandwidth_mbps'])
                spread(position, wire_end, 'migration_data_mbit_hops',
                       record['bandwidth_mbps'] * max(0, len(record['copy_path']) - 1), integral=True)
            position += duration
    for decision in result['migration_decisions']:
        i = index(decision['start_s'])
        if i is not None:
            rows[i]['migration_planning_wall_ms'] += decision['wall_time_ms']
            for key in (*REPACKING_PLANNING_METRICS, *lfo):
                rows[i][key] += decision.get(key, 0)
            if lfo:
                rows[i]['lfo_budget_skips'] += int(decision.get('reason') in ('lfo_rate_limit', 'lfo_cost_limit'))
            rows[i]['repacking_pressure_skips'] += int(decision.get('reason') == 'no_fragmentation_pressure')
            rows[i]['repacking_budget_skips'] += int(decision.get('reason') in ('repacking_rate_limit', 'repacking_cost_limit'))

    def percentile(values):
        ordered = sorted(values)
        return ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)] if ordered else None

    objective = m['objective']
    all_delays = []
    for i, row in enumerate(rows):
        offered, accepted = row['offered_requests'], row['accepted_requests']
        row['acceptance_ratio'] = accepted / offered if offered else None
        row['energy_kwh'] = areas[i]['power_w'] / 3_600_000
        row['energy_kwh_per_served_vnf_hour'] = (row['energy_kwh'] / row['served_vnf_hours']
                                                if row['served_vnf_hours'] else None)
        for name in (*STATE_METRICS, 'service_latency_ms'):
            row['mean_' + name] = areas[i][name] / weights[i][name] if weights[i][name] else None
        row['p95_admission_delay_ms'] = percentile(delays[i])
        row['mean_placement_time_ms'] = row['solver_wall_ms'] / offered if offered else None
        row['migration_normalized_cost'] = (
            row['migration_data_mbit_hops'] / objective['transfer_reference_mbit_hops']
            + row['migration_downtime_s'] / objective['downtime_reference_s']
            + row['migration_route_changes'] / objective['route_reference_changes'])
        all_delays.extend(delays[i])
    offered = sum(r['offered_requests'] for r in rows)
    accepted = sum(r['accepted_requests'] for r in rows)
    solver_ms = sum(r['solver_wall_ms'] for r in rows)
    started = sum(r['started_decisions'] for r in rows)
    energy = sum(r['energy_kwh'] for r in rows)
    vnf_hours = sum(r['served_vnf_hours'] for r in rows)
    summary = {'measurement_start_s': start, 'measurement_end_s': end,
               'measurement_duration_hours': max(0, end - start) / 3600,
               'window_offered_requests': offered, 'window_accepted_requests': accepted,
               'window_acceptance_ratio': accepted / offered if offered else None,
               'window_energy_kwh': energy,
               'window_served_vnf_hours': vnf_hours,
               'window_energy_kwh_per_served_vnf_hour': energy / vnf_hours if vnf_hours else None,
               'window_energy_kwh_per_accepted_request': energy / accepted if accepted else None,
               'window_mean_placement_time_ms': solver_ms / offered if offered else None,
               'window_mean_solver_ms_per_started_request': solver_ms / started if started else None,
               'window_p95_admission_delay_ms': percentile(all_delays)}
    for name in (*STATE_METRICS, 'service_latency_ms'):
        denominator = sum(w[name] for w in weights)
        summary['window_mean_' + name] = sum(a[name] for a in areas) / denominator if denominator else None
    for name in ('started_decisions', 'queue_expirations', *('rejected_' + reason for reason in REJECTION_REASONS),
                 'migrations_completed', 'migrations_aborted', 'migration_downtime_s',
                 'migration_data_mbit_hops', 'migration_route_changes', 'migration_normalized_cost',
                 'migration_planning_wall_ms'):
        summary['window_' + name] = sum(r[name] for r in rows)
    if result.get('burst_ids') is not None:
        summary.update(_regional_window(result, rows, index))
    if config['hybrid']['guided']['migration_fragmentation_weight']:
        summary['window_migration_predicted_compatible_host_gain'] = sum(
            row['migration_predicted_compatible_host_gain'] for row in rows)
    if config['hybrid']['fragmentation']['enabled']:
        summary.update({'window_' + key: sum(row[key] for row in rows) for key in FRAGMENTATION_METRICS})
    summary.update({'window_' + key: sum(row[key] for row in rows) for key in (*dsp, *lfo)})
    if result.get('demand_classes') is not None:
        summary.update(_demand_window(result, rows, index))
    return summary, rows
