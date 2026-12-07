"""Strict, standalone YAML configuration for the distributed DC simulator."""

from copy import deepcopy
from math import isfinite
from pathlib import Path

import yaml


PACE_SOLVERS = ('pace_sfc', 'pace_segmented')
HYBRID_SOLVERS = ('ahq', 'validation_guided', *PACE_SOLVERS)


DEFAULTS = {
    'schema_version': 1,
    'simulation': 'distributed_dc',
    'experiment': {'name': 'distributed_best_fit', 'seed': 42, 'output_dir': 'results/distributed'},
    'topology': {
        'wan': {'num_nodes': 5, 'edges': [[0, 1], [1, 2], [2, 3], [3, 0],
                                        [0, 4], [1, 4], [2, 4], [3, 4]],
                'bandwidth_mbps': 100.0, 'latency_ms': 5.0},
        'fabric': {'type': 'leaf_spine', 'servers_per_rack': 4, 'num_spines': 2,
                   'fat_tree_k': 4, 'bandwidth_mbps': 1000.0, 'latency_ms': 0.05,
                   'server_link_mbps': None, 'rack_uplink_mbps': None},
        'server': {'cpu': 8.0, 'memory_gb': 64.0},
        'data_centers': [{'id': f'dc{i}', 'wan_node': i, 'num_servers': 16} for i in range(4)],
    },
    'workload': {
        'num_requests': 200, 'arrival_rate_per_hour': 40.0, 'mean_lifetime_hours': 2.0,
        'duration_hours': None, 'hourly_multipliers': [],
        'bursts': {'enabled': False, 'mean_calm_minutes': 45.0, 'mean_burst_minutes': 15.0,
                   'rate_ratio': 4.0, 'hotspot_probability': 0.65},
        'demand_mix': {'mode': 'uniform', 'mean_phase_minutes': 20.0,
                       'dominant_probability': 0.8, 'heavy_factor': 2.0},
        'ingress_nodes': [0, 1, 2, 3], 'vnfs_per_request': [4, 12],
        'cpu': [1.2, 2.4], 'memory_gb': [2.0, 8.0], 'bandwidth_mbps': [10.0, 90.0],
        'max_latency_ms': [30.0, 120.0], 'processing_delay_ms': 0.25,
        'return_to_ingress': False,
    },
    'solver': {'name': 'best_fit', 'scope': 'single_dc', 'allow_colocation': False,
               'k_paths': 4},
    'amodcd': {'latency_weight': 0.5, 'candidates_per_dc': 4, 'history_requests': 8,
               'calibration_hours': 24.0, 'training_seed': 81001, 'epochs': 6},
    'hybrid': {
        'incumbent_solver': 'best_fit', 'max_dcs': 2, 'neighborhood_size': 4,
        'candidates_per_vnf': 3, 'max_neighborhoods': 2, 'max_variables': 32,
        'max_backend_calls': 2, 'max_validations': 256, 'validation_top_k': 0, 'budget_ms': 500.0,
        'optimize_existing': True, 'fit_variable_budget': False, 'placement_encoding': 'one_hot',
        'guided': {'enabled': False, 'feedback': True, 'adaptive_validation': True,
                   'pressure_threshold': 0.75, 'persistence_requests': 0, 'incumbent_budget_fraction': 1.0,
                   'bound_pruning': True,
                   'controller_utilization_target': 0.8, 'fragmentation_reference_servers': 512,
                   'fragmentation_weight': 2.0, 'profile_bins': 3, 'profile_history_requests': 0,
                   'rack_uplink_weight': 0.0, 'migration_fragmentation_weight': 0.0,
                   'validation_milestones': [4, 8, 16], 'feedback_penalty': 0.1,
                   'minimum_observations': 12, 'exploration_interval': 64,
                   'prior_improvement_probability': 0.25, 'prior_gain': 0.01,
                   'prior_validation_ms': 4.0, 'time_weight': 0.02, 'stale_weight': 0.05},
        'fragmentation': {'enabled': False, 'backend': 'standard', 'history_s': 1800.0,
                          'min_failures': 2, 'max_probes': 6, 'max_plans': 4,
                          'max_starts_per_hour': 2, 'max_cost_per_hour': 1.5, 'min_qaoa_variables': 8},
        'objective': {'power_weight': 1.0, 'latency_weight': 1.0,
                      'power_reference_w': 1000.0, 'latency_reference_ms': 100.0},
        'policy': {'name': 'rule', 'static_backend': 'sa', 'quantum_backend': 'qaoa_sim',
                   'exact_max_assignments': 256, 'exact_ms_per_assignment': 0.25,
                   'minimum_remaining_ms': 2.0, 'quantum_expected_gain': 0.0,
                   'quantum_minimum_gain': 0.05, 'quantum_expected_ms': 100.0,
                   'probe_interval': 4, 'model_path': ''},
        'exact': {'max_assignments': 4096},
        'local_search': {'max_steps': 32, 'max_evaluations': 4096},
        'sa': {'reads': 24, 'sweeps': 80, 'beta_start': 0.1, 'beta_end': 5.0},
        'qaoa': {'max_variables': 16, 'layers': 1, 'evaluations': 12, 'shots': 128,
                 'readout_flip_probability': 0.0, 'sampling_budget_fraction': 1.0},
        'qa': {'enabled': False, 'solver': '', 'num_reads': 100, 'annealing_time_us': 20.0,
               'max_calls_per_run': 0, 'estimated_cost_per_call': 0.0,
               'max_cost_per_run': 0.0, 'timeout_ms': 20000.0},
    },
    'control_plane': {
        'enabled': True, 'workers': 2, 'decision_timeout_ms': 1000.0,
        'latency_mode': 'modeled', 'base_latency_ms': 1.0, 'validation_latency_ms': 0.1,
        'backend_latency_ms': {'exact': 2.0, 'sa': 5.0, 'local_search': 2.0, 'qaoa_sim': 25.0, 'qa': 100.0},
        'trace_ms': [],
    },
    'migration': {
        'enabled': True, 'strategy': 'standard', 'interval_s': 300.0, 'cooldown_s': 600.0,
        'budget_ms': 250.0, 'decision_latency_ms': 2.0, 'max_candidates': 64,
        'bandwidth_mbps': 200.0, 'max_precopy_rounds': 10, 'timeout_s': 60.0,
        'max_downtime_s': 0.1, 'downtime_budget_s': 1.0,
        'setup_s': 0.2, 'restore_s': 0.04, 'route_update_s': 0.01, 'cleanup_s': 0.1,
        'copy_cpu': 0.1, 'copy_buffer_mb': 16.0,
        'profile': {'state_mb': [64.0, 256.0], 'dirty_rate_mbps': [1.0, 10.0]},
        'lfo': {'overload_threshold': 0.4, 'vnfs_per_round': 4, 'targets_per_vnf': 3,
                'population': 8, 'iterations': 10, 'crowding_threshold': 0.6,
                'penalty_base': 1.0, 'penalty_growth': 0.1, 'penalty_step': 0.5,
                'max_starts_per_hour': 2, 'max_cost_per_hour': 1.5},
        'objective': {'horizon_s': 600.0, 'energy_reference_j': 600000.0,
                      'latency_reference_ms': 100.0, 'transfer_reference_mbit_hops': 10000.0,
                      'downtime_reference_s': 1.0, 'route_reference_changes': 20.0,
                      'energy_weight': 1.0, 'latency_weight': 1.0, 'migration_weight': 0.1,
                      'minimum_improvement': 0.001},
    },
    'power': {'server_idle_w': 100.0, 'server_peak_w': 200.0, 'server_off_w': 0.0,
              'switch_idle_w': 39.0, 'switch_port_w': 0.9, 'switch_off_w': 0.0,
              'wan_always_on': True},
    'measurement': {'warmup_hours': 0.0, 'bin_s': 3600.0},
    'output': {'detail': 'full'},
}


def _merge(defaults, supplied, path='config'):
    if not isinstance(supplied, dict):
        raise ValueError(f'{path} must be a mapping')
    unknown = supplied.keys() - defaults.keys()
    if unknown:
        raise ValueError(f'{path}: unknown keys: {", ".join(sorted(map(str, unknown)))}')
    result = deepcopy(defaults)
    for key, value in supplied.items():
        result[key] = _merge(defaults[key], value, f'{path}.{key}') if isinstance(
            defaults[key], dict) else deepcopy(value)
    return result


def _number(value, label, minimum=0, integer=False, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    if value < minimum or (positive and value == minimum) or (integer and not isinstance(value, int)):
        raise ValueError(f'{label} has an invalid value: {value}')


def migration_environment(config):
    """The transport, cost and controller budgets shared by migration strategies."""
    return {k: v for k, v in config['migration'].items() if k not in ('strategy', 'lfo')}


def validate_amodcd_seeds(config, evaluation_seeds):
    training_seed = config['amodcd']['training_seed']
    if {training_seed, training_seed + 1}.intersection(evaluation_seeds):
        raise ValueError('A-MODCD training and validation seeds must differ from evaluation seeds')


def validate_config(config):
    if config['schema_version'] != 1 or config['simulation'] != 'distributed_dc':
        raise ValueError('Expected schema_version: 1 and simulation: distributed_dc')
    exp, topo, work, solver = (config[k] for k in ('experiment', 'topology', 'workload', 'solver'))
    if not isinstance(exp['name'], str) or not exp['name'] or any(
        c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in exp['name']
    ):
        raise ValueError('experiment.name must contain only letters, digits, underscores or hyphens')
    if not isinstance(exp['output_dir'], str) or not exp['output_dir'].strip():
        raise ValueError('experiment.output_dir must be a nonempty path')
    _number(exp['seed'], 'experiment.seed', integer=True)
    wan, fabric = topo['wan'], topo['fabric']
    _number(wan['num_nodes'], 'wan.num_nodes', integer=True, positive=True)
    for kind, settings in [('wan', wan), ('fabric', fabric)]:
        # null denotes an unconstrained capacity; never use floating-point infinity in outputs.
        if settings['bandwidth_mbps'] is not None:
            _number(settings['bandwidth_mbps'], f'{kind}.bandwidth_mbps', positive=True)
        _number(settings['latency_ms'], f'{kind}.latency_ms')
    if not isinstance(wan['edges'], list):
        raise ValueError('wan.edges must be a list of undirected node pairs')
    seen_edges = set()
    for edge in wan['edges']:
        if not isinstance(edge, list) or len(edge) != 2 or any(
            isinstance(n, bool) or not isinstance(n, int) or not 0 <= n < wan['num_nodes'] for n in edge
        ) or edge[0] == edge[1]:
            raise ValueError(f'Invalid WAN edge: {edge}')
        key = tuple(sorted(edge))
        if key in seen_edges:
            raise ValueError(f'Duplicate WAN edge: {edge}')
        seen_edges.add(key)
    if fabric['type'] not in ('leaf_spine', 'fat_tree'):
        raise ValueError('fabric.type must be leaf_spine or fat_tree')
    for key in ('server_link_mbps', 'rack_uplink_mbps'):
        if fabric.get(key) is not None:
            _number(fabric[key], f'fabric.{key}', positive=True)
    if fabric.get('rack_uplink_mbps') is not None and fabric['type'] != 'leaf_spine':
        raise ValueError('fabric.rack_uplink_mbps requires a leaf_spine fabric')
    for key in ('servers_per_rack', 'num_spines', 'fat_tree_k'):
        _number(fabric[key], f'fabric.{key}', integer=True, positive=True)
    if fabric['fat_tree_k'] % 2:
        raise ValueError('fabric.fat_tree_k must be even')
    for key, value in topo['server'].items():
        _number(value, f'server.{key}', positive=True)
    if not isinstance(topo['data_centers'], list) or not topo['data_centers']:
        raise ValueError('topology.data_centers must be a nonempty list')
    dc_ids = set()
    for dc in topo['data_centers']:
        if not isinstance(dc, dict) or set(dc) - {'id', 'wan_node', 'num_servers', 'cpu', 'memory_gb'}:
            raise ValueError('Each data center accepts id, wan_node, num_servers, cpu and memory_gb')
        if not {'id', 'wan_node', 'num_servers'} <= dc.keys():
            raise ValueError('Each data center requires id, wan_node and num_servers')
        if not isinstance(dc['id'], str) or not dc['id'] or '/' in dc['id'] or dc['id'] in dc_ids:
            raise ValueError('Data center IDs must be unique nonempty strings without /')
        dc_ids.add(dc['id'])
        _number(dc['wan_node'], 'dc.wan_node', integer=True)
        if dc['wan_node'] >= wan['num_nodes']:
            raise ValueError('dc.wan_node is outside the WAN')
        _number(dc['num_servers'], 'dc.num_servers', integer=True, positive=True)
        if fabric['type'] == 'fat_tree' and dc['num_servers'] != fabric['fat_tree_k'] ** 3 // 4:
            raise ValueError('For a full k-ary fat tree, num_servers must equal k**3 / 4')
        for key in ('cpu', 'memory_gb'):
            if key in dc:
                _number(dc[key], f'dc.{key}', positive=True)
    _number(work['num_requests'], 'workload.num_requests', integer=True, positive=True)
    for key in ('arrival_rate_per_hour', 'mean_lifetime_hours'):
        _number(work[key], f'workload.{key}', positive=True)
    if work['duration_hours'] is not None:
        _number(work['duration_hours'], 'workload.duration_hours', positive=True)
        if config['control_plane']['latency_mode'] == 'trace':
            raise ValueError('Duration-based workload does not support fixed-length controller traces')
    factors = work['hourly_multipliers']
    if not isinstance(factors, list) or (factors and len(factors) != 24):
        raise ValueError('hourly_multipliers must be empty or contain 24 hourly rates')
    for value in factors:
        _number(value, 'workload.hourly_multipliers')
    if factors and sum(factors) <= 0:
        raise ValueError('Hourly traffic must have a positive daily intensity')
    bursts = work['bursts']
    if type(bursts['enabled']) is not bool:
        raise ValueError('workload.bursts.enabled must be a YAML boolean')
    for key in ('mean_calm_minutes', 'mean_burst_minutes', 'rate_ratio'):
        _number(bursts[key], f'workload.bursts.{key}', positive=True)
    _number(bursts['hotspot_probability'], 'workload.bursts.hotspot_probability')
    if bursts['rate_ratio'] < 1 or bursts['hotspot_probability'] > 1:
        raise ValueError('bursts require rate_ratio >= 1 and hotspot_probability in [0, 1]')
    mix = work['demand_mix']
    if mix['mode'] not in ('uniform', 'phased', 'shuffled'):
        raise ValueError('workload.demand_mix.mode must be uniform, phased or shuffled')
    _number(mix['mean_phase_minutes'], 'demand_mix.mean_phase_minutes', positive=True)
    _number(mix['dominant_probability'], 'demand_mix.dominant_probability')
    _number(mix['heavy_factor'], 'demand_mix.heavy_factor')
    if not 1 / 3 <= mix['dominant_probability'] <= 1 or not 1 <= mix['heavy_factor'] < 3:
        raise ValueError('demand_mix requires dominant_probability in [1/3, 1] and heavy_factor in [1, 3)')
    _number(config['measurement']['warmup_hours'], 'measurement.warmup_hours')
    _number(config['measurement']['bin_s'], 'measurement.bin_s', positive=True)
    if (work['duration_hours'] is not None
            and config['measurement']['warmup_hours'] >= work['duration_hours']):
        raise ValueError('Warm-up must be shorter than workload duration')
    if config['output']['detail'] not in ('full', 'compact', 'summary'):
        raise ValueError('output.detail must be full, compact or summary')
    ingress = work['ingress_nodes']
    if not isinstance(ingress, list) or not ingress or any(
        isinstance(n, bool) or not isinstance(n, int) or not 0 <= n < wan['num_nodes'] for n in ingress
    ) or len(set(ingress)) != len(ingress):
        raise ValueError('workload.ingress_nodes must be distinct WAN node IDs')
    for key in ('vnfs_per_request', 'cpu', 'memory_gb', 'bandwidth_mbps', 'max_latency_ms'):
        bounds = work[key]
        if key == 'max_latency_ms' and bounds is None:
            continue
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f'workload.{key} must be [minimum, maximum]')
        for value in bounds:
            _number(value, f'workload.{key}', integer=key == 'vnfs_per_request', positive=True)
        if bounds[0] > bounds[1]:
            raise ValueError(f'workload.{key} bounds are reversed')
    _number(work['processing_delay_ms'], 'workload.processing_delay_ms')
    if solver['name'] not in ('random', 'first_fit_decreasing', 'best_fit', 'hre', 'dsp_gm',
                              'amodcd', *HYBRID_SOLVERS):
        raise ValueError(f"Unsupported solver.name: {solver['name']}")
    if solver['scope'] not in ('single_dc', 'cross_dc'):
        raise ValueError('solver.scope must be single_dc or cross_dc')
    _number(solver['k_paths'], 'solver.k_paths', integer=True, positive=True)
    for label, value in [('solver.allow_colocation', solver['allow_colocation']),
                         ('workload.return_to_ingress', work['return_to_ingress']),
                         ('power.wan_always_on', config['power']['wan_always_on'])]:
        if not isinstance(value, bool):
            raise ValueError(f'{label} must be a YAML boolean')
    for key, value in config['power'].items():
        if key != 'wan_always_on':
            _number(value, f'power.{key}')
    p = config['power']
    if not p['server_off_w'] <= p['server_idle_w'] <= p['server_peak_w']:
        raise ValueError('Server power must satisfy off <= idle <= peak')
    if p['switch_off_w'] > p['switch_idle_w']:
        raise ValueError('Switch power must satisfy off <= idle')
    amodcd = config['amodcd']
    _number(amodcd['latency_weight'], 'amodcd.latency_weight')
    if amodcd['latency_weight'] > 1:
        raise ValueError('amodcd.latency_weight must be in [0, 1]')
    for key in ('candidates_per_dc', 'history_requests', 'epochs'):
        _number(amodcd[key], f'amodcd.{key}', integer=True, positive=True)
    _number(amodcd['calibration_hours'], 'amodcd.calibration_hours', positive=True)
    _number(amodcd['training_seed'], 'amodcd.training_seed', integer=True)
    if solver['name'] == 'amodcd':
        validate_amodcd_seeds(config, [exp['seed']])
    _validate_hybrid(config)
    _validate_migration(config)
    return config


def _validate_hybrid(config):
    h, control = config['hybrid'], config['control_plane']
    for key in ('max_dcs', 'neighborhood_size', 'candidates_per_vnf', 'max_neighborhoods',
                'max_variables', 'max_backend_calls', 'max_validations'):
        _number(h[key], f'hybrid.{key}', integer=True, positive=True)
    _number(h['validation_top_k'], 'hybrid.validation_top_k', integer=True)
    g = h['guided']
    for key in ('enabled', 'feedback', 'adaptive_validation', 'bound_pruning'):
        if type(g[key]) is not bool:
            raise ValueError(f'hybrid.guided.{key} must be a YAML boolean')
    name = config['solver']['name']
    guided = g['enabled'] or name in ('validation_guided', *PACE_SOLVERS)
    _number(g['pressure_threshold'], 'guided.pressure_threshold')
    _number(g['persistence_requests'], 'guided.persistence_requests', integer=True)
    if g['persistence_requests'] and (name not in PACE_SOLVERS or not g['adaptive_validation']):
        raise ValueError('Persistence requires PACE-SFC with adaptive validation')
    _number(g['incumbent_budget_fraction'], 'guided.incumbent_budget_fraction', positive=True)
    if g['incumbent_budget_fraction'] > 1 or (g['incumbent_budget_fraction'] < 1 and not g['persistence_requests']):
        raise ValueError('The incumbent time share must be in (0, 1] and reserving time requires persistence')
    if type(h['fit_variable_budget']) is not bool:
        raise ValueError('hybrid.fit_variable_budget must be a YAML boolean')
    if h['fit_variable_budget'] and name not in PACE_SOLVERS:
        raise ValueError('Fitting the variable budget requires PACE-SFC')
    if h['placement_encoding'] not in ('one_hot', 'binary_choices'):
        raise ValueError('hybrid.placement_encoding must be one_hot or binary_choices')
    if h['placement_encoding'] == 'binary_choices' and (
            name not in PACE_SOLVERS or h['candidates_per_vnf'] > 2):
        raise ValueError('Binary choices require PACE-SFC with at most two candidates per VNF')
    if g['pressure_threshold'] > 1:
        raise ValueError('guided.pressure_threshold must be in [0, 1]')
    _number(g['controller_utilization_target'], 'guided.controller_utilization_target', positive=True)
    if g['controller_utilization_target'] > 1:
        raise ValueError('guided.controller_utilization_target must be in (0, 1]')
    _number(g['fragmentation_reference_servers'], 'guided.fragmentation_reference_servers', integer=True, positive=True)
    if name in PACE_SOLVERS and (h['qa']['enabled']
            or h['policy']['static_backend'] == 'qa' or h['policy']['quantum_backend'] == 'qa'):
        raise ValueError('PACE-SFC supports CPU backends only')
    for key in ('fragmentation_weight', 'feedback_penalty', 'prior_gain', 'time_weight', 'stale_weight',
                'rack_uplink_weight', 'migration_fragmentation_weight'):
        _number(g[key], f'hybrid.guided.{key}')
    _number(g['profile_history_requests'], 'hybrid.guided.profile_history_requests', integer=True)
    if (g['rack_uplink_weight'] or g['migration_fragmentation_weight']) and name not in PACE_SOLVERS:
        raise ValueError('Rack-aware placement and fragmentation-aware migration require PACE-SFC')
    if g['rack_uplink_weight'] and config['topology']['fabric']['type'] != 'leaf_spine':
        raise ValueError('Rack uplink scoring requires a leaf-spine fabric')
    for key in ('profile_bins', 'minimum_observations', 'exploration_interval'):
        _number(g[key], f'hybrid.guided.{key}', integer=True, positive=True)
    if g['profile_bins'] > 8:
        raise ValueError('guided.profile_bins must not exceed 8')
    _number(g['prior_validation_ms'], 'guided.prior_validation_ms', positive=True)
    _number(g['prior_improvement_probability'], 'guided.prior_improvement_probability')
    if g['prior_improvement_probability'] > 1:
        raise ValueError('guided.prior_improvement_probability must be in [0, 1]')
    milestones = g['validation_milestones']
    if (not isinstance(milestones, list) or not milestones
            or any(type(v) is not int or v < 1 for v in milestones)
            or milestones != sorted(set(milestones))):
        raise ValueError('guided.validation_milestones must be strictly increasing positive integers')
    if guided and milestones[-1] != h['max_validations']:
        raise ValueError('guided final milestone must equal hybrid.max_validations')
    if guided and h['incumbent_solver'] != 'best_fit':
        raise ValueError('Guided search requires a Best-Fit incumbent')
    for label, value in [('hybrid.budget_ms', h['budget_ms']),
                         ('control_plane.decision_timeout_ms', control['decision_timeout_ms'])]:
        _number(value, label, positive=True)
    for value in (h['optimize_existing'], h['qa']['enabled'], control['enabled']):
        if not isinstance(value, bool):
            raise ValueError('hybrid/control flags must be YAML booleans')
    if h['incumbent_solver'] not in ('hre', 'best_fit', 'first_fit_decreasing'):
        raise ValueError('Invalid hybrid.incumbent_solver')
    if name in HYBRID_SOLVERS and name != 'pace_segmented' and (
            config['solver']['scope'] != 'single_dc' or config['solver']['allow_colocation']):
        raise ValueError('Hybrid embedding requires single_dc and allow_colocation: false')
    if name == 'pace_segmented' and config['solver']['scope'] != 'single_dc':
        raise ValueError('The segmented PACE mapper requires single_dc')
    for key, value in h['objective'].items():
        _number(value, f'hybrid.objective.{key}', positive='reference' in key)
    if h['objective']['power_weight'] + h['objective']['latency_weight'] <= 0:
        raise ValueError('At least one objective weight must be positive')
    policy = h['policy']
    if policy['name'] not in ('rule', 'static', 'learned', 'qaoa_probe'):
        raise ValueError('hybrid.policy.name must be rule, static, learned or qaoa_probe')
    _number(policy['probe_interval'], 'policy.probe_interval', integer=True, positive=True)
    if policy['name'] == 'qaoa_probe' and (config['solver']['name'] != 'pace_sfc'
                                          or policy['quantum_backend'] != 'qaoa_sim'):
        raise ValueError('QAOA probing requires PACE-SFC and the CPU QAOA simulator')
    if policy['static_backend'] not in ('exact', 'sa', 'local_search', 'qaoa_sim', 'qa'):
        raise ValueError('Invalid static_backend')
    if policy['quantum_backend'] not in ('qaoa_sim', 'qa'):
        raise ValueError('quantum_backend must be qaoa_sim or qa')
    for key in ('exact_max_assignments',):
        _number(policy[key], f'policy.{key}', positive=True, integer=True)
    for key in ('exact_ms_per_assignment', 'minimum_remaining_ms', 'quantum_expected_gain',
                'quantum_minimum_gain', 'quantum_expected_ms'):
        _number(policy[key], f'policy.{key}', positive=key in ('exact_ms_per_assignment', 'quantum_expected_ms'))
    if not isinstance(policy['model_path'], str) or (policy['name'] == 'learned' and not policy['model_path']):
        raise ValueError('Learned policy requires model_path')
    _number(h['exact']['max_assignments'], 'exact.max_assignments', integer=True, positive=True)
    for key in ('max_steps', 'max_evaluations'):
        _number(h['local_search'][key], f'local_search.{key}', integer=True, positive=True)
    for section, fields in [('sa', ('reads', 'sweeps')), ('qaoa', ('max_variables', 'layers', 'evaluations', 'shots')),
                            ('qa', ('num_reads',))]:
        for key in fields:
            _number(h[section][key], f'{section}.{key}', integer=True, positive=True)
    for key in ('beta_start', 'beta_end'):
        _number(h['sa'][key], f'sa.{key}', positive=True)
    if h['sa']['beta_start'] > h['sa']['beta_end']:
        raise ValueError('sa.beta_start must not exceed beta_end')
    if h['qaoa']['max_variables'] > 20:
        raise ValueError('Statevector simulator is limited to 20 variables to bound memory')
    _number(h['qaoa']['readout_flip_probability'], 'qaoa.readout_flip_probability')
    _number(h['qaoa']['sampling_budget_fraction'], 'qaoa.sampling_budget_fraction', positive=True)
    if h['qaoa']['sampling_budget_fraction'] > 1:
        raise ValueError('QAOA sampling_budget_fraction must be in (0, 1]')
    if h['qaoa']['readout_flip_probability'] > 1:
        raise ValueError('readout_flip_probability must be in [0, 1]')
    qa = h['qa']
    for key in ('annealing_time_us', 'timeout_ms', 'estimated_cost_per_call', 'max_cost_per_run'):
        _number(qa[key], f'qa.{key}', positive=key in ('annealing_time_us', 'timeout_ms'))
    _number(qa['max_calls_per_run'], 'qa.max_calls_per_run', integer=True)
    if not isinstance(qa['solver'], str):
        raise ValueError('qa.solver must be a solver name or empty string')
    if qa['enabled'] and (qa['max_calls_per_run'] == 0 or qa['estimated_cost_per_call'] > qa['max_cost_per_run']):
        raise ValueError('Enabled QA requires a positive call budget and sufficient estimated cost budget')
    _number(control['workers'], 'control_plane.workers', integer=True, positive=True)
    if control['latency_mode'] not in ('modeled', 'measured', 'trace'):
        raise ValueError('latency_mode must be modeled, measured or trace')
    for key in ('base_latency_ms', 'validation_latency_ms'):
        _number(control[key], f'control_plane.{key}')
    for key, value in control['backend_latency_ms'].items():
        _number(value, f'backend_latency_ms.{key}')
    if not isinstance(control['trace_ms'], list):
        raise ValueError('trace_ms must be a list indexed by request ID')
    for value in control['trace_ms']:
        _number(value, 'trace_ms')
    if control['latency_mode'] == 'trace' and len(control['trace_ms']) != config['workload']['num_requests']:
        raise ValueError('trace_ms requires one duration per offered request')
    frag = h['fragmentation']
    if type(frag['enabled']) is not bool:
        raise ValueError('hybrid.fragmentation.enabled must be a YAML boolean')
    if frag['backend'] not in ('standard', 'exact', 'qaoa_sim', 'qaoa_components'):
        raise ValueError('hybrid.fragmentation.backend must be standard, exact, qaoa_sim or qaoa_components')
    for key in ('min_failures', 'max_probes', 'max_plans', 'max_starts_per_hour', 'min_qaoa_variables'):
        _number(frag[key], f'hybrid.fragmentation.{key}', integer=True, positive=True)
    for key in ('history_s', 'max_cost_per_hour'):
        _number(frag[key], f'hybrid.fragmentation.{key}', positive=True)
    if frag['max_probes'] > 8 or frag['min_failures'] > frag['max_probes']:
        raise ValueError('Fragmentation planning requires min_failures <= max_probes <= 8')
    if frag['enabled'] and (config['solver']['name'] != 'pace_sfc' or not control['enabled']
            or g['migration_fragmentation_weight'] or policy['name'] != 'static'
            or policy['static_backend'] != 'exact'):
        raise ValueError('Adaptive fragmentation requires PACE-SFC, an enabled controller, Exact admission and no per-host migration reward')
    if frag['backend'] != 'standard' and (not frag['enabled'] or not config['migration']['enabled']):
        raise ValueError('Chain-aware repacking requires adaptive fragmentation and enabled migration')
    width = 2 * frag['max_probes']
    if frag['backend'] == 'qaoa_sim':
        width = min(width, h['qaoa']['max_variables'])
    if frag['backend'] in ('qaoa_sim', 'qaoa_components') and frag['min_qaoa_variables'] > width:
        raise ValueError('The QAOA threshold exceeds the enabled repacking width')


def _validate_migration(config):
    m = config['migration']
    if not isinstance(m['enabled'], bool):
        raise ValueError('migration.enabled must be a YAML boolean')
    if m['strategy'] not in ('standard', 'lfo_vnm'):
        raise ValueError('migration.strategy must be standard or lfo_vnm')
    lfo = m['lfo']
    for key in ('vnfs_per_round', 'targets_per_vnf', 'population', 'iterations', 'max_starts_per_hour'):
        _number(lfo[key], f'migration.lfo.{key}', positive=True, integer=True)
    for key in ('penalty_base', 'penalty_step', 'max_cost_per_hour', 'overload_threshold', 'crowding_threshold'):
        _number(lfo[key], f'migration.lfo.{key}', positive=True)
    _number(lfo['penalty_growth'], 'migration.lfo.penalty_growth')
    if lfo['overload_threshold'] >= 1 or lfo['crowding_threshold'] > 1:
        raise ValueError('Invalid LFO overload or crowding threshold')
    if m['strategy'] == 'lfo_vnm' and (not m['enabled'] or config['hybrid']['fragmentation']['backend'] != 'standard'
                                       or config['hybrid']['guided']['migration_fragmentation_weight']):
        raise ValueError('Select LFO-VNM as the only enabled migration strategy')
    for key in ('interval_s', 'budget_ms', 'bandwidth_mbps', 'timeout_s', 'max_downtime_s',
                'downtime_budget_s'):
        _number(m[key], f'migration.{key}', positive=True)
    for key in ('max_candidates', 'max_precopy_rounds'):
        _number(m[key], f'migration.{key}', integer=True, positive=True)
    for key in ('cooldown_s', 'decision_latency_ms', 'setup_s', 'restore_s', 'route_update_s',
                'cleanup_s', 'copy_cpu', 'copy_buffer_mb'):
        _number(m[key], f'migration.{key}')
    for key, bounds in m['profile'].items():
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f'migration.profile.{key} must be [minimum, maximum]')
        for value in bounds:
            _number(value, f'migration.profile.{key}')
        if bounds[0] > bounds[1]:
            raise ValueError(f'migration.profile.{key} bounds are reversed')
    if m['profile']['state_mb'][1] == 0 and m['profile']['dirty_rate_mbps'][1] > 0:
        raise ValueError('Zero-state profiles require zero dirty rate')
    for key, value in m['objective'].items():
        _number(value, f'migration.objective.{key}', positive='reference' in key or key == 'horizon_s')
    if m['objective']['energy_weight'] + m['objective']['latency_weight'] <= 0:
        raise ValueError('Migration requires a positive energy or latency weight')
    if m['enabled']:
        if not config['control_plane']['enabled'] or config['control_plane']['latency_mode'] == 'trace':
            raise ValueError('Migration requires an enabled modeled/measured controller')
        if m['restore_s'] + m['route_update_s'] > m['max_downtime_s']:
            raise ValueError('Restore and route update exceed migration downtime limit')
    return config


def load_config(path):
    with Path(path).open(encoding='utf-8') as stream:
        supplied = yaml.safe_load(stream)
    # Explicit marker prevents accidentally treating an old Hydra file as a DC experiment.
    if not isinstance(supplied, dict) or supplied.get('simulation') != 'distributed_dc':
        raise ValueError('The YAML file must declare simulation: distributed_dc')
    # Archived resolved YAMLs used a numeric selector. Normalize on input only.
    hybrid = supplied.get('hybrid')
    guided = hybrid.get('guided') if isinstance(hybrid, dict) else None
    if isinstance(guided, dict) and 'version' in guided:
        selector = guided.pop('version')
        if type(selector) is not int or selector not in (2, 3):
            raise ValueError('Unsupported archived guided solver selector')
        solver = supplied.get('solver')
        if isinstance(solver, dict) and solver.get('name') == 'ahq' and guided.get('enabled'):
            solver['name'] = 'pace_sfc' if selector == 3 else 'validation_guided'
    config = validate_config(_merge(DEFAULTS, supplied))
    model_path = config['hybrid']['policy']['model_path']
    if model_path and not Path(model_path).is_absolute():
        config['hybrid']['policy']['model_path'] = str((Path(path).resolve().parent / model_path).resolve())
    return config
