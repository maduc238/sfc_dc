"""Capture migration candidate pools once and compare solvers on frozen input."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
from importlib.util import find_spec
import json
from math import ceil
from pathlib import Path
import random
from statistics import mean
from uuid import uuid4

import yaml

from virne.distributed.config import DEFAULTS, _merge, _number, validate_config
from virne.distributed.evaluation import _labels, digest
from virne.distributed.experiments import load_study, study_configs
from virne.distributed.hybrid.benchmark import execute_jobs, validate_jobs
from virne.distributed.hybrid.budget import Budget
from virne.distributed.hybrid.packing import PackingProblem
from virne.distributed.runner import _csv, _json, simulate, source_fingerprint


METHODS = ('exact', 'exact_components', 'beam_components', 'qaoa_monolithic', 'qaoa_components')


class Capture:
    def __init__(self, config, limit):
        self.start_s = config['measurement']['warmup_hours'] * 3600
        self.end_s = config['workload']['duration_hours'] * 3600
        self.rng = random.Random(config['experiment']['seed'])
        self.limit = limit
        self.seen = 0
        self.cases = []

    def __call__(self, packing, now, dc, request_id, vnf, target):
        if not self.start_s <= now < self.end_s or len(packing.groups) < 2:
            return
        self.seen += 1
        index = self.seen - 1 if self.seen <= self.limit else self.rng.randrange(self.seen)
        if index >= self.limit:
            return
        case = {'capture_index': self.seen, 'time_s': now, 'dc': dc, 'migrated_request': request_id,
                'migrated_vnf': vnf, 'target': target, 'resources': packing.resources,
                'problem': packing.snapshot()}
        if index == len(self.cases):
            self.cases.append(case)
        else:
            self.cases[index] = case


def _attempt(snapshot, method, qaoa, seed, budget_ms, beam_width):
    budget = Budget(budget_ms)
    problem = PackingProblem.from_snapshot(snapshot)
    stats = Counter()
    warm = incumbent = problem.greedy(budget)
    search = budget.fraction(0.95)  # Leave time for the same final validation across methods.
    complete = False
    try:
        if method == 'exact':
            incumbent, complete = problem.branch_and_bound(search, warm)
        elif method == 'qaoa_monolithic':
            if len(problem.demands) <= qaoa['max_variables']:
                incumbent, _ = problem.qaoa(qaoa, seed, search, stats, warm)
            else:
                stats['size_limited_components'] = 1
        else:
            component_backend = {'exact_components': 'exact', 'beam_components': 'beam',
                                 'qaoa_components': 'qaoa'}[method]
            incumbent, complete = problem.solve_components(component_backend, qaoa, seed, search, stats, warm,
                                                            beam_width=beam_width)
    except TimeoutError:
        pass
    feasible = problem.fits(incumbent)
    value = problem.rank(incumbent)[0] if feasible else None
    warm_value = problem.rank(warm)[0]
    finished = budget.clock()
    on_time = finished < budget.deadline
    elapsed_ms = (finished - budget.started) * 1000
    return {'feasible': feasible, 'on_time': on_time, 'wall_ms': elapsed_ms,
            'certified': complete and method in ('exact', 'exact_components') and feasible and on_time,
            'objective': value, 'placed_sfc': len(incumbent) if feasible else None,
            'selected_options': ' '.join(map(str, incumbent)), 'greedy_objective': warm_value,
            'qaoa_calls': stats['repacking_qaoa_calls'], 'qaoa_sampled_calls': stats['repacking_qaoa_sampled_calls'],
            'qaoa_score_improvements': stats['qaoa_score_improvements'],
            'size_limited_components': stats['size_limited_components'], 'sampled_shots': stats['sampled_shots'],
            'validated_shots': stats['repacking_qaoa_shots'], 'feasible_shots': stats['repacking_qaoa_feasible_shots'],
            'optimizer_evaluations': stats['optimizer_evaluations'],
            'sampled_peak_logical_qubits': stats['peak_logical_qubits'],
            'sampled_cx_per_draw': stats['cx_per_round'], 'sampled_cx_total': stats['sampled_cx']}


def compare_case(case, identity, settings):
    snapshot = case['problem']
    case_hash = digest(case)
    problem = PackingProblem.from_snapshot(snapshot)
    parts = [problem.split(indices) for indices in problem.components()]
    reference_budget = Budget(settings['reference_ms'])
    selected = problem.greedy(reference_budget)
    reference_complete = False
    try:
        selected, reference_complete = problem.solve_components(
            'exact', settings['qaoa'], 0, reference_budget, Counter(), selected)
    except TimeoutError:
        pass
    if reference_complete and not problem.fits(selected):
        raise ValueError(f'Exact component merge violated a shared capacity in case {case_hash}')
    optimal = problem.rank(selected)[0] if reference_complete else None
    qaoa = settings['qaoa']
    resource_labels = case.get('resources')
    binding = Counter()
    if resource_labels is not None:
        for resource, _ in problem.binding_resources():
            kind, name = resource_labels[resource]
            if kind == 'bandwidth' and any('/leaf/' in n for n in name) and any('/spine/' in n for n in name):
                kind = 'uplink'
            binding[kind] += 1
    quantum_parts = [part for part in parts if len(part.groups) > 1]
    geometry = {'qaoa_monolithic': (len(problem.demands), problem.cx_per_draw(qaoa['layers'])),
                'qaoa_components': (max((len(p.demands) for p in quantum_parts), default=0),
                                    sum(p.cx_per_draw(qaoa['layers']) for p in quantum_parts))}

    rows = []
    for budget_ms in settings['budgets_ms']:
        for repeat in range(settings['repeats']):
            seed = int(case_hash[:12], 16) + repeat
            methods = list(METHODS)
            random.Random(seed).shuffle(methods)
            for method in methods:
                result = _attempt(snapshot, method, qaoa, seed, budget_ms, settings['beam_width'])
                if optimal is not None and result['feasible'] and result['objective'] < optimal - 1e-10:
                    raise ValueError(f'A solver beat the certified reference in case {case_hash}')
                gap = (max(0.0, result['objective'] - optimal)
                       if optimal is not None and result['feasible'] else None)
                hit = (result['on_time'] and gap <= settings['max_gap']
                       and result['placed_sfc'] == len(selected)) if gap is not None else None
                width, cx = geometry.get(method, (None, None))
                rows.append({**identity, 'case_sha256': case_hash, 'time_s': case['time_s'], 'dc': case['dc'],
                             'groups': len(problem.groups), 'options': len(problem.demands),
                             'components': len(parts), 'largest_component': max(len(p.demands) for p in parts),
                             'binding_cpu': binding['cpu'], 'binding_memory': binding['memory'],
                             'binding_uplinks': binding['uplink'], 'binding_other_links': binding['bandwidth'],
                             'budget_ms': budget_ms, 'repeat': repeat + 1, 'sampling_seed': seed,
                             'method': method, 'reference_certified': reference_complete,
                             'optimal_placed_sfc': len(selected) if reference_complete else None,
                             'optimal_objective': optimal, 'objective_gap': gap, 'near_optimal_hit': hit,
                             'modeled_peak_logical_qubits': width, 'modeled_cx_per_draw': cx, **result})
    return rows


def _run_trial(task):
    identity, config, case_file, previous, options = task
    # Load NumPy before timed solves. The first backend must not pay for import.
    import numpy  # noqa: F401

    if previous is None:
        capture = Capture(config, options['cases_per_trial'])
        summary = simulate(config, packing_observer=capture)['summary']
        document = {'schema_version': 1, **identity, 'eligible_cases': capture.seen,
                    'workload_sha256': summary['workload_sha256'], 'topology_sha256': digest(config['topology']),
                    'cases': sorted(capture.cases, key=lambda case: case['capture_index'])}
    else:
        with gzip.open(previous / case_file.name, 'rt', encoding='utf-8') as stream:
            document = json.load(stream)
        if document.get('schema_version') != 1 or any(document.get(k) != v for k, v in identity.items()):
            raise ValueError(f'Capture identity mismatch at {previous / case_file.name}')
        if document.get('topology_sha256') != digest(config['topology']):
            raise ValueError(f'Capture topology mismatch at {previous / case_file.name}')
    staged = case_file.with_suffix('.tmp')
    with gzip.open(staged, 'wt', encoding='utf-8') as stream:
        json.dump(document, stream, separators=(',', ':'), allow_nan=False)
    staged.replace(case_file)
    rows = [row for case in document['cases'] for row in compare_case(case, identity, options['benchmark'])]
    return ({**identity, 'eligible_cases': document['eligible_cases'], 'captured_cases': len(document['cases']),
             'workload_sha256': document['workload_sha256']}, rows)


def _report(rows, by_seed=False):
    groups = defaultdict(list)
    keys = ('profile', 'load', 'budget_ms', 'method') + (('seed',) if by_seed else ())
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups[(*key, 'all')].append(row)
        groups[(*key, 'split' if row['components'] > 1 else 'connected')].append(row)
    result = []
    for key, entries in sorted(groups.items()):
        hits = [row['near_optimal_hit'] for row in entries if row['near_optimal_hit'] is not None]
        sampled = [row for row in entries if row['qaoa_sampled_calls']]
        times = sorted(row['wall_ms'] for row in entries)
        result.append({**dict(zip((*keys, 'stratum'), key)),
                       'cases': len({(r['seed'], r['case_sha256']) for r in entries}), 'attempts': len(entries),
                       'certified_attempts': len(hits), 'near_optimal_hits': sum(hits),
                       'near_optimal_rate': mean(hits) if hits else None,
                       'feasible_on_time_rate': mean(r['feasible'] and r['on_time'] for r in entries),
                       'qaoa_sampled_attempts': len(sampled),
                       'qaoa_objective_improvements': sum(bool(r['qaoa_score_improvements']) for r in entries),
                       'size_limited_attempts': sum(bool(r['size_limited_components']) for r in entries),
                       'p95_wall_ms': times[ceil(.95 * len(times)) - 1],
                       **{f'mean_{metric}': mean(r[metric] for r in entries) if entries[0][metric] is not None else None
                          for metric in ('modeled_peak_logical_qubits', 'modeled_cx_per_draw',
                                         'sampled_peak_logical_qubits', 'sampled_cx_total')}})
    return result


def benchmark_design(path):
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    required = {'schema_version', 'simulation', 'study', 'stage', 'profiles', 'rhos', 'output_dir',
                'cases_per_trial', 'max_probes', 'benchmark'}
    if (not isinstance(spec, dict) or not required <= spec.keys() or spec.keys() - required - {'jobs'}
            or spec['schema_version'] != 1 or spec['simulation'] != 'distributed_packing_benchmark'):
        raise ValueError('Invalid distributed packing benchmark YAML')
    for key in ('study', 'stage', 'output_dir'):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ValueError(f'{key} must be a nonempty string')
    profiles = _labels(spec['profiles'], 'profile')
    rhos = spec['rhos']
    if not isinstance(rhos, list) or not rhos or any(type(rho) not in (int, float) for rho in rhos):
        raise ValueError('rhos must contain the offered CPU load ratios')
    for key in ('cases_per_trial', 'max_probes'):
        _number(spec[key], key, integer=True, positive=True)
    study_path = path.parent / spec['study']
    study = load_study(study_path)
    stage = study['stages'].get(spec['stage'])
    if stage is None:
        raise ValueError(f"Unknown benchmark stage: {spec['stage']}")
    spec['jobs'] = validate_jobs(spec.get('jobs', study['execution']['jobs']))
    settings = spec['benchmark']
    if (not isinstance(settings, dict) or set(settings) !=
            {'budgets_ms', 'reference_ms', 'repeats', 'max_gap', 'beam_width', 'qaoa'}):
        raise ValueError('Invalid benchmark solver settings')
    for key in ('repeats', 'beam_width'):
        _number(settings[key], key, integer=True, positive=True)
    _number(settings['max_gap'], 'max_gap')
    _number(settings['reference_ms'], 'reference_ms', positive=True)
    budgets = settings['budgets_ms']
    if not isinstance(budgets, list) or not budgets:
        raise ValueError('budgets_ms must be a nonempty list')
    for value in budgets:
        _number(value, 'budgets_ms', positive=True)
    if len(set(budgets)) != len(budgets):
        raise ValueError('Use distinct wall-clock budgets')
    if find_spec('numpy') is None:
        raise ValueError('The packing benchmark requires NumPy for CPU statevector sampling')
    tasks = []
    method = 'pace_adaptive_exact'
    settings['qaoa'] = _merge(DEFAULTS['hybrid']['qaoa'], settings['qaoa'], 'benchmark.qaoa')
    for profile in profiles:
        configs, design = study_configs('.', rhos, [method], stage['duration_hours'], stage['warmup_hours'],
                                        study_path, detail='summary', profile=profile)
        for (load, _), config in configs.items():
            config['hybrid']['fragmentation']['max_probes'] = spec['max_probes']
            validate_config(_merge(config, {'hybrid': {'qaoa': settings['qaoa']}}))
            for seed in stage['seeds']:
                tasks.append(({'profile': profile, 'load': load, 'seed': seed}, _merge(
                    config, {'experiment': {'seed': seed}})))
        print(f"{profile}: {len(configs) * len(stage['seeds'])} captures on {design['num_servers']} servers", flush=True)
    return spec, tasks


def run_packing_benchmark(path, *, replay=None, validate_only=False):
    spec, captures = benchmark_design(path)
    previous = Path(replay).resolve() / 'cases' if replay is not None else None
    filenames = [f"{identity['profile']}-{identity['load']}-seed-{identity['seed']}.json.gz"
                 for identity, _ in captures]
    if previous is not None and any(not (previous / filename).is_file() for filename in filenames):
        raise ValueError(f'Missing capture files in {previous}; use the same profiles, loads and seeds')
    if validate_only:
        print(f"Valid: {len(captures)} captures, {len(METHODS)} solvers, CPU-only QAOA")
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path(spec['output_dir']).resolve() / f'{stamp}-{uuid4().hex[:8]}'
    (output / 'cases').mkdir(parents=True, exist_ok=False)
    (output / 'report').mkdir()
    _json(output / 'manifest.json', {'schema_version': 1, 'source_sha256': source_fingerprint(),
                                    'replay': str(previous.parent) if previous is not None else None,
                                    'methods': METHODS, 'settings': spec, 'execution': 'CPU statevector'})
    print(f'Campaign: {output}', flush=True)
    tasks = [(identity, config, output / 'cases' / filename, previous, spec)
             for (identity, config), filename in zip(captures, filenames)]
    coverage, rows = [], []
    for capture, attempts in execute_jobs(_run_trial, tasks, spec['jobs']):
        coverage.append(capture)
        rows.extend(attempts)
        print(f"{capture['profile']} {capture['load']} seed {capture['seed']}: "
              f"{capture['captured_cases']}/{capture['eligible_cases']} cases", flush=True)
    _csv(output / 'report' / 'coverage.csv', sorted(coverage, key=lambda r: (r['profile'], r['load'], r['seed'])))
    rows.sort(key=lambda r: (r['profile'], r['load'], r['seed'], r['case_sha256'], r['budget_ms'],
                             r['repeat'], r['method']))
    _csv(output / 'report' / 'runs.csv', rows)
    _csv(output / 'report' / 'summary.csv', _report(rows))
    _csv(output / 'report' / 'by_seed.csv', _report(rows, by_seed=True))
    print(f"Complete: {sum(c['captured_cases'] for c in coverage)} cases, {len(rows)} solver attempts")
    print(f"Report: {output / 'report'}")
    return output
