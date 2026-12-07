"""Validate distributed results and compare methods on matched seeds."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from virne.distributed.evaluation import checked_result, digest, environment_hash, match_workload, read_json
from virne.distributed.hybrid.benchmark import METRICS, PAIRED_METRICS
from virne.distributed.operations import DEMAND_RATIOS, REGIONAL_RATIOS


IDENTITY = ('campaign_id', 'scenario', 'profile', 'stage', 'load', 'offered_cpu_ratio', 'method')
MATCHED_METRICS = (*PAIRED_METRICS, 'window_migrations_completed', 'window_queue_expirations',
                   'window_rejected_compute', 'window_rejected_bandwidth', 'window_mean_peak_rack_uplink_utilization',
                   'window_fast_admissions', 'window_fragmentation_rejections',
                   'window_repacking_migrations', 'window_repacking_predicted_probe_gain',
                   'validation_attempts', 'phase_validation_wall_time_ms', 'backend_wall_time_ms',
                   *('window_' + key for key in (*REGIONAL_RATIOS, *DEMAND_RATIOS)))
INTERVAL = ('mean', 'bootstrap_95_low', 'bootstrap_95_high')
REPORT_METRICS = (
    ('Nhận (%)', 'window_acceptance_ratio', 100, 2),
    ('VNF-giờ', 'window_served_vnf_hours', 1, 1),
    ('kWh/VNF-giờ', 'window_energy_kwh_per_served_vnf_hour', 1, 4),
    ('P95 nhận (ms)', 'window_p95_admission_delay_ms', 1, 1),
    ('Từ chối CPU/RAM', 'window_rejected_compute', 1, 1),
    ('Từ chối băng thông', 'window_rejected_bandwidth', 1, 1),
    ('Lần chuyển', 'window_migrations_completed', 1, 1),
    ('Chi phí chuyển', 'window_migration_normalized_cost', 1, 2),
    ('Downtime (s)', 'window_migration_downtime_s', 1, 2),
    ('Lượt QAOA migration', 'window_repacking_qaoa_sampled_calls', 1, 1),
)


def _child(parent, name, filename, checksum):
    if not isinstance(name, str) or Path(name).name != name or name in {'.', '..', ''}:
        raise ValueError(f'Invalid directory name in {parent}')
    directory = parent / name
    metadata = read_json(directory / filename)
    if digest(metadata) != checksum:
        raise ValueError(f'Index checksum mismatch at {directory / filename}')
    return directory, metadata


def _methods(root):
    if (root / 'method.json').is_file():
        yield root, read_json(root / 'method.json')
        return
    if (root / 'scenario.json').is_file():
        scenarios = [(root, read_json(root / 'scenario.json'))]
    elif (root / 'campaign.json').is_file():
        campaign = read_json(root / 'campaign.json')
        scenarios = [_child(root, name, 'scenario.json', checksum)
                     for name, checksum in campaign['scenarios'].items()]
    else:
        raise ValueError(f'{root} must contain campaign.json, scenario.json or method.json')
    for directory, scenario in scenarios:
        for method in scenario['methods']:
            yield _child(directory, method, 'method.json', scenario['method_hashes'][method])


def _interval(values, draws):
    if not values:
        return None, None, None
    data = np.array(values, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError('A summary contains a non-finite metric')
    average = float(data.mean())
    n = len(data)
    if n == 1:
        return average, None, None
    if n not in draws:
        draws[n] = np.random.default_rng(1701).integers(n, size=(4000, n))
    low, high = np.quantile(data[draws[n]].mean(axis=1), [.025, .975])
    return average, float(low), float(high)


def _csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _print_comparison(rows):
    columns = [('accept %', 'window_acceptance_ratio', 100, 2),
               ('P95 ms', 'window_p95_admission_delay_ms', 1, 1),
               ('kWh/VNF-h', 'window_energy_kwh_per_served_vnf_hour', 1, 4),
               ('migration cost', 'window_migration_normalized_cost', 1, 2)]
    for scenario, load in dict.fromkeys((row['scenario'], row['load']) for row in rows):
        print(f'\n{scenario} / {load}   (mean across seeds)')
        print(f'{"method":<24}' + ''.join(f'{name:>16}' for name, *_ in columns))
        for row in rows:
            if (row['scenario'], row['load']) == (scenario, load):
                values = [f'{row[key] * scale:.{digits}f}' if row[key] is not None else '-'
                          for _, key, scale, digits in columns]
                print(f'{row["method"]:<24}' + ''.join(f'{v:>16}' for v in values))


def _write_comparison(path, summaries, indices, trials):
    lines = ['# So sánh phương pháp trên distributed cloud', '',
             f'Chiến dịch `{summaries[0]["campaign_id"]}` hoàn tất {trials} lượt.', '']
    grouped = {}
    for row in summaries:
        grouped.setdefault(row['scenario'], {}).setdefault(row['offered_cpu_ratio'], []).append(row)
    for scenario, loads in grouped.items():
        index = indices[scenario]
        lines.extend([
            f'## {scenario}', '',
            f'{index["num_data_centers"]} DC, {index["num_servers"]} server, '
            f'{index["duration_hours"]:g} giờ mỗi lượt, bỏ {index["warmup_hours"]:g} giờ khởi động. '
            f'{len(index["seeds"])} seed ghép cặp, tối đa {index["jobs"]} tiến trình.', '',
        ])
        for load, rows in loads.items():
            headers = ['Phương pháp', *(label for label, *_ in REPORT_METRICS)]
            lines.extend([f'### Tải CPU chào vào {load:.0%}', '',
                          '| ' + ' | '.join(headers) + ' |',
                          '| ' + ' | '.join(['---'] + ['---:'] * len(REPORT_METRICS)) + ' |'])
            for row in rows:
                values = [f'{row[key] * scale:.{digits}f}' if row.get(key) is not None else '—'
                          for _, key, scale, digits in REPORT_METRICS]
                lines.append('| ' + ' | '.join([f'`{row["method"]}`', *values]) + ' |')
            lines.append('')
    lines.extend([
        'Mỗi ô là trung bình qua các seed trong cửa sổ đo. Chi phí chuyển dùng đơn vị chuẩn hóa. '
        'P95 nhận đo thời gian từ khi request đến đến khi controller nhận request.', '',
        '- [Số liệu theo seed và hash của workload](by_seed.csv)',
        '- [Toàn bộ chỉ số trung bình](summary.csv)',
        '- [Khoảng bootstrap theo seed](intervals.csv)',
        '- [Chênh lệch trên cùng seed và mức tải](paired.csv)',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def summarize(directory, *, show_comparison=False):
    root = Path(directory).resolve()
    groups, indices, offered = {}, {}, {}
    for folder, index in _methods(root):
        scenario, method = index['scenario'], index['method']
        indices[scenario] = index
        for load_info in index['loads']:
            load = load_info['load']
            template = yaml.safe_load((folder / load / 'config.yaml').read_text(encoding='utf-8'))
            if (digest(template) != index['configs'][load]['sha256']
                    or environment_hash(template) != index['configs'][load]['environment_sha256']):
                raise ValueError(f'Config checksum mismatch at {folder / load}')
            identity = {'campaign_id': index['campaign_id'], 'scenario': scenario, 'method': method,
                        'stage': index['stage'], 'profile': index['profile'], 'load': load,
                        'offered_cpu_ratio': load_info['offered_cpu_ratio']}
            key = (scenario, load, method)
            if key in groups:
                raise ValueError(f'Duplicate method and load: {key}')
            rows = {}
            for seed in sorted(index['seeds']):
                trial_dir = folder / load / f'seed-{seed}'
                row = checked_result(trial_dir, index, load, seed)
                match_workload(offered, row)
                rows[seed] = {**row, **identity}
            groups[key] = identity, rows

    summaries, intervals, pairs, by_seed, draws = [], [], [], [], {}
    for (scenario, load, method), (identity, rows) in groups.items():
        by_seed.extend(rows.values())
        wide = {**identity, 'seeds': len(rows)}
        for metric in METRICS:
            values = [r[metric] for r in rows.values() if r.get(metric) is not None]
            stats = dict(zip(INTERVAL, _interval(values, draws)))
            intervals.append({**identity, 'metric': metric, 'seeds': len(rows), 'valid_seeds': len(values), **stats})
            wide[metric] = stats['mean']
        summaries.append(wide)
        for reference in indices[scenario]['references']:
            baseline = groups.get((scenario, load, reference))
            if method == reference or baseline is None:
                continue
            baseline_rows = baseline[1]
            if rows.keys() != baseline_rows.keys():
                raise ValueError(f'Seed sets differ for {scenario}/{load}/{method} and {reference}')
            for metric in MATCHED_METRICS:
                scale = 100 if metric.endswith('acceptance_ratio') else 1
                deltas = [scale * (r[metric] - baseline_rows[s][metric]) for s, r in rows.items()
                          if r.get(metric) is not None and baseline_rows[s].get(metric) is not None]
                if not deltas and not any(metric in r for r in rows.values()):
                    continue
                mean, low, high = _interval(deltas, draws)
                pairs.append({**identity, 'reference': reference, 'metric': metric,
                              'unit': 'percentage_points' if scale == 100 else 'metric_unit',
                              'paired_seeds': len(deltas), 'mean_delta': mean,
                              'bootstrap_95_low': low, 'bootstrap_95_high': high})
    report = root / 'report'
    report.mkdir(exist_ok=True)
    # Validate all inputs first, then publish each finished CSV on the same filesystem.
    with TemporaryDirectory(dir=report) as staging:
        work = Path(staging)
        _csv(work / 'by_seed.csv', (*IDENTITY, 'seed', 'execution_jobs', 'num_servers', 'num_data_centers',
                                    'source_sha256', 'config_sha256', 'environment_sha256', 'workload_sha256',
                                    'migration_profiles_sha256', 'traffic_regime_sha256', *METRICS), by_seed)
        _csv(work / 'summary.csv', (*IDENTITY, 'seeds', *METRICS), summaries)
        _csv(work / 'intervals.csv', (*IDENTITY, 'metric', 'seeds', 'valid_seeds', *INTERVAL), intervals)
        _csv(work / 'paired.csv', (*IDENTITY, 'reference', 'metric', 'unit', 'paired_seeds', 'mean_delta',
                                   'bootstrap_95_low', 'bootstrap_95_high'), pairs)
        _write_comparison(work / 'comparison.md', summaries, indices, len(by_seed))
        for item in work.iterdir():
            item.replace(report / item.name)
    if show_comparison:
        _print_comparison(summaries)
    print(f'{len(by_seed)} trials, {len(summaries)} method/load groups. Report: {report}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', type=Path, required=True, help='Campaign, scenario or method directory')
    try:
        summarize(parser.parse_args().dir, show_comparison=True)
    except (KeyError, OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
