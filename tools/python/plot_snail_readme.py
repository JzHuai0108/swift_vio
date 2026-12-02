#!/usr/bin/env python3
"""Evaluate SNAIL runs with rigid SE(3) alignment and render README examples.

Without arguments, regenerate the representative figure from included plot data.
To evaluate all recorded runs and refresh those data:
  python3 tools/python/plot_snail_readme.py --dataset-root /path/to/SNAILRadar \
      --batch /path/to/image_overhaul_20261201 --publish-readme

All-run plots/reports go outside this repository, under --output or the batch.
"""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'swiftvio-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

REPO = Path(__file__).resolve().parents[2]
IMAGES = REPO / 'doc/images'
MAX_REFERENCE_GAP_S = 0.5
# Loose gross-divergence screens, not accuracy or tracking-success guarantees.
MAX_SPEED_P95_M_S = 50.0
PATH_LENGTH_RATIO_LIMITS = (0.25, 4.0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_estimate(path):
    """Ignore only short initialization records preceding full-width records."""
    with path.open() as stream:
        header = stream.readline().split()
        columns = [header.index(name) for name in [
            'timestamp(sec)', 'p_WB_W_x(m)', 'p_WB_W_y(m)', 'p_WB_W_z(m)',
            'q_WB_x', 'q_WB_y', 'q_WB_z', 'q_WB_w']]
        rows = []
        skipped = 0
        for row in csv.reader(stream):
            if not row:
                continue
            if len(row) != len(header):
                if not rows and len(row) < len(header):
                    skipped += 1
                    continue
                raise ValueError('Unexpected state record width')
            rows.append([float(row[i]) for i in columns])
    states = np.asarray(rows)
    if len(states) < 3 or not np.isfinite(states).all():
        raise ValueError('Insufficient or nonfinite trajectory')
    if np.any(np.diff(states[:, 0]) <= 0):
        raise ValueError('State timestamps must increase')
    if np.max(np.abs(np.linalg.norm(states[:, 4:8], axis=1) - 1)) > 0.01:
        raise ValueError('Invalid state quaternion norms')
    return states, skipped


def load_lidar_T_imu(path):
    """Use each sequence's published body-to-sensor static transforms."""
    transforms = {}
    for node in ET.parse(path).getroot().findall('node'):
        if node.get('name') not in ['Body_T_Xt32', 'Body_T_Zed2Imu']:
            continue
        values = np.array(node.attrib['args'].split()[:7], dtype=float)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(values[3:7]).as_matrix()
        transform[:3, 3] = values[:3]
        transforms[node.attrib['name']] = transform
    return np.linalg.inv(transforms['Body_T_Xt32']) @ transforms['Body_T_Zed2Imu']


def fit_se3(estimate, reference):
    """Least-squares rigid position alignment, no scale or reflection."""
    source_mean = estimate.mean(axis=0)
    target_mean = reference.mean(axis=0)
    source = estimate - source_mean
    target = reference - target_mean
    u, singular, vt = np.linalg.svd(source.T @ target)
    if singular[1] < max(singular[0], 1) * 1e-10:
        raise ValueError('Trajectory is too close to a line for SE(3) alignment')
    correction = np.diag([1, 1, np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    translation = target_mean - rotation @ source_mean
    return rotation, translation


def reference_data(path, lidar_T_imu):
    poses = np.loadtxt(path, ndmin=2)
    if poses.shape[1] != 8 or not np.isfinite(poses).all():
        raise ValueError('Expected finite TUM-format reference poses')
    if np.any(np.diff(poses[:, 0]) <= 0):
        raise ValueError('Reference timestamps must increase')
    rotations = Rotation.from_quat(poses[:, 4:8])
    imu_positions = poses[:, 1:4] + rotations.apply(lidar_T_imu[:3, 3])
    # Center before fitting to avoid carrying large UTM coordinates into the SVD.
    origin = imu_positions[0].copy()
    return dict(time=poses[:, 0], lidar_position=poses[:, 1:4], rotation=rotations,
                position=imu_positions - origin, origin=origin,
                lidar_T_imu=lidar_T_imu,
                length_m=float(np.linalg.norm(np.diff(imu_positions, axis=0), axis=1).sum()))


def associate(states, reference):
    times = states[:, 0]
    ref_times = reference['time']
    indices = np.searchsorted(ref_times, times, side='right') - 1
    indices = np.clip(indices, 0, len(ref_times) - 2)
    gaps = ref_times[indices + 1] - ref_times[indices]
    mask = ((times >= ref_times[0]) & (times <= ref_times[-1]) &
            (gaps <= MAX_REFERENCE_GAP_S))
    selected = times[mask]
    if len(selected) < 3:
        raise ValueError('Insufficient timestamp overlap with reference')
    positions = np.column_stack([
        np.interp(selected, ref_times, reference['lidar_position'][:, i])
        for i in range(3)])
    # Interpolate LiDAR translation and rotation before applying the lever arm.
    rotations = Slerp(ref_times - ref_times[0], reference['rotation'])(selected - ref_times[0])
    positions += rotations.apply(reference['lidar_T_imu'][:3, 3])
    return mask, positions - reference['origin']


def evaluate_run(folder, reference):
    status = json.loads((folder / 'run_status.json').read_text())
    if not status.get('complete'):
        return dict(complete=False, reason='Fit did not complete', errors=status.get('errors', [])), None
    path = folder / 'swift_vio.csv'
    states, skipped = load_estimate(path)
    mask, truth = associate(states, reference)
    selected = states[mask]
    rotation, translation = fit_se3(selected[:, 1:4], truth)
    aligned = selected[:, 1:4] @ rotation.T + translation
    error = aligned - truth
    distances = np.linalg.norm(error, axis=1)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    duration = reference['time'][-1] - reference['time'][0]
    report = dict(complete=True, states=len(states), matched_states=len(selected),
        skipped_initialization_rows=skipped,
        matched_fraction=float(mask.mean()),
        time_coverage=float((selected[-1, 0] - selected[0, 0]) / duration),
        position_rmse_m=float(np.sqrt(np.mean(distances ** 2))),
        position_median_m=float(np.median(distances)),
        position_p95_m=float(np.percentile(distances, 95)),
        estimated_length_m=float(np.linalg.norm(np.diff(selected[:, 1:4], axis=0), axis=1).sum()),
        T_reference_local_estimator=transform.tolist(), source_csv_sha256=digest(path),
        run_manifest=json.loads((folder / 'run_manifest.json').read_text()))
    speed = np.linalg.norm(np.diff(states[:, 1:4], axis=0), axis=1) / np.diff(states[:, 0])
    report['position_speed_p95_m_s'] = float(np.percentile(speed, 95))
    report['nav_speed_p95_m_s'] = status['statistics']['navigation_summary']['speed_p50_p95_max_m_s'][1]
    report['path_length_ratio'] = report['estimated_length_m'] / reference['length_m']
    flags = []
    if max(report['nav_speed_p95_m_s'], report['position_speed_p95_m_s']) > MAX_SPEED_P95_M_S:
        flags.append('95th-percentile speed exceeds 50 m/s')
    if not PATH_LENGTH_RATIO_LIMITS[0] <= report['path_length_ratio'] <= PATH_LENGTH_RATIO_LIMITS[1]:
        flags.append('Estimated/reference path-length ratio outside [0.25, 4]')
    report['gross_divergence_flags'] = flags
    report['passes_gross_divergence_screen'] = not flags
    # CSV stamps are already state epochs; do not add the fitted td again.
    return report, dict(time=selected[:, 0], reference=truth, estimate=aligned, error=distances)


def draw_trajectory(axis, reference, runs, title):
    axis.plot(reference[:, 0], reference[:, 1], color='0.2', linestyle='--',
              linewidth=1.5, label='Full reference', zorder=3)
    for seed, points in sorted(runs.items()):
        axis.plot(points[:, 0], points[:, 1], linewidth=1.1,
                  color='tab:blue' if seed == 0 else 'tab:orange',
                  label=f'SwiftVIO')
    axis.scatter(reference[0, 0], reference[0, 1], color='black', marker='o', s=17, zorder=4)
    axis.scatter(reference[-1, 0], reference[-1, 1], color='crimson', marker='*', s=45, zorder=4)
    axis.set(title=title, xlabel='Local reference east (m)', ylabel='Local reference north (m)')
    axis.set_aspect('equal', adjustable='datalim')
    axis.grid(alpha=0.25)


def choose_examples(reports):
    """Choose by platform and reference length/date, never by APE ranking."""
    selected = []
    for platform in ['Handheld', 'Ebike', 'SUV']:
        candidates = [r for r in reports if r['platform'] == platform and r.get('primary_seed_ms') is not None
                      and r['runs'][str(r['primary_seed_ms'])]['time_coverage'] >= 0.95
                      and r['runs'][str(r['primary_seed_ms'])]['matched_fraction'] >= 0.98]
        candidates.sort(key=lambda r: (r['reference_length_m'], r['sequence']))
        if len(candidates) < 2:
            raise ValueError('Need two completed, covered examples for ' + platform)
        if platform == 'Ebike':
            # Maintainer replaced 20231007/data4 after inspecting its late divergence.
            requested = ['20231105_aft/data2', '20231105/data2']
            selected += [next(r for r in candidates if r['sequence'] == seq) for seq in requested]
        elif platform == 'SUV':
            # Retain the example explicitly suggested in the maintainer's request.
            requested = next(r for r in candidates if r['sequence'] == '20240123/data3')
            remaining = [r for r in candidates if r['sequence'].split('/')[0] != '20240123']
            target_length = np.percentile([r['reference_length_m'] for r in candidates], 75)
            other = min(remaining, key=lambda r: abs(r['reference_length_m'] - target_length))
            selected += sorted([requested, other], key=lambda r: r['reference_length_m'])
        else:
            pairs = list(itertools.combinations(range(len(candidates)), 2))
            def score(pair):
                i, j = pair
                same_date = candidates[i]['sequence'].split('/')[0] == candidates[j]['sequence'].split('/')[0]
                value = abs(i / (len(candidates)-1) - 0.25) + abs(j / (len(candidates)-1) - 0.75) + 0.5 * same_date
                return value, -abs(candidates[i]['reference_length_m'] - candidates[j]['reference_length_m'])
            selected += [candidates[i] for i in min(pairs, key=score)]
    return selected


def publish_examples(selected, arrays, output):
    path = output / 'snail_representative_trajectories.csv'
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(alignment='Rigid SE(3), full matched 3D positions, scale fixed to one',
        reference='zip/full_trajs/*/*/utm50r_T_xt32.txt, converted to ZED IMU origin',
        interpolation='Linear LiDAR translation and quaternion SLERP; no extrapolation; gaps <=0.5s',
        time='Original CSV state epochs, no optimized temporal alignment or added td',
        selection='Two per platform by route/date diversity; ebike short route replaced after endpoint-divergence review; retain requested 20240123/data3',
        seed_policy='Prefer seed 0; seed 60 only if seed 0 failed or was flagged as grossly divergent',
        gross_divergence_screen=dict(max_speed_p95_m_s=MAX_SPEED_P95_M_S,
                                    path_length_ratio_limits=PATH_LENGTH_RATIO_LIMITS),
        estimator='Stereo SlidingWindowFilter, fixed geometry and 14.4ms readout, estimated camera delays',
        timeline='Existing hybrid camera-refresh runs, not the proposed fresh shared-IMU-clock rebuild',
        examples=[])
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['sequence', 'platform', 'kind', 'time_s', 'x_m', 'y_m', 'z_m'])
        for report in selected:
            sequence = report['sequence']
            saved = arrays[sequence]
            start = saved['reference']['time'][0]
            for kind, times, positions in [
                    ('reference', saved['reference']['time'], saved['reference']['position']),
                    ('swiftvio', saved['runs'][report['primary_seed_ms']]['time'],
                     saved['runs'][report['primary_seed_ms']]['estimate'])]:
                # Downsample only after full-resolution alignment and scoring.
                keep = np.unique(np.r_[np.arange(0, len(times), 5), len(times)-1])
                for index in keep:
                    writer.writerow([sequence, report['platform'], kind,
                                     f'{times[index]-start:.9f}', *[f'{v:.7f}' for v in positions[index]]])
            seed = report['primary_seed_ms']
            primary = report['runs'][str(seed)]
            # Publish scientific provenance, not local machine paths or launch logs.
            manifest = primary['run_manifest']
            public_result = {key: value for key, value in primary.items() if key != 'run_manifest'}
            public_result['input_sha256'] = manifest['input_sha256']
            public_result['config_sha256'] = manifest['config_sha256']
            public_result['executable_sha256'] = manifest['executable_sha256']
            public_report = {key: value for key, value in report.items() if key != 'runs'}
            public_report['runs'] = {str(seed): public_result}
            metadata['examples'].append(public_report)
    metadata['plot_data_sha256'] = digest(path)
    save_json(output / 'snail_representative_provenance.json', metadata)
    render_examples(output)


def render_examples(folder):
    metadata = json.loads((folder / 'snail_representative_provenance.json').read_text())
    data = folder / 'snail_representative_trajectories.csv'
    if digest(data) != metadata['plot_data_sha256']:
        raise ValueError('Plot data hash differs from provenance')
    with data.open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.6))
    for index, report in enumerate(metadata['examples']):
        axis = axes[index % 2, index // 2]
        sequence = report['sequence']
        subsets = {}
        for kind in ['reference', 'swiftvio']:
            subsets[kind] = np.array([[float(row[k]) for k in ['x_m', 'y_m', 'z_m']]
                for row in rows if row['sequence'] == sequence and row['kind'] == kind])
        seed = report['primary_seed_ms']
        rmse = report['runs'][str(seed)]['position_rmse_m']
        title = f"{report['platform']} · {sequence}\n3D position RMSE: {rmse:.2f} m"
        draw_trajectory(axis, subsets['reference'], {seed: subsets['swiftvio']}, title)
        axis.legend(fontsize=7, loc='best')
    fig.suptitle('SwiftVIO on SNAIL Radar — rigid SE(3) alignment to full reference trajectories', fontsize=14)
    fig.text(0.5, 0.015, 'Stereo sliding-window filter; no loop closure.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(folder / 'snail_representative_trajectories.png', dpi=190)
    fig.savefig(folder / 'snail_representative_trajectories.pdf')
    plt.close(fig)


def publish_timing_example(batch, destination):
    source = batch / 'review_plots/20240123/data3/comparison.png'
    if not source.exists():
        return
    shutil.copy2(source, destination / 'snail_20240123_data3_timing.png')
    path = destination / 'snail_representative_provenance.json'
    metadata = json.loads(path.read_text())
    timing = dict(sequence='20240123/data3', figure_sha256=digest(source), runs=[])
    for seed in [0, 60]:
        folder = batch / 'vio/20240123/data3' / f'seed{seed}'
        status = json.loads((folder / 'run_status.json').read_text())
        timing['runs'].append(dict(seed_ms=seed, source_csv_sha256=digest(folder / 'swift_vio.csv'),
            tail_median_td_s=status['statistics']['tail_median_td_s']))
    metadata['timing_example'] = timing
    save_json(path, metadata)


def update_readme_results(reports, selected):
    rows = ['| Platform | Sequence | Reference length (km) | 3D position RMSE (m) |',
            '| --- | --- | ---: | ---: |']
    for report in selected:
        result = report['runs'][str(report['primary_seed_ms'])]
        rows.append(f"| {report['platform']} | {report['sequence']} | "
                    f"{report['reference_length_m']/1000:.2f} | {result['position_rmse_m']:.2f} |")
    counts = Counter(report['status'] for report in reports)
    status = (f"All **{len(reports)} sequences** were checked: **{counts['screened_completion']}** "
              f"had at least one completion passing coarse divergence screens, "
              f"**{counts['gross_divergence']}** had completed but grossly divergent trajectories, "
              f"and **{counts['fit_failed']}** had no completed fit.")
    path = REPO / 'README.md'
    text = path.read_text()
    for label, content in [('table', '\n'.join(rows)), ('status', status)]:
        if f'<!-- snail-{label}:start -->' not in text or f'<!-- snail-{label}:end -->' not in text:
            continue  # Respect maintainer removal of an optional generated block.
        start = text.index(f'<!-- snail-{label}:start -->') + len(f'<!-- snail-{label}:start -->')
        end = text.index(f'<!-- snail-{label}:end -->', start)
        text = text[:start] + '\n' + content + '\n' + text[end:]
    path.write_text(text)


def evaluate_all(dataset, batch, output, publish):
    output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((batch / 'inventory.json').read_text())['sequences']
    reports = []
    arrays = {}
    for item in inventory:
        sequence = item['sequence']
        platform = dict(handheld='Handheld', ebike='Ebike', zongmu='SUV')[item['raw'].split('/')[0]]
        ref_path = dataset / 'zip/full_trajs' / sequence / 'utm50r_T_xt32.txt'
        tf_path = dataset / 'zip/tmp' / sequence / 'tf_static.launch'
        reference = reference_data(ref_path, load_lidar_T_imu(tf_path))
        report = dict(sequence=sequence, platform=platform,
            reference_length_m=reference['length_m'], reference_sha256=digest(ref_path),
            extrinsic_sha256=digest(tf_path), lidar_T_imu=reference['lidar_T_imu'].tolist(),
            runs={}, primary_seed_ms=None)
        saved = dict(reference=reference, runs={})
        for seed in [0, 60]:
            try:
                result, values = evaluate_run(batch / 'vio' / sequence / f'seed{seed}', reference)
            except (ValueError, KeyError, OSError) as error:
                result, values = dict(complete=False, reason=str(error)), None
            report['runs'][str(seed)] = result
            if values is not None:
                saved['runs'][seed] = values
                if report['primary_seed_ms'] is None and result['passes_gross_divergence_screen']:
                    report['primary_seed_ms'] = seed
        report['status'] = ('screened_completion' if report['primary_seed_ms'] is not None else
                            'gross_divergence' if saved['runs'] else 'fit_failed')
        if saved['runs']:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
            draw_trajectory(axes[0], reference['position'],
                {s: v['estimate'] for s, v in saved['runs'].items()}, f'{platform} · {sequence}')
            axes[0].legend(fontsize=8)
            for seed, values in saved['runs'].items():
                rmse = report['runs'][str(seed)]['position_rmse_m']
                axes[1].plot(values['time'] - reference['time'][0], values['error'],
                    label=f'Seed {seed} ms; RMSE {rmse:.2f} m', linewidth=1)
            axes[1].set(xlabel='Time from reference start (s)', ylabel='3D position error (m)')
            axes[1].grid(alpha=0.25)
            axes[1].legend(fontsize=8)
            fig.suptitle(f"SE(3), scale=1; ZED IMU origins; no temporal fit · {report['status']}")
            fig.tight_layout()
            destination = output / 'plots' / sequence
            destination.mkdir(parents=True, exist_ok=True)
            fig.savefig(destination / 'trajectory_se3.png', dpi=150)
            fig.savefig(destination / 'trajectory_se3.pdf')
            plt.close(fig)
        reports.append(report)
        arrays[sequence] = saved
        print(sequence, 'primary seed:', report['primary_seed_ms'], flush=True)

    chosen = choose_examples(reports)
    save_json(output / 'evaluation.json', dict(alignment='SE(3), no scale, no time fitting',
        reference_max_gap_s=MAX_REFERENCE_GAP_S,
        gross_divergence_screen=dict(max_speed_p95_m_s=MAX_SPEED_P95_M_S,
                                    path_length_ratio_limits=PATH_LENGTH_RATIO_LIMITS), reports=reports,
        selected_sequences=[r['sequence'] for r in chosen]))
    with (output / 'summary.csv').open('w', newline='') as stream:
        fields = ['sequence', 'platform', 'seed_ms', 'complete', 'reference_length_m',
                  'position_rmse_m', 'position_p95_m', 'time_coverage', 'matched_fraction',
                  'passes_gross_divergence_screen', 'nav_speed_p95_m_s',
                  'position_speed_p95_m_s', 'path_length_ratio', 'reason']
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for report in reports:
            for seed, result in report['runs'].items():
                row = dict(sequence=report['sequence'], platform=report['platform'],
                           seed_ms=seed, reference_length_m=report['reference_length_m'])
                row.update({key: result[key] for key in fields if key in result})
                writer.writerow(row)
    destination = IMAGES if publish else output / 'representatives'
    publish_examples(chosen, arrays, destination)
    publish_timing_example(batch, destination)
    if publish:
        update_readme_results(reports, chosen)
    print('Saved all-sequence evaluation:', output)
    print('Selected:', ', '.join(r['sequence'] for r in chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--publish-readme', action='store_true')
    args = parser.parse_args()
    if args.batch:
        if not args.dataset_root:
            parser.error('--batch requires --dataset-root')
        evaluate_all(args.dataset_root, args.batch,
                     args.output or args.batch / 'trajectory_evaluation', args.publish_readme)
    else:
        render_examples(args.output or IMAGES)


if __name__ == '__main__':
    main()
