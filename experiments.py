# -*- coding: utf-8 -*-
"""Дополнительные эксперименты HW4: отбраковка, undistort, SGBM, чувствительность."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import calib3d as hw


def load_case(folder):
    folder = Path(folder)
    left = hw.read_image(folder / 'left.png')
    right = hw.read_image(folder / 'right.png')
    with np.load(folder / 'gt.npz', allow_pickle=False) as data:
        truth = data['disparity'].astype(np.float64)
        valid = data['valid'].astype(bool)
        K = data['K'].astype(np.float64)
        baseline = float(data['baseline_m'])
        doffs = float(data['doffs'])
    return left, right, truth, valid, K, baseline, doffs


def colorize(values, invalid=None):
    values = np.asarray(values, np.float64)
    finite = np.isfinite(values)
    low, high = np.percentile(values[finite], 2), np.percentile(values[finite], 98)
    scale = 255.0 / max(high - low, 1e-9)
    clean = np.where(finite, (values - low) * scale, 0.0)
    image = np.clip(clean, 0, 255).astype(np.uint8)
    image = cv2.applyColorMap(image, cv2.COLORMAP_TURBO)
    if invalid is not None:
        image[invalid] = 0
    return image


def calibration_study(folder, columns, rows, square_m, out):
    objects, images, size, names = hw.detect_board(folder, columns, rows, square_m)
    before = hw.calibrate(objects, images, size)
    errors = before[-1]
    study = dict(n_images=len(names), names=names, rms=before[0],
                 K=before[1].tolist(), dist=before[2].ravel().tolist(),
                 per_image_rms=errors.tolist(), thresholds=[], subsets=[])
    for threshold in (0.25, 0.3, 0.35, 0.4):
        keep = errors <= threshold
        if keep.sum() < 3:
            continue
        kept_objects = [o for o, k in zip(objects, keep) if k]
        kept_images = [p for p, k in zip(images, keep) if k]
        rms, K, dist, _, _, per_image = hw.calibrate(kept_objects, kept_images, size)
        study['thresholds'].append(dict(
            max_error=threshold, kept=int(keep.sum()),
            rejected=[names[i] for i in range(len(names)) if not keep[i]],
            rms=rms, K=K.tolist(), dist=dist.ravel().tolist(),
            fx=float(K[0, 0]), fy=float(K[1, 1]),
            cx=float(K[0, 2]), cy=float(K[1, 2]),
            max_per_image=float(per_image.max())))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(names))
    for count in (5, 10, 15, len(names)):
        index = order[:count]
        rms, K, dist, _, _, _ = hw.calibrate(
            [objects[i] for i in index], [images[i] for i in index], size)
        study['subsets'].append(dict(
            n=int(count), index=index.tolist(), rms=rms, K=K.tolist(),
            fx=float(K[0, 0]), fy=float(K[1, 1]),
            cx=float(K[0, 2]), cy=float(K[1, 2])))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'calibration-study.json').write_text(
        json.dumps(study, indent=2), encoding='utf-8')
    return study


def undistort_preview(calibration, source, target, out):
    calibration = Path(calibration)
    data = json.loads(calibration.read_text(encoding='utf-8'))
    K = np.float64(data['K'])
    dist = np.float64(data['distortion'])
    image = hw.read_image(source)
    keep, _ = cv2.getOptimalNewCameraMatrix(K, dist, image.shape[1::-1], 0)
    map_x, map_y = cv2.initUndistortRectifyMap(
        K, dist, None, keep, image.shape[1::-1], cv2.CV_32FC1)
    fixed = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = image.copy()
    for x in range(0, image.shape[1], 40):
        cv2.line(lines, (x, 0), (x, image.shape[0]), (0, 0, 255), 1)
    fixed_lines = cv2.remap(lines, map_x, map_y, cv2.INTER_LINEAR)
    pair = np.hstack([lines, fixed_lines])
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / Path(target).name), pair)
    return float(data['rms_after']) if 'rms_after' in data else None


def epipolar_check(cases, sample_root):
    """Медиана |Δy| у совпавших точек уже ректифицированных пар (ORB + ratio test)."""
    sample_root = Path(sample_root)
    orb = cv2.ORB_create(2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    report = {}
    for case in cases:
        folder = sample_root / case
        gray_left = cv2.cvtColor(hw.read_image(folder / 'left.png'), cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(hw.read_image(folder / 'right.png'), cv2.COLOR_BGR2GRAY)
        keys_left, desc_left = orb.detectAndCompute(gray_left, None)
        keys_right, desc_right = orb.detectAndCompute(gray_right, None)
        pairs = matcher.knnMatch(desc_left, desc_right, k=2)
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        delta_y = np.abs(np.array(
            [keys_left[m.queryIdx].pt[1] - keys_right[m.trainIdx].pt[1] for m in good]))
        report[case] = dict(
            matches=len(good),
            median_abs_dy_px=float(np.median(delta_y)),
            p95_abs_dy_px=float(np.percentile(delta_y, 95)),
            max_abs_dy_px=float(delta_y.max()))
    return report


def metrology_study(specs_dir, out, k_image, k_spec, columns, rows, square_m):
    """Таблица измерений по спецификациям + инъекционная проверка чувствительности к K.

    Инъекционный тест: фокусное расстояние K умножается на масштаб, поза и
    измерение пересчитываются целиком; так видно, насколько ошибка K вообще
    проявляется в длине отрезка, лежащего на плоскости доски.
    """
    specs_dir = Path(specs_dir)
    rows_out, index = [], {}
    for spec_path in sorted(specs_dir.glob('*.json')):
        spec = json.loads(spec_path.read_text(encoding='utf-8'))
        xyz = hw.plane_measure(spec['pixels'], np.float64(spec['K']),
                               np.float64(spec['distortion']),
                               np.float64(spec['rvec']), np.float64(spec['tvec_m']))
        length = float(np.linalg.norm(xyz[1] - xyz[0]))
        truth = float(spec['truth_length_m'])
        rows_out.append(dict(frame=spec['frame'], segment=spec['segment'],
                             truth_m=truth, measured_m=length,
                             error_pct=100 * abs(length - truth) / truth,
                             origin_distance_m=float(np.linalg.norm(spec['tvec_m'])),
                             points_m=xyz.tolist()))
        index.setdefault(spec['frame'], []).append(
            dict(tag=spec['segment'], spec=str(spec_path).replace('\\', '/'), truth=truth))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'measurements.json').write_text(
        json.dumps(rows_out, indent=2, ensure_ascii=False), encoding='utf-8')
    (out / 'measure-specs-index.json').write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding='utf-8')
    anchor = next(r for r in rows_out
                  if r['frame'] == 'measurement-frame' and r['segment'] == 'edge_12sq')
    (out / 'measurement.json').write_text(json.dumps(dict(
        points_m=anchor['points_m'], length_m=anchor['measured_m'],
        relative_error_pct=anchor['error_pct'],
        board_origin_distance_m=anchor['origin_distance_m']), indent=2),
        encoding='utf-8')

    spec = json.loads(Path(k_spec).read_text(encoding='utf-8'))
    K0 = np.float64(spec['K'])
    distortion = np.float64(spec['distortion'])
    truth = float(spec['truth_length_m'])
    corners = hw.find_corners(
        cv2.cvtColor(hw.read_image(k_image), cv2.COLOR_BGR2GRAY), columns, rows)
    objects = hw.board_points(columns, rows, square_m)
    sensitivity = []
    for scale in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2):
        K = K0.copy()
        K[0, 0] *= scale
        K[1, 1] *= scale
        ok, rvec, tvec = cv2.solvePnP(objects, corners, K, distortion)
        if not ok:
            raise ValueError('solvePnP не нашёл позу для масштаба K = %s' % scale)
        xyz = hw.plane_measure(spec['pixels'], K, distortion, rvec, tvec)
        length = float(np.linalg.norm(xyz[1] - xyz[0]))
        sensitivity.append(dict(
            focal_scale=scale, length_m=length,
            error_pct=100 * abs(length - truth) / truth,
            origin_distance_m=float(np.linalg.norm(tvec))))
    return sensitivity


def stereo_analysis(cases, sample_root, out, configs, extra=None):
    sample_root = Path(sample_root)
    out.mkdir(parents=True, exist_ok=True)
    report = {'configs': configs, 'cases': {}}
    if extra:
        report.update(extra)
    for case in cases:
        folder = sample_root / case
        left, right, truth, valid, K, baseline, doffs = load_case(folder)
        focal = float(K[0, 0])
        sweep = []
        for num, block in configs:
            disparity = hw.sgbm(left, right, num, block)
            metrics = hw.disparity_metrics(disparity, truth, valid)
            sweep.append(dict(num_disparities=int(num), block_size=int(block),
                              p1=8 * block * block, p2=32 * block * block,
                              **metrics))
        chosen = hw.sgbm(left, right)
        metrics = hw.disparity_metrics(chosen, truth, valid)
        depth = hw.stereo_depth(chosen, focal, baseline, doffs)
        gt_depth = hw.stereo_depth(truth, focal, baseline, doffs)
        known = np.isfinite(depth) & valid
        gt_known = np.isfinite(gt_depth) & valid
        overlap = known & gt_known
        absolute = np.abs(depth[overlap] - gt_depth[overlap])
        relative = absolute / gt_depth[overlap]
        depth_report = dict(
            coverage_pct=float(100.0 * overlap.sum() / valid.sum()),
            gt_depth_median_m=float(np.nanmedian(gt_depth[valid])),
            estimated_depth_median_m=float(np.nanmedian(depth[known])),
            mae_m=float(np.mean(absolute)),
            rmse_m=float(np.sqrt(np.mean(absolute ** 2))),
            median_relative_error_pct=float(100.0 * np.median(relative)),
            within_1pct=float(100.0 * np.mean(relative <= 0.01)),
            within_5pct=float(100.0 * np.mean(relative <= 0.05)),
            invalid_pixels=int(valid.sum() - overlap.sum()))
        report['cases'][case] = dict(
            focal_px=focal, baseline_m=baseline, doffs=doffs,
            valid_pixels=int(valid.sum()), sweep=sweep,
            chosen_metrics=metrics, depth=depth_report)
        np.savez_compressed(out / ('%s-result.npz' % case),
                            disparity=chosen, depth_m=depth)
        cv2.imwrite(str(out / ('%s-disparity.png' % case)),
                    colorize(chosen, ~np.isfinite(chosen)))
        cv2.imwrite(str(out / ('%s-disparity-gt.png' % case)),
                    colorize(truth, ~valid))
        cv2.imwrite(str(out / ('%s-depth.png' % case)),
                    colorize(depth, ~np.isfinite(depth)))
        error = np.abs(chosen - truth)
        error[~valid] = np.nan
        cv2.imwrite(str(out / ('%s-error.png' % case)), colorize(error))
    reference = report['cases'][cases[0]]
    focal, baseline = reference['focal_px'], reference['baseline_m']
    sensitivity = []
    for distance in (0.5, 1.0, 2.0, 5.0, 10.0):
        disparity = focal * baseline / distance
        for delta in (1 / 16, 0.5, 1.0):
            numeric = abs(focal * baseline / (disparity + delta) - distance)
            approx = distance ** 2 * delta / (focal * baseline)
            sensitivity.append(dict(Z_m=distance, delta_d_px=delta,
                                    numeric_delta_z_m=numeric,
                                    approximation_m=approx,
                                    relative_difference_pct=100 * abs(numeric - approx) / numeric))
    report['sensitivity'] = sensitivity
    (out / 'experiments.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description='Эксперименты HW4')
    parser.add_argument('--boards', default='data/boards')
    parser.add_argument('--measurement', default='data/measurement-frame.png')
    parser.add_argument('--sample-data', default='sample_data')
    parser.add_argument('--specs', default='data/measure-specs')
    parser.add_argument('--k-sensitivity-spec',
                        default='data/measure-specs/measurement-frame-edge_12sq.json')
    parser.add_argument('--out', default='out')
    parser.add_argument('--columns', type=int, default=13)
    parser.add_argument('--rows', type=int, default=12)
    parser.add_argument('--square-m', type=float, default=0.03)
    args = parser.parse_args()
    out = Path(args.out)
    study = calibration_study(args.boards, args.columns, args.rows, args.square_m, out)
    print('calibration: %d poses, RMS %.4f px' % (study['n_images'], study['rms']))
    undistort_preview(out / 'camera-clean.json', args.measurement,
                      'undistort-measurement.png', out)
    undistort_preview(out / 'camera-clean.json',
                      Path(args.boards) / 'Image09.png', 'undistort-Image09.png', out)
    extra = {'epipolar': epipolar_check(['case1', 'case2', 'case3'], args.sample_data)}
    sensitivity = metrology_study(args.specs, out, args.measurement,
                                  args.k_sensitivity_spec, args.columns,
                                  args.rows, args.square_m)
    extra['metrology_k_sensitivity'] = sensitivity
    for case, data in extra['epipolar'].items():
        print('%s epipolar: median |dy| %.4f px, p95 %.4f px, matches %d' % (
            case, data['median_abs_dy_px'], data['p95_abs_dy_px'], data['matches']))
    configs = [(32, 3), (32, 5), (32, 7), (32, 9), (32, 11), (64, 5), (128, 5)]
    report = stereo_analysis(['case1', 'case2', 'case3'], args.sample_data,
                             out, configs, extra=extra)
    for case, data in report['cases'].items():
        metrics = data['chosen_metrics']
        print('%s: bad2 %.3f %% RMSE %s px coverage %.1f %%' % (
            case, metrics['bad2_pct'],
            'null' if metrics['rmse_px'] is None else '%.4f' % metrics['rmse_px'],
            metrics['coverage_pct']))
    print('saved', out / 'experiments.json')


if __name__ == '__main__':
    main()
