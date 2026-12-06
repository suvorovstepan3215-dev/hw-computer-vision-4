# -*- coding: utf-8 -*-
"""HW4: калибровка камеры, метрология на плоскости и стерео по паре кадров."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать ' + str(path))
    return image


def board_points(columns, rows, square_m):
    """Внутренние углы шахматки: row-major, все расстояния в метрах."""
    x, y = np.meshgrid(np.arange(columns), np.arange(rows))
    points = np.stack([x.ravel(), y.ravel(), np.zeros(columns * rows)], axis=1)
    return points.astype(np.float64) * float(square_m)


def reprojection_errors(objects, images, K, distortion, rvecs, tvecs):
    """Для каждой позы sqrt(mean(||проекция-наблюдение||²)), в пикселях."""
    K = np.asarray(K, np.float64)
    distortion = None if distortion is None else np.asarray(distortion, np.float64)
    errors = []
    for obj, observed, rvec, tvec in zip(objects, images, rvecs, tvecs):
        projected, _ = cv2.projectPoints(np.asarray(obj, np.float64),
                                         np.asarray(rvec, np.float64).reshape(3, 1),
                                         np.asarray(tvec, np.float64).reshape(3, 1),
                                         K, distortion)
        delta = projected.reshape(-1, 2) - np.asarray(observed, np.float64).reshape(-1, 2)
        errors.append(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))
    return np.asarray(errors, np.float64)


def calibrate(objects, images, image_size):
    """Вернуть RMS, K, dist, rvecs, tvecs, per_image; image_size=(W,H)."""
    if len(objects) != len(images):
        raise ValueError('Число наборов объектных и пиксельных точек не совпадает')
    if len(objects) < 3:
        raise ValueError('Для калибровки нужно не меньше трёх поз')
    size = (int(image_size[0]), int(image_size[1]))
    object_list = [np.asarray(o, np.float32).reshape(-1, 1, 3) for o in objects]
    image_list = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in images]
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_list, image_list, size, None, None)
    per_image = reprojection_errors(objects, images, K, distortion, rvecs, tvecs)
    return float(rms), K, distortion, rvecs, tvecs, per_image


def plane_measure(pixels, K, distortion, rvec, tvec):
    """Луч из пикселя пересечь с Z=0 доски; вернуть точки в СК доски (метры)."""
    K = np.asarray(K, np.float64)
    distortion = None if distortion is None else np.asarray(distortion, np.float64)
    pixels = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(pixels, K, distortion).reshape(-1, 2)
    rays = np.hstack([normalized, np.ones((len(normalized), 1))])
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    t = np.asarray(tvec, np.float64).reshape(3, 1)
    center = (-R.T @ t).ravel()
    directions = rays @ R
    if np.any(np.abs(directions[:, 2]) < 1e-12):
        raise ValueError('Луч параллелен плоскости доски')
    scale = -center[2] / directions[:, 2]
    return center + scale[:, None] * directions


def disparity_metrics(prediction, truth, valid):
    """bad-2.0 в %, RMSE в px; маска GT обязательна, невалидный prediction — ошибка."""
    prediction = np.asarray(prediction, np.float64).ravel()
    truth = np.asarray(truth, np.float64).ravel()
    mask = np.asarray(valid, bool).ravel() & np.isfinite(truth)
    if prediction.size != truth.size or mask.size != truth.size:
        raise ValueError('prediction, truth и valid должны иметь одинаковый размер')
    valid_pixels = int(mask.sum())
    if valid_pixels == 0:
        raise ValueError('Пустая маска валидных пикселей GT')
    predicted = prediction[mask]
    expected = truth[mask]
    known = np.isfinite(predicted) & (predicted > 0)
    error = np.where(known, np.abs(predicted - expected), np.inf)
    bad2_pct = float(100.0 * np.mean(error > 2.0))
    coverage_pct = float(100.0 * np.mean(known))
    rmse_px = float(np.sqrt(np.mean((predicted - expected) ** 2))) if known.all() else None
    return dict(bad2_pct=bad2_pct, rmse_px=rmse_px,
                coverage_pct=coverage_pct, valid_pixels=valid_pixels)


def stereo_depth(disparity, focal_px, baseline_m, doffs=0.0):
    """Z=fB/(d+doffs); неизвестная/неположительная диспаратность → NaN."""
    disparity = np.asarray(disparity, np.float64)
    denominator = disparity + float(doffs)
    known = np.isfinite(disparity) & (disparity > 0) & (denominator > 0)
    depth = np.full(disparity.shape, np.nan, np.float64)
    np.divide(float(focal_px) * float(baseline_m), denominator,
              out=depth, where=known)
    return depth


def sgbm(left, right, num_disparities=32, block_size=5):
    """Вход — ректифицированная пара. OpenCV fixed point /16 → пиксели."""
    num_disparities = int(num_disparities)
    block_size = int(block_size)
    if num_disparities <= 0 or num_disparities % 16:
        raise ValueError('numDisparities должно быть положительным и кратным 16')
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError('blockSize должно быть нечётным и не меньше 3')
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY) if left.ndim == 3 else left
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY) if right.ndim == 3 else right
    if gray_left.shape != gray_right.shape:
        raise ValueError('Левое и правое изображения должны совпадать по размеру')
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
        P1=8 * block_size * block_size, P2=32 * block_size * block_size,
        disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=5,
        speckleWindowSize=50, speckleRange=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity = matcher.compute(gray_left, gray_right).astype(np.float64) / 16.0
    disparity[disparity <= 0] = np.nan
    return disparity.astype(np.float32)


def point_cloud(depth, K):
    """Плотное XYZ в системе левой камеры; пиксели отсчитываются от (0,0)."""
    depth = np.asarray(depth, np.float64)
    K = np.asarray(K, np.float64)
    v, u = np.indices(depth.shape)
    x = (u - K[0, 2]) * depth / K[0, 0]
    y = (v - K[1, 2]) * depth / K[1, 1]
    return np.stack([x, y, depth], axis=-1)


def write_ply(path, xyz, colors):
    valid = np.isfinite(xyz).all(axis=-1)
    points, rgb = xyz[valid], colors[valid][:, ::-1]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(points))
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(points, rgb):
            f.write('%.6f %.6f %.6f %d %d %d\n' % (*p, *c))


def find_corners(gray, columns, rows):
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    sharpened = cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)
    otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    variants = [gray, clahe, blurred, sharpened, cv2.equalizeHist(gray), otsu]
    flags = (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    for image in variants:
        for flag in (0, flags):
            found, corners = cv2.findChessboardCornersSB(image, (columns, rows), flag)
            if found:
                return corners
    return None


def detect_board(folder, columns, rows, square_m):
    objects, images, names, size = [], [], [], None
    for p in sorted(Path(folder).glob('*')):
        if p.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            continue
        gray = cv2.cvtColor(read_image(p), cv2.COLOR_BGR2GRAY)
        current = (gray.shape[1], gray.shape[0])
        if size is not None and current != size:
            raise ValueError('Все фото калибровки должны иметь один размер')
        size = current
        corners = find_corners(gray, columns, rows)
        if corners is not None:
            objects.append(board_points(columns, rows, square_m))
            images.append(corners)
            names.append(p.name)
    return objects, images, size, names


def calibration_report(objects, images, size, max_error=None):
    before = calibrate(objects, images, size)
    keep = np.ones(len(objects), bool) if max_error is None else before[-1] <= max_error
    if keep.sum() < 3:
        raise ValueError('После отбраковки осталось меньше трёх поз')
    selected = calibrate([o for o,k in zip(objects,keep) if k],
                         [p for p,k in zip(images,keep) if k], size)
    rms, K, distortion, rotations, translations, errors = selected
    return dict(rms_before=float(before[0]), rms_after=float(rms), K=K.tolist(),
                distortion=distortion.ravel().tolist(), per_image_before_px=before[-1].tolist(),
                per_image_after_px=errors.tolist(), kept_indices=np.flatnonzero(keep).tolist(),
                rvecs=[r.ravel().tolist() for r in rotations],
                tvecs_m=[t.ravel().tolist() for t in translations])


def main():
    parser = argparse.ArgumentParser(description='HW4: калибровка и 3D')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('calibrate')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--observations', help='NPZ: object_points, image_points, image_size')
    source.add_argument('--images', help='Папка фото шахматки')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('--max-error', type=float)
    p.add_argument('-o', '--output', required=True)
    p = sub.add_parser('stereo')
    p.add_argument('sample', help='Папка left.png/right.png/gt.npz')
    p.add_argument('--num-disparities', type=int, default=32)
    p.add_argument('--block-size', type=int, default=5)
    p.add_argument('-o', '--output', required=True, help='Каталог результата')
    p = sub.add_parser('measure')
    p.add_argument('spec', help='JSON: K, distortion, rvec, tvec_m, pixels, truth_length_m')
    p = sub.add_parser('pose')
    p.add_argument('image')
    p.add_argument('--calibration', required=True, help='JSON из команды calibrate')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('-o', '--output', required=True)
    args = parser.parse_args()
    if args.command == 'calibrate':
        if args.observations:
            with np.load(args.observations, allow_pickle=False) as data:
                objects, images, size = data['object_points'], data['image_points'], data['image_size']
        else:
            objects, images, size, _ = detect_board(args.images, args.columns, args.rows, args.square_m)
        result = calibration_report(objects, images, size, args.max_error)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    elif args.command == 'stereo':
        folder = Path(args.sample)
        left, right = read_image(folder/'left.png'), read_image(folder/'right.png')
        with np.load(folder/'gt.npz', allow_pickle=False) as data:
            truth, valid, K = data['disparity'], data['valid'], data['K']
            baseline, doffs = float(data['baseline_m']), float(data['doffs'])
        disparity = sgbm(left, right, args.num_disparities, args.block_size)
        result = disparity_metrics(disparity, truth, valid)
        depth = stereo_depth(disparity, K[0,0], baseline, doffs)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out/'result.npz', disparity=disparity, depth_m=depth)
        write_ply(out/'cloud.ply', point_cloud(depth, K), left)
        (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    elif args.command == 'pose':
        data = json.loads(Path(args.calibration).read_text(encoding='utf-8'))
        K, distortion = np.float64(data['K']), np.float64(data['distortion'])
        gray = cv2.cvtColor(read_image(args.image), cv2.COLOR_BGR2GRAY)
        corners = find_corners(gray, args.columns, args.rows)
        if corners is None:
            raise ValueError('Доска не найдена на кадре измерения')
        objects = board_points(args.columns, args.rows, args.square_m)
        ok, rvec, tvec = cv2.solvePnP(objects, corners, K, distortion)
        if not ok:
            raise ValueError('solvePnP не нашёл позу')
        result = dict(K=K.tolist(), distortion=distortion.tolist(), rvec=rvec.ravel().tolist(),
                      tvec_m=tvec.ravel().tolist(), board_origin_distance_m=float(np.linalg.norm(tvec)),
                      reprojection_rms_px=float(reprojection_errors([objects], [corners], K,
                                               distortion, [rvec], [tvec])[0]))
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    else:
        data = json.loads(Path(args.spec).read_text(encoding='utf-8'))
        xyz = plane_measure(data['pixels'], np.float64(data['K']), np.float64(data['distortion']),
                            np.float64(data['rvec']), np.float64(data['tvec_m']))
        length = float(np.linalg.norm(xyz[1] - xyz[0]))
        result = dict(points_m=xyz.tolist(), length_m=length,
                      relative_error_pct=100*abs(length-data['truth_length_m'])/data['truth_length_m'],
                      board_origin_distance_m=float(np.linalg.norm(data['tvec_m'])))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
