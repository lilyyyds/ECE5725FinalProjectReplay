"""Attach measured, gap-safe video timing to original ink without inventing coverage."""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from ..tracking.video import read_observations


def validate_homography(matrix):
    matrix = np.asarray(matrix, float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError('Homography must be a finite invertible 3x3 matrix')
    return matrix


def calibrate(video_points, photo_points):
    """Fit a projective mapping from four ordered, non-collinear paper points."""
    source, target = np.asarray(video_points, float), np.asarray(photo_points, float)
    if source.shape != (4, 2) or target.shape != (4, 2) or not np.isfinite([source, target]).all():
        raise ValueError('Calibration needs four finite XY pairs in each image')
    for points in (source, target):
        if not cv2.isContourConvex(points.astype(np.float32)):
            raise ValueError('Calibration points must form a convex quadrilateral in matching perimeter order')
    return validate_homography(cv2.getPerspectiveTransform(source.astype(np.float32), target.astype(np.float32)))


def attach_video_timing(folder, tracking, same_view=False, homography=None, radius=4., max_gap=.15):
    folder, tracking = Path(folder), Path(tracking)
    if not math.isfinite(radius) or not 0 < radius <= 30 or not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError('Reveal radius must be 0..30 pixels and maximum gap positive')
    if same_view == (homography is not None):
        raise ValueError('Choose exactly one of same-view confirmation or a homography')
    target = folder / 'video_timing.npz'
    if target.exists() or (folder / 'video_timing.json').exists():
        raise FileExistsError('Video timing already exists; use a new replay folder')
    data = json.loads((folder / 'strokes.json').read_text(encoding='utf-8'))
    metadata = json.loads((tracking / 'metadata.json').read_text(encoding='utf-8'))
    rows = read_observations(tracking / 'trajectory.csv')
    if not any(row['tracked'] and row['pen_down'] == 1 for row in rows):
        raise ValueError('No tracked pen-down samples; provide explicit contact annotations')
    if same_view:
        original_size = data.get('original_size')
        if original_size is None:
            original = cv2.imread(data['source_photo'])
            if original is None:
                raise ValueError('Original photo dimensions unavailable; rebuild or provide calibration')
            original_size = [original.shape[1], original.shape[0]]
        if original_size != [metadata['width'], metadata['height']]:
            raise ValueError('Same-view requires identical video and original photo dimensions')
        matrix = np.eye(3)
    else:
        matrix = validate_homography(homography)
    mask = cv2.imread(str(folder / 'ink_mask.png'), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError('Missing ink mask')
    mask = mask > 0
    height, width = mask.shape
    if not mask.any():
        raise ValueError('Empty ink mask')
    reveal = np.full(mask.shape, np.inf)
    origin = rows[0]['timestamp_ns']
    duration = (rows[-1]['timestamp_ns'] - origin) / 1e9
    crop = np.array(data['crop_xywh'][:2])
    scale = np.array(data['scale_xy'])
    _, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    previous = None
    matched = valid = 0

    def paint(point, stamp):
        x, y = point
        left, right = max(0, math.floor(x-radius)), min(width, math.ceil(x+radius)+1)
        top, bottom = max(0, math.floor(y-radius)), min(height, math.ceil(y+radius)+1)
        if left >= right or top >= bottom:
            return False
        yy, xx = np.mgrid[top:bottom, left:right]
        distance = (xx-x)**2 + (yy-y)**2
        ink = mask[top:bottom, left:right] & (distance <= radius**2)
        if not ink.any():
            return False
        # A nearby separate stroke must not inherit this observation's timestamp.
        nearest = np.argmin(np.where(ink, distance, np.inf))
        component = components[top:bottom, left:right].flat[nearest]
        selected = ink & (components[top:bottom, left:right] == component)
        patch = reveal[top:bottom, left:right]
        patch[selected] = np.minimum(patch[selected], max(1e-9, min(stamp, duration)))
        return True

    for row in rows:
        if row.get('segment_start'):
            previous = None
        if not row['tracked'] or row['pen_down'] != 1:
            previous = None
            continue
        homogeneous = matrix @ [row['x_px'], row['y_px'], 1.]
        if abs(homogeneous[2]) < 1e-9:
            previous = None
            continue
        point = (homogeneous[:2] / homogeneous[2] - crop) * scale
        stamp = (row['timestamp_ns'] - origin) / 1e9
        if not np.isfinite(point).all() or not (0 <= point[0] < width and 0 <= point[1] < height):
            previous = None
            continue
        valid += 1
        matched += int(paint(point, stamp))
        if previous is not None and stamp - previous[0] <= max_gap:
            # Never connect across any lost, unknown, pen-up, or long-gap row.
            steps = max(1, int(np.ceil(np.linalg.norm(point-previous[1]) * 2)))
            for fraction in np.linspace(0, 1, steps+1):
                paint(previous[1] + fraction*(point-previous[1]), previous[0] + fraction*(stamp-previous[0]))
        previous = stamp, point
    covered = np.isfinite(reveal) & mask
    if not covered.any():
        raise ValueError('No video path matched ink; check marker-to-tip alignment and calibration')
    report = dict(schema_version=1, method='observed_video_timing', duration_s=duration,
                  trajectory_origin_ns=origin, coverage_fraction=float(covered.sum()/mask.sum()),
                  observed_ink_pixels=int(covered.sum()), total_ink_pixels=int(mask.sum()),
                  valid_pen_down_samples=valid, samples_matching_ink=matched,
                  reveal_radius_px=radius, maximum_interpolation_gap_s=max_gap,
                  video_to_original_photo=matrix.tolist(),
                  tracking_folder=str(tracking.resolve()),
                  warning='Unobserved ink remains hidden. Marker location and manual contact can be inaccurate.')
    np.savez_compressed(target, reveal_times=reveal, duration=np.array(duration))
    (folder / 'video_timing.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    coverage = np.full((*mask.shape, 3), 255, np.uint8)
    coverage[mask & ~covered] = (0, 0, 220)
    coverage[covered] = (30, 130, 30)
    if not cv2.imwrite(str(folder / 'video_coverage.png'), coverage):
        raise OSError('Could not save coverage diagnostic')
    return report
