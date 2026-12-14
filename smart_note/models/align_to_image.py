"""Experimental calibrated matching; this is not recovery of unique true order."""
import numpy as np


def align_strokes(strokes, xy, pen_probability, affine):
    xy = np.asarray(xy, float)
    affine = np.asarray(affine, float)
    pen = np.asarray(pen_probability, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or affine.shape != (2, 3) or pen.shape != (len(xy),):
        raise ValueError('Expected Nx2 predictions, N pen probabilities and a 2x3 affine matrix')
    if not all(np.isfinite(a).all() for a in (xy, affine, pen)) or not strokes:
        raise ValueError('Alignment inputs must be finite and strokes nonempty')
    active = np.flatnonzero(pen >= .5)
    if len(active) < 2:
        raise ValueError('At least two predicted pen-down samples are required')
    transformed = np.c_[xy, np.ones(len(xy))] @ affine.T
    matched = []
    residuals = []
    for stroke in strokes:
        points = np.asarray(stroke['points'], float)
        # Sample long paths for bounded memory on Raspberry Pi.
        sampled = points[np.linspace(0, len(points) - 1, min(128, len(points))).astype(int)]
        best_distance = np.full(len(sampled), np.inf)
        best_index = np.zeros(len(sampled), int)
        for offset in range(0, len(active), 1024):
            indices = active[offset:offset + 1024]
            distance = np.sum((sampled[:, None] - transformed[indices][None]) ** 2, axis=2)
            local = distance.argmin(axis=1)
            values = distance[np.arange(len(sampled)), local]
            improve = values < best_distance
            best_distance[improve] = values[improve]
            best_index[improve] = indices[local[improve]]
        reverse = best_index[-1] < best_index[0]
        matched.append((float(np.median(best_index)), dict(stroke, points=stroke['points'][::-1]
                                                         if reverse else stroke['points'])))
        residuals.extend(np.sqrt(best_distance).tolist())
    matched.sort(key=lambda item: item[0])
    return [stroke for _, stroke in matched], dict(
        method='calibrated_nearest_path', mean_distance_px=float(np.mean(residuals)),
        warning='Experimental ordering; ambiguous crossings and distorted predictions need manual review.')
