"""Report translation-aligned spatial and pen-state metrics, plus an overlay."""
import json
from pathlib import Path
import cv2
import numpy as np
from .dataset import read_table


def evaluate(prediction, truth, output):
    predicted = read_table(prediction, ['timestamp_ns', 'x_mm', 'y_mm', 'pen_probability'])
    target = read_table(truth, ['timestamp_ns', 'x_mm', 'y_mm', 'pen_down'])
    selected = (predicted[:, 0] >= target[0, 0]) & (predicted[:, 0] <= target[-1, 0])
    predicted = predicted[selected]
    if len(predicted) < 2:
        raise ValueError('Prediction and truth must overlap')
    reference = np.column_stack([np.interp(predicted[:, 0], target[:, 0], target[:, i]) for i in (1, 2)])
    actual = predicted[:, 1:3] - predicted[0, 1:3]
    reference -= reference[0]
    pen = target[np.clip(np.searchsorted(target[:, 0], predicted[:, 0], side='right') - 1,
                         0, len(target) - 1), 3]
    error = np.linalg.norm(actual - reference, axis=1)
    report = dict(rmse_mm=float(np.sqrt(np.mean(error ** 2))),
                  mean_distance_mm=float(error.mean()), final_drift_mm=float(error[-1]),
                  pen_accuracy=float(np.mean((predicted[:, 3] >= .5) == pen)),
                  samples=len(predicted), alignment='translation only at first overlapping point')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    both = np.vstack([actual, reference])
    low, high = both.min(axis=0), both.max(axis=0)
    scale = min(720 / max(high[0] - low[0], 1), 490 / max(high[1] - low[1], 1))
    canvas = np.full((600, 800, 3), 255, np.uint8)
    for points, color in ((reference, (30, 140, 30)), (actual, (210, 60, 40))):
        pixels = np.rint((points - low) * scale + [40, 65]).astype(np.int32)
        cv2.polylines(canvas, [pixels], False, color, 2)
    cv2.putText(canvas, 'Green: ground truth | Blue: prediction (includes pen-up travel)',
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 30, 30), 1)
    if not cv2.imwrite(str(output / 'trajectory_overlay.png'), canvas):
        raise OSError('Could not write evaluation overlay')
    return report
