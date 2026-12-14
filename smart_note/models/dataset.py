"""Strict CSV loading and timestamp-based ground-truth alignment."""
import csv
from pathlib import Path
import numpy as np


def read_table(path, fields):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not set(fields) <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: required columns: {", ".join(fields)}')
        try:
            values = np.array([[float(row[f]) for f in fields] for row in reader], dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{path}: invalid numeric value') from exc
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f'{path}: at least two finite rows required')
    if (np.diff(values[:, 0]) <= 0).any():
        raise ValueError(f'{path}: timestamps must be strictly increasing')
    return values


def load_imu(path):
    with Path(path).open(encoding='utf-8') as stream:
        header = next(csv.reader(stream), [])
    if 'timestamp_ns' in header:
        data = read_table(path, ['timestamp_ns', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
        data[:, 0] /= 1e9
    else:
        data = read_table(path, ['t_seconds', 'ax_m_s2', 'ay_m_s2', 'az_m_s2',
                                 'gx_rad_s', 'gy_rad_s', 'gz_rad_s'])
    return data[:, 0], data[:, 1:]


def load_pair(folder, hz=100.):
    folder = Path(folder)
    t, imu = load_imu(folder / 'imu.csv')
    truth = read_table(folder / 'trajectory.csv', ['timestamp_ns', 'x_mm', 'y_mm', 'pen_down'])
    truth[:, 0] /= 1e9
    if not np.isin(truth[:, 3], [0, 1]).all():
        raise ValueError('pen_down must contain only 0 or 1')
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError('Sampling rate must be positive')
    start, stop = max(t[0], truth[0, 0]), min(t[-1], truth[-1, 0])
    grid = np.arange(start, stop + 1e-10, 1 / hz)
    if len(grid) < 2:
        raise ValueError('IMU and trajectory need at least two overlapping samples')
    x = np.column_stack([np.interp(grid, t, imu[:, i]) for i in range(6)])
    xy = np.column_stack([np.interp(grid, truth[:, 0], truth[:, i]) for i in (1, 2)])
    pen = truth[np.clip(np.searchsorted(truth[:, 0], grid, side='right') - 1, 0, len(truth) - 1), 3]
    return x, np.diff(xy, axis=0, prepend=xy[:1]), pen, grid
