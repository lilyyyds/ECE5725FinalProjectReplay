"""IMU only: the pen path from the IMU alone, drawn next to the measured replays.

This is the first attempt of the project, kept so it can be compared on the same
recording. The position is the one imu_processing.reconstruct writes to
imu_filtered.csv: gravity removed, acceleration low-passed (4 Hz), integrated to
velocity, velocity high-passed (0.15 Hz by default) and integrated again. Nothing
from the camera corrects it, so heading is unknown and the shape drifts: it shows
how far the IMU gets on its own, not where the pen really went.
"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np

FILE = 'imu_filtered.csv'
MIN_SAMPLES = 30
PAD_S = .3                 # kept around the writing
TABLE_DEG = 35             # best-fit plane this close to horizontal: seen from above
SIZE = (620, 286)          # PiTFT replay area (310 x 143) at twice the size
MARGIN = 18
MIN_SPAN_CM = 1.


def writing_window(report):
    """Seconds on the camera clock from the first to the last ink written: Traced's
    timed ink, else the Fused span. None when neither was measured."""
    traced = report.get('traced') or {}
    if traced.get('start_s') is not None and traced.get('end_s') is not None:
        return float(traced['start_s']), float(traced['end_s'])
    fusion = report.get('fusion') or {}
    if fusion.get('start_s') is not None and fusion.get('span_s') is not None:
        return float(fusion['start_s']), float(fusion['start_s']) + float(fusion['span_s'])
    return None


def load_path(path, report=None):
    """Seconds from the first kept sample, and positions in cm (Z up) starting at 0.

    Kept: the writing (report's writing_window, moved to the IMU clock with the
    measured sync), else every sample the IMU marked as moving; both padded 0.3 s.
    Hand movement before and after writing would otherwise dwarf the letters."""
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < MIN_SAMPLES:
        raise ValueError(f'need at least {MIN_SAMPLES} IMU samples, got {len(rows)}')
    t = np.array([float(row['timestamp_ns']) for row in rows]) / 1e9
    p = np.array([[float(row[f'position_m_{axis}']) for axis in 'xyz'] for row in rows]) * 100
    if not (np.isfinite(t).all() and np.isfinite(p).all()) or np.any(np.diff(t) <= 0):
        raise ValueError('IMU path has invalid samples or timestamps')
    report = report or {}
    window = writing_window(report)
    sync = (report.get('sync') or {}).get('first_imu_minus_camera_ms')
    active = np.array([row.get('active') == '1' for row in rows])
    if window and sync is not None:
        camera_start = t[0] - sync / 1000
        start, end = window[0] + camera_start, window[1] + camera_start
    elif active.any():
        first, last = np.flatnonzero(active)[[0, -1]]
        start, end = t[first], t[last]
    else:
        start, end = t[0], t[-1]
    keep = (t >= start - PAD_S) & (t <= end + PAD_S)
    t, p = t[keep], p[keep]
    if len(t) < 2:
        raise ValueError('IMU path too short')
    return t - t[0], p - p[0]


def plane_view(p):
    """2D view of a gravity-aligned path, as the original IMU viewer's 'auto plane':
    the best-fit plane of the path, seen from above when it is within 35 degrees of
    horizontal (writing on a table), otherwise with gravity as 'up' in that plane."""
    with np.errstate(all='ignore'):    # spurious matmul warnings from macOS Accelerate
        centred = p - p.mean(0)
        normal = np.linalg.svd(centred, full_matrices=False)[2][2]
        if abs(normal[2]) >= math.cos(math.radians(TABLE_DEG)):
            view = p[:, :2]
        else:
            up = np.array([0., 0., 1.]) - normal[2] * normal
            up /= np.linalg.norm(up)
            view = np.column_stack([p @ np.cross(up, normal), p @ up])
    return view - view[0]


class ImuPath:
    """Plays the IMU-only path with the same controls as an ink replay engine."""

    def __init__(self, path, report=None):
        self.t, points = load_path(path, report)
        self.xy = plane_view(points)
        self.extent = np.ptp(self.xy, axis=0)
        self.duration = max(float(self.t[-1]), 1e-3)
        self.position, self.playing, self.speed = 0., False, 1.
        width, height = SIZE
        low = self.xy.min(0)
        span = np.maximum(self.extent, MIN_SPAN_CM)
        scale = min((width - 2*MARGIN) / span[0], (height - 2*MARGIN) / span[1])
        offset = (np.array([width, height]) - span * scale) / 2 + (span - self.extent) * scale / 2
        px = (self.xy - low) * scale + offset
        px[:, 1] = height - px[:, 1]               # screen y grows downward
        self.pixels = np.rint(px).astype(np.int32)
        # Colour = time, purple to yellow, as in the original viewer.
        ramp = np.linspace(0, 255, len(self.t)).astype(np.uint8)[:, None]
        self.colors = cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)[:, 0].tolist()
        self.background = np.full((height, width, 3), 255, np.uint8)
        step = 1. if scale >= 8 else 5.            # grid every 1 cm (5 cm on a long drift)
        zero = offset - low * scale                # pixel of 0 cm on each axis
        cell = step * scale
        for x in np.arange(zero[0] % cell, width, cell):
            cv2.line(self.background, (int(round(x)), 0), (int(round(x)), height), (228, 228, 228), 1)
        for y in np.arange((height - zero[1]) % cell, height, cell):
            cv2.line(self.background, (0, int(round(y))), (width, int(round(y))), (228, 228, 228), 1)
        self.grid_cm = step

    def advance(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0 or not math.isfinite(self.speed) or self.speed <= 0:
            return
        if self.playing:
            self.position = min(self.duration, self.position + elapsed * self.speed)
            if self.position >= self.duration:
                self.playing = False

    def restart(self):
        self.position = 0.
        self.playing = True

    def frame(self, seconds=None):
        seconds = self.position if seconds is None else seconds
        image = self.background.copy()
        shown = int(np.searchsorted(self.t, seconds, side='right'))
        for i in range(1, shown):
            cv2.line(image, tuple(self.pixels[i-1]), tuple(self.pixels[i]), self.colors[i], 3, cv2.LINE_AA)
        cv2.circle(image, tuple(self.pixels[0]), 7, (90, 160, 30), -1, cv2.LINE_AA)
        if shown >= len(self.t):
            x, y = self.pixels[-1]
            for dx in (-7, 7):
                cv2.line(image, (x - 7, y - dx), (x + 7, y + dx), (40, 40, 220), 3, cv2.LINE_AA)
        return image
