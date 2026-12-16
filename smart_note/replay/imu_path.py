"""IMU only: the pen path from the IMU alone, drawn next to the measured replays.

This is the first attempt of the project, kept so it can be compared on the same
recording. It uses the gravity-free, low-passed (4 Hz) acceleration that
imu_processing.reconstruct writes to imu_filtered.csv (the pen's tilt is tracked
from the hold before Start), and integrates it only over the writing: from the
first ink (Traced), with the velocity 0 there, so the hand moving into the view
adds no drift. The velocity is high-passed (0.15 Hz by default) and integrated
again. Nothing from the camera corrects it, so heading is unknown and the shape
drifts: it shows how far the IMU gets on its own, not where the pen really went.

Tapping the drawing switches the velocity high-pass filter (0.15, 0.075, 0.30 Hz
or none), recomputed from the stored low-passed acceleration as reconstruct does.
No setting recovers the letters: a lower cutoff keeps more drift, a higher one
removes more of the real strokes, which are slow too.

With a microphone that heard the pen (the same 25% rule as Traced), the path is
drawn thick where the pen was heard on the paper and thin where it was silent.
"""
import csv
import math
from pathlib import Path

import cv2
import numpy as np

FILE = 'imu_filtered.csv'
MIN_SAMPLES = 30
PAD_S = .3                 # kept after the last ink
START_PAD_S = .1           # and before the first: not the hand moving in
TABLE_DEG = 35             # best-fit plane this close to horizontal: seen from above
SIZE = (620, 286)          # PiTFT replay area (310 x 143) at twice the size
MARGIN = 18
LEGEND = 70                # two lines of text above the drawing
MIN_SPAN_CM = 1.
HIGHPASS_CHOICES = (.15, .075, .30, 0.)   # the Studio --imu-filter presets
GRID_STEPS_CM = (1., 5., 10., 50., 100., 500., 1000., 5000., 10000.)


def writing_window(report):
    """Seconds on the camera clock from the first to the last ink written: the
    stated window of a recording without a camera, else Traced's timed ink, else
    the Fused span. None when none of them was measured."""
    stated = report.get('writing_window_s')
    if stated is not None:
        return float(stated[0]), float(stated[1])
    traced = report.get('traced') or {}
    if traced.get('start_s') is not None and traced.get('end_s') is not None:
        return float(traced['start_s']), float(traced['end_s'])
    fusion = report.get('fusion') or {}
    if fusion.get('start_s') is not None and fusion.get('span_s') is not None:
        return float(fusion['start_s']), float(fusion['start_s']) + float(fusion['span_s'])
    return None


def load_recording(path, report=None):
    """Recording-clock seconds (after START, as the audio), stored position in cm
    (Z up), low-passed gravity-free acceleration (None if missing), and which
    samples are kept.

    Kept: the writing (report's writing_window, moved to the IMU clock with the
    measured sync), else every sample the IMU marked as moving; 0.1 s before and
    0.3 s after. Hand movement before and after writing would otherwise dwarf the
    letters."""
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < MIN_SAMPLES:
        raise ValueError(f'need at least {MIN_SAMPLES} IMU samples, got {len(rows)}')
    t = np.array([float(row['timestamp_ns']) for row in rows]) / 1e9
    p = np.array([[float(row[f'position_m_{axis}']) for axis in 'xyz'] for row in rows]) * 100
    if not (np.isfinite(t).all() and np.isfinite(p).all()) or np.any(np.diff(t) <= 0):
        raise ValueError('IMU path has invalid samples or timestamps')
    try:
        linear = np.array([[float(row[f'linear_m_s2_{axis}']) for axis in 'xyz'] for row in rows])
    except (KeyError, TypeError, ValueError):
        linear = None
    if linear is not None and (not np.isfinite(linear).all() or not linear.any()):
        linear = None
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
    keep = (t >= start - START_PAD_S) & (t <= end + PAD_S)
    if keep.sum() < 2:
        raise ValueError('IMU path too short')
    return t, p, linear, keep


def load_path(path, report=None):
    """Seconds from the first kept sample, positions in cm (Z up) starting at 0, and
    the same times on the recording clock."""
    t, p, _, keep = load_recording(path, report)
    t, p = t[keep], p[keep]
    return t - t[0], p - p[0], t


def positions(t, linear, highpass_hz):
    """Position in cm from low-passed gravity-free acceleration, as in
    imu_processing.reconstruct: integrate to velocity, high-pass the velocity
    (0 = no high-pass), integrate again; on a uniform clock, from velocity 0 at t[0]."""
    from ..imu_processing import butter2, cumtrapz, filtfilt
    grid = np.linspace(t[0], t[-1], len(t))
    accel = np.column_stack([np.interp(grid, t, column) for column in linear.T])
    velocity = cumtrapz(grid, accel)
    if highpass_hz:
        velocity = filtfilt(*butter2(highpass_hz, 1 / (grid[1] - grid[0]), 'high'), velocity)
    position = cumtrapz(grid, velocity)
    return np.column_stack([np.interp(t, grid, column) for column in position.T]) * 100


def plane_view(p):
    """2D view of a gravity-aligned path, as the original IMU viewer's 'auto plane':
    the best-fit plane of the path, seen from above when it is within 35 degrees of
    horizontal (writing on a table), otherwise with gravity as 'up' in that plane.
    Returns the view, whether it is the table view, and the plane's angle from
    horizontal in degrees."""
    with np.errstate(all='ignore'):    # spurious matmul warnings from macOS Accelerate
        centred = p - p.mean(0)
        normal = np.linalg.svd(centred, full_matrices=False)[2][2]
        angle = math.degrees(math.acos(min(1., abs(float(normal[2])))))
        flat = angle < TABLE_DEG
        if flat:
            view = p[:, :2]
        else:
            up = np.array([0., 0., 1.]) - normal[2] * normal
            up /= np.linalg.norm(up)
            view = np.column_stack([p @ np.cross(up, normal), p @ up])
    return view - view[0], flat, angle


class ImuPath:
    """Plays the IMU-only path with the same controls as an ink replay engine."""

    def __init__(self, path, report=None):
        report = report or {}
        self._all_t, stored, self._linear, self._keep = load_recording(path, report)
        self.clock = self._all_t[self._keep]
        self.t = self.clock - self.clock[0]
        recorded = (report.get('processing') or {}).get('highpass_hz')
        recorded = HIGHPASS_CHOICES[0] if recorded is None else float(recorded)
        # The first filter is the one the take was processed with. Every filter
        # integrates from the first kept sample; without the acceleration (older
        # files) only the stored path is left, integrated from the hold.
        self.filters = [recorded] + ([hz for hz in HIGHPASS_CHOICES if not math.isclose(hz, recorded)]
                                     if self._linear is not None else [])
        self._paths = {} if self._linear is not None else {0: stored[self._keep]}
        self.contact, self.heard_share, self.sound_checked = None, None, False
        self.duration = max(float(self.t[-1]), 1e-3)
        self.position, self.playing, self.speed = 0., False, 1.
        self.show_filter(0)

    @property
    def filter_name(self):
        hz = self.filters[self.filter]
        return f'HP {hz:g} Hz' if hz else 'no high-pass'

    def next_filter(self):
        self.show_filter((self.filter + 1) % len(self.filters))

    def show_filter(self, index):
        if index not in self._paths:
            self._paths[index] = positions(self.clock, self._linear[self._keep], self.filters[index])
        self.filter = index
        points = self._paths[index]
        self.xy, self.flat, self.plane_deg = plane_view(points - points[0])
        self.extent = np.ptp(self.xy, axis=0)
        width, height = SIZE
        low = self.xy.min(0)
        span = np.maximum(self.extent, MIN_SPAN_CM)
        box = np.array([width - 2*MARGIN, height - LEGEND - MARGIN])
        scale = float(min(box / span))
        offset = MARGIN + (box - span * scale) / 2 + (span - self.extent) * scale / 2
        px = (self.xy - low) * scale + offset
        px[:, 1] = height - px[:, 1]               # screen y grows downward
        self.pixels = np.rint(px).astype(np.int32)
        # Colour = time, purple to yellow, as in the original viewer.
        ramp = np.linspace(0, 255, len(self.t)).astype(np.uint8)[:, None]
        self.colors = cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)[:, 0].tolist()
        self.background = np.full((height, width, 3), 255, np.uint8)
        # Grid every 1 cm, coarser when the path drifted far (no high-pass: metres).
        step = next((cm for cm in GRID_STEPS_CM if cm * scale >= 8), GRID_STEPS_CM[-1])
        zero = offset - low * scale                # pixel of 0 cm on each axis
        cell = step * scale
        for x in np.arange(zero[0] % cell, width, cell):
            cv2.line(self.background, (int(round(x)), 0), (int(round(x)), height), (228, 228, 228), 1)
        for y in np.arange((height - zero[1]) % cell, height, cell):
            cv2.line(self.background, (0, int(round(y))), (width, int(round(y))), (228, 228, 228), 1)
        self.grid_cm = step

    def hear(self, sound):
        """Use the pen sound: thick where the pen was heard on the paper, thin where
        it was silent. A mic that heard less than a quarter of the writing (not
        clipped to the pen) is ignored, as in Traced."""
        self.sound_checked = True
        if sound is None:
            return
        from ..audio_contact import contact_from_sound
        from ..session import MIN_HEARD_SHARE
        heard = np.nan_to_num(contact_from_sound(self.clock, sound)) >= .5
        self.heard_share = float(heard.mean())
        self.contact = heard if self.heard_share >= MIN_HEARD_SHARE else None

    def legend(self):
        plane = 'table' if self.flat else 'upright'
        lines = [f'auto plane: {plane}, {self.plane_deg:.0f} deg, {self.grid_cm:g} cm grid']
        if self.contact is not None:
            lines.append('thick = pen heard on paper')
        elif self.heard_share is not None:
            lines.append(f'mic heard {self.heard_share:.0%}: not used')
        elif self.sound_checked:
            lines.append('no pen sound recorded')
        if len(self.filters) > 1:
            # The Studio top bar holds the sensor tags, so the tap hint lives here.
            if len(lines) > 1:
                lines[-1] += '; tap: next filter'
            else:
                lines.append('tap: next filter')
        return lines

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
            if self.contact is None or self.contact[i]:
                color, width = self.colors[i], 4
            else:                                   # in the air: thin and faded
                color, width = [255 - (255 - c) * .45 for c in self.colors[i]], 2
            cv2.line(image, tuple(self.pixels[i-1]), tuple(self.pixels[i]), color, width, cv2.LINE_AA)
        cv2.circle(image, tuple(self.pixels[0]), 7, (90, 160, 30), -1, cv2.LINE_AA)
        if shown >= len(self.t):
            x, y = self.pixels[-1]
            for dx in (-7, 7):
                cv2.line(image, (x - 7, y - dx), (x + 7, y + dx), (40, 40, 220), 3, cv2.LINE_AA)
        for k, line in enumerate(self.legend()):
            cv2.putText(image, line, (8, 28 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, .8, (60, 60, 60), 2, cv2.LINE_AA)
        return image
