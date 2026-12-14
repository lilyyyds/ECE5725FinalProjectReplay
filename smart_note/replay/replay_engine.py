"""Reveal original ink using nearest-centerline ownership, without repainting it."""
import math
import cv2
import numpy as np


class ReplayEngine:
    def __init__(self, image, mask, strokes, duration=5., pause=.15, ease=False):
        if not math.isfinite(duration) or duration <= 0 or not math.isfinite(pause) or pause < 0:
            raise ValueError('Duration must be positive and pause must be nonnegative')
        self.image = image.copy()
        self.mask = np.asarray(mask, bool)
        if self.mask.shape != image.shape[:2] or not self.mask.any() or not strokes:
            raise ValueError('Image, nonempty mask, and strokes must agree')
        h, w = self.mask.shape
        distances = []
        validated = []
        for stroke in strokes:
            points = np.asarray(stroke['points'], dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
                raise ValueError('Stroke points must be finite nonempty XY coordinates')
            if not np.equal(points, np.round(points)).all():
                raise ValueError('Stroke coordinates must be integer image pixels')
            points = points.astype(int)
            if (points < 0).any() or (points[:, 0] >= w).any() or (points[:, 1] >= h).any():
                raise ValueError('Stroke points fall outside the image')
            if not self.mask[points[:, 1], points[:, 0]].all():
                raise ValueError('Stroke points must lie on the extracted ink')
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            distances.append(length)
            validated.append(points)
        total = sum(max(d[-1], 1.) for d in distances)
        center_times = np.full((h, w), np.inf)
        cursor = 0.
        self.windows = []
        for points, length in zip(validated, distances):
            span = duration * max(length[-1], 1.) / total
            # Positive first reveal time ensures frame(0) is blank, even for dots.
            times = cursor + span * (length + .5) / (max(length[-1], 1.) + .5)
            if ease:
                # Lower drawing speed near pen-down and lift-off.
                fraction = (times-cursor)/span
                times = cursor + span*(.5* fraction + .5*np.arccos(1-2*np.clip(fraction,0,1))/np.pi)
            np.minimum.at(center_times, (points[:, 1], points[:, 0]), times)
            self.windows.append((cursor, cursor + span))
            cursor += span + pause
        self.duration = cursor - pause
        self.reveal_times = np.full((h, w), np.inf)
        count, components, stats, _ = cv2.connectedComponentsWithStats(
            self.mask.astype(np.uint8), connectivity=8)
        for component in range(1, count):
            x, y, cw, ch = stats[component, :4]
            region = np.s_[y:y + ch, x:x + cw]
            belongs = components[region] == component
            times = center_times[region]
            centers = np.isfinite(times) & belongs
            if not centers.any():
                raise ValueError('Every ink component needs at least one stroke point')
            source = np.where(centers, 0, 255).astype(np.uint8)
            _, labels = cv2.distanceTransformWithLabels(source, cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
            lookup = np.full(int(labels.max()) + 1, np.inf)
            lookup[labels[centers]] = np.minimum(times[centers], self.duration)
            self.reveal_times[region][belongs] = lookup[labels[belongs]]
        self.position = 0.
        self.playing = False
        self.speed = 1.

    @classmethod
    def from_timing(cls, image, mask, reveal_times, duration):
        """Load observed timing. Infinity means unobserved, never forced visible."""
        mask = np.asarray(mask, bool)
        times = np.asarray(reveal_times, float)
        if (image.shape[:2] != mask.shape or times.shape != mask.shape or
                not math.isfinite(duration) or duration <= 0 or np.isnan(times).any() or
                (times < 0).any() or not np.isfinite(times[mask]).any() or
                (times[np.isfinite(times)] > duration).any()):
            raise ValueError('Invalid measured replay timing')
        engine = cls.__new__(cls)
        engine.image, engine.mask = image.copy(), mask
        engine.reveal_times = np.where(mask, times, np.inf)
        engine.duration = float(duration)
        engine.position, engine.speed, engine.playing = 0., 1., False
        engine.windows = []
        return engine

    def frame(self, seconds=None):
        seconds = self.position if seconds is None else seconds
        if not math.isfinite(seconds):
            raise ValueError('Replay time must be finite')
        result = np.full_like(self.image, 255)
        visible = self.mask & (self.reveal_times <= max(0., seconds))
        result[visible] = self.image[visible]
        if hasattr(self,'return_times'):
            light = visible & (self.return_times>seconds) & (self.first_share<1)
            result[light] = 255-(255-self.image[light])*self.first_share[light,None]
        return result

    def advance(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0 or not math.isfinite(self.speed) or self.speed <= 0:
            raise ValueError('Elapsed time and playback speed are invalid')
        if self.playing:
            self.position = min(self.duration, self.position + elapsed * self.speed)
            if self.position >= self.duration:
                self.playing = False

    def restart(self):
        self.position = 0.
        self.playing = True

    def apply_motion_timing(self, timestamps, imu):
        """Warp progress by motion activity, not inferred pen contact or true speed."""
        t, values = np.asarray(timestamps, float), np.asarray(imu, float)
        if t.ndim != 1 or len(t) < 2 or values.shape != (len(t), 6):
            raise ValueError('Motion timing needs N timestamps and Nx6 readings')
        if not np.isfinite(t).all() or not np.isfinite(values).all() or (np.diff(t) <= 0).any():
            raise ValueError('Motion timing needs finite values and increasing timestamps')
        # Change of acceleration is a motion proxy, not gravity-compensated velocity.
        accel_change = np.linalg.norm(np.diff(values[:, :3], axis=0, prepend=values[:1, :3]), axis=1)
        rotation = np.linalg.norm(values[:, 3:], axis=1)
        activity = accel_change + rotation
        activity += max(float(np.max(activity)) * .01, 1e-6)
        cumulative = np.r_[0., np.cumsum((activity[1:] + activity[:-1]) * .5 * np.diff(t))]
        cumulative /= cumulative[-1]
        original = self.duration
        elapsed = t - t[0]
        self.reveal_times[self.mask] = np.interp(self.reveal_times[self.mask] / original,
                                                cumulative, elapsed)
        self.windows = [tuple(np.interp(np.array(window) / original, cumulative, elapsed))
                        for window in self.windows]
        self.duration = float(elapsed[-1])
        self.position = 0.
