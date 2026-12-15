"""Pivot calibration of the LED-to-tip offset.

Procedure (TIP button in the Studio preview, with --green-led --with-imu): press
TIP with the hands out of view, make one dot, keep the tip still and rock the pen
for a few seconds, lift straight up, move the hand away, press TIP again.

The new dot in page_after is the true tip position. Every LED sample while the
pen pivots gives one offset (tip - LED) in camera pixels. The accelerometer
gives the pen tilt at the same moment, so the fit can also test whether the
offset follows the tilt. The tilt term is kept only when it predicts held-out
samples clearly better than a constant offset.
"""
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

FILE = 'tip_calibration.json'
REACH_PX = 200.      # LED within this distance of the dot while pivoting (640 px wide frame)
TRIM_S = .3          # drop the touch-down and lift-off at both ends of the pivot
PRIOR_SIGMA_PX = 40  # Observed prefers offsets within about this distance of the calibration
MIN_TILT_DEG = 8.    # rocking range needed before a tilt model is even tried
GAIN_NEEDED = .8     # tilt model must cut the held-out error to 80 % or less


def _gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image.astype(np.float32)


def _near_led(shape, led, scale):
    """Pixels the tip can reach: within REACH_PX of a good share of the LED positions."""
    if led is None or not len(led):
        return np.ones(shape, bool)
    count = np.zeros(shape, np.float32)
    for x, y in np.asarray(led, float):
        stamp = np.zeros(shape, np.uint8)
        cv2.circle(stamp, (int(round(x)), int(round(y))), int(REACH_PX * scale), 1, -1)
        count += stamp
    return count >= max(1, min(10, len(led) // 3))


def find_dot(before, after, led=None):
    """Centre (x, y) of the new dot in `after`. Raises ValueError otherwise.

    Hands and arms change light and cast shadows, and the preview exposure is
    still automatic, so compare the photos after dividing out the smooth
    lighting, look only where the pen was (`led`, camera px), and accept only
    small compact marks: a dot, not a shadow or a hand.
    """
    scale = before.shape[1] / 640.
    (dx, dy), _ = cv2.phaseCorrelate(cv2.GaussianBlur(before, (0, 0), 2),
                                     cv2.GaussianBlur(after, (0, 0), 2))
    if math.hypot(dx, dy) < 10 * scale:
        # Pressing the pen can nudge the paper by a pixel or two.
        after = cv2.warpAffine(after, np.float32([[1, 0, -dx], [0, 1, -dy]]), after.shape[::-1],
                               borderMode=cv2.BORDER_REPLICATE)
    flat = lambda image: cv2.GaussianBlur(image, (0, 0), 1) / np.maximum(
        cv2.GaussianBlur(image, (0, 0), 10 * scale), 1.)
    darker = flat(before) - flat(after)            # relative darkening, 0.5 = half as bright
    noise = 1.4826 * np.median(np.abs(darker - np.median(darker)))
    region = _near_led(darker.shape, led, scale)
    mask = ((darker > max(.07, 6 * noise)) & region).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dots, lines, blobs = [], 0, 0
    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]
        size = max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        if area < 3:
            continue
        if size > 120 * scale or area > 1500 * scale ** 2:
            blobs += 1
        elif size > 40 * scale:
            lines += 1
        else:
            ys, xs = np.nonzero(labels == i)
            weight = darker[ys, xs]
            dots.append((float(weight.sum()), np.array([np.average(xs, weights=weight),
                                                        np.average(ys, weights=weight)])))
    if not dots:
        if blobs:
            raise ValueError('Hand or pen still covers the dot: take the pen away')
        if lines:
            raise ValueError('The mark is a line, not a dot: keep the tip still while rocking')
        raise ValueError('No new dot found: press the tip firmly enough to leave a mark')
    dots.sort(key=lambda d: -d[0])
    if (len(dots) > 1 and dots[1][0] > .6 * dots[0][0]
            and np.linalg.norm(dots[1][1] - dots[0][1]) > 15 * scale):
        raise ValueError('More than one new dot near the pen: make one dot on a clean spot')
    return dots[0][1]


def read_led(session):
    """(t_s, x, y) rows on the recording clock; lost samples are dropped."""
    rows = []
    with open(Path(session) / 'led.csv', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['x_px'] and row['y_px']:
                rows.append([int(row['timestamp_ns']) / 1e9, float(row['x_px']), float(row['y_px'])])
    if not rows:
        raise ValueError('No LED samples: record with --green-led')
    return np.array(rows)


def read_gravity(session, cutoff=2.):
    """(t_s, unit gravity in the IMU frame) on the recording clock from the raw accelerometer."""
    from .imu_processing import butter2, filtfilt
    path = Path(session) / 'imu' / 'imu.csv'
    if not path.exists():
        raise ValueError('No IMU data: record with --with-imu')
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    if len(data) < 50:
        raise ValueError('Too few IMU samples')
    t = data[:, 0] / 1e9
    rate = 1 / np.median(np.diff(t))
    b, a = butter2(min(cutoff, .4 * rate), rate, 'low')
    acc = filtfilt(b, a, data[:, 1:4])
    return t, acc / np.linalg.norm(acc, axis=1, keepdims=True)


def _basis(up):
    """Two unit vectors perpendicular to `up`: small tilts are coordinates in this plane."""
    helper = np.eye(3)[np.argmin(np.abs(up))]
    e1 = np.cross(up, helper)
    e1 /= np.linalg.norm(e1)
    return np.vstack([e1, np.cross(up, e1)])


def tilt_features(gravity, up, basis):
    """Tilt (radians, 2 components) of each gravity vector away from the reference `up`."""
    return gravity @ basis.T / np.clip(gravity @ up, .5, None)[:, None]


def pivot_samples(led, dot, scale=1.):
    """LED rows of the longest continuous stretch near the dot, without touch-down and lift-off."""
    near = np.linalg.norm(led[:, 1:] - dot, axis=1) < REACH_PX * scale
    runs, start = [], None
    for i in range(len(led)):
        if start is not None and near[i] and led[i, 0] - led[i - 1, 0] <= .3:
            continue
        if start is not None:
            runs.append((start, i))
        start = i if near[i] else None
    if start is not None:
        runs.append((start, len(led)))
    rows = led[:0]
    if runs:
        a, b = max(runs, key=lambda r: led[r[1] - 1, 0] - led[r[0], 0])
        rows = led[a:b]
        rows = rows[(rows[:, 0] >= rows[0, 0] + TRIM_S) & (rows[:, 0] <= rows[-1, 0] - TRIM_S)]
    if len(rows) < 25 or rows[-1, 0] - rows[0, 0] < 1.5:
        raise ValueError('Too short a pivot: hold the tip on the dot and rock the pen for about 3 s')
    return rows


def _ridge(X, Y, lam=1e-3):
    A = np.column_stack([np.ones(len(X)), X])
    penalty = lam * len(A) * np.diag([0.] + [1.] * X.shape[1])
    return np.linalg.solve(A.T @ A + penalty, A.T @ Y)


def fit(led, gravity_t, gravity, dot, scale=1.):
    """Fit the offset (tip - LED) as a constant and, if it helps, a linear function of tilt.

    gravity may be None (IMU unavailable): the dot and the LED alone give the
    constant offset, which is what Observed uses most.
    """
    rows = pivot_samples(led, dot, scale)
    have_imu = (gravity is not None and len(gravity_t) > 1
                and gravity_t[0] <= rows[0, 0] and rows[-1, 0] <= gravity_t[-1])
    if have_imu:
        g = np.column_stack([np.interp(rows[:, 0], gravity_t, gravity[:, k]) for k in range(3)])
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        up = np.median(g, axis=0)
        up /= np.linalg.norm(up)
        basis = _basis(up)
        X = tilt_features(g, up, basis)
    else:
        X = np.zeros((len(rows), 0))
    offset = dot - rows[:, 1:]
    # Drop samples where the tip clearly slipped, judged against a robust constant.
    centre = np.median(offset, axis=0)
    spread = np.linalg.norm(offset - centre, axis=1)
    keep = spread <= 3 * np.median(spread) + 3 * scale
    X, offset, stamps = X[keep], offset[keep], rows[keep, 0]
    block = ((stamps - stamps[0]) / .4).astype(int) % 4
    const_err, tilt_err = [], []
    for b in range(4):
        test = block == b
        if test.all() or not test.any():
            continue
        const_err.append(offset[test] - np.median(offset[~test], axis=0))
        if have_imu:
            w = _ridge(X[~test], offset[~test])
            tilt_err.append(offset[test] - np.column_stack([np.ones(test.sum()), X[test]]) @ w)
    const_err = float(np.median(np.linalg.norm(np.vstack(const_err), axis=1)))
    result = dict(
        version=1, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        image_width=int(round(640 * scale)), dot_px=dot.round(2).tolist(),
        offset_px=np.median(offset, axis=0).round(2).tolist(), use_tilt=False,
        samples=int(len(offset)), duration_s=float(stamps[-1] - stamps[0]), rocking_deg=None,
        heldout_error_px=dict(constant=round(const_err, 2), tilt=None))
    if not have_imu:
        return result
    tilt_deg = float(np.degrees(np.arctan(np.linalg.norm(X, axis=1)).max()))
    tilt_err = float(np.median(np.linalg.norm(np.vstack(tilt_err), axis=1)))
    use_tilt = tilt_deg >= MIN_TILT_DEG and tilt_err <= GAIN_NEEDED * const_err
    w = _ridge(X, offset)
    if use_tilt:
        result['offset_px'] = w[0].round(2).tolist()
    result.update(use_tilt=bool(use_tilt), gain_px_per_rad=w[1:].T.round(3).tolist(),
                  up=up.round(6).tolist(), basis=basis.round(6).tolist(),
                  max_tilt_rad=float(np.linalg.norm(X, axis=1).max()), rocking_deg=round(tilt_deg, 1))
    result['heldout_error_px']['tilt'] = round(tilt_err, 2)
    return result


def write_take(folder, before, after, led_rows, imu_rows):
    """Store a preview calibration like a recording, so `calibrate-tip` can fit it again.

    before/after: grayscale frames; led_rows: (t_ns, (x, y) or None); imu_rows:
    (t_ns, ax, ay, az, gx, gy, gz), all on the same clock.
    """
    if not before or not after:
        raise ValueError('Calibration ended before the camera saw the page')
    folder = Path(folder)
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / 'page_before.png'), np.median(np.stack(before), axis=0).astype(np.uint8))
    cv2.imwrite(str(folder / 'page_after.png'), np.median(np.stack(after), axis=0).astype(np.uint8))
    (folder / 'metadata.json').write_text(json.dumps(dict(
        kind='tip_calibration', page_before='page_before.png', page_after='page_after.png',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=2))
    with open(folder / 'led.csv', 'w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['timestamp_ns', 'x_px', 'y_px', 'status'])
        for stamp, point in led_rows:
            out.writerow([stamp, *(point if point else ('', '')), 'ok' if point else 'lost'])
    (folder / 'imu').mkdir()
    with open(folder / 'imu' / 'imu.csv', 'w', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['timestamp_ns', 'ax', 'ay', 'az', 'gx', 'gy', 'gz'])
        out.writerows(imu_rows)


def calibrate_session(session):
    session = Path(session)
    meta = json.loads((session / 'metadata.json').read_text())
    before = _gray(session / (meta.get('page_before') or 'page_before.png'))
    after = _gray(session / (meta.get('page_after') or 'page_after.png'))
    led = read_led(session)
    dot = find_dot(before, after, led[:, 1:])
    try:
        gt, gravity = read_gravity(session)
    except (ValueError, OSError):
        gt, gravity = None, None
    result = fit(led, gt, gravity, dot, before.shape[1] / 640.)
    result['source'] = session.name
    return result


def save(result, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(path)


def load(session):
    """Calibration stored with the recording, else the one in its parent data folder."""
    for path in (Path(session) / FILE, Path(session).parent / FILE):
        if path.is_file():
            try:
                result = json.loads(path.read_text())
            except ValueError:
                continue
            if result.get('version') == 1:
                return result
    return None


def offsets_at(calibration, session, times, origin):
    """Calibrated offset (tip - LED, camera px) at `times` (s after `origin`, recording clock)."""
    base = np.asarray(calibration['offset_px'], float)
    result = np.tile(base, (len(times), 1))
    if not calibration.get('use_tilt'):
        return result
    try:
        gt, gravity = read_gravity(session)
    except (ValueError, OSError):
        return result
    clock = np.asarray(times) + origin
    g = np.column_stack([np.interp(clock, gt, gravity[:, k]) for k in range(3)])
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    X = tilt_features(g, np.asarray(calibration['up']), np.asarray(calibration['basis']))
    # Never extrapolate far beyond the tilt seen while calibrating.
    length = np.linalg.norm(X, axis=1, keepdims=True)
    X *= np.minimum(1., calibration['max_tilt_rad'] / np.maximum(length, 1e-9))
    return result + X @ np.asarray(calibration['gain_px_per_rad']).T


def summary(result):
    dx, dy = result['offset_px']
    err = result['heldout_error_px']
    text = (f"Tip offset ({dx:+.1f}, {dy:+.1f}) px from LED | {result['samples']} samples over "
            f"{result['duration_s']:.1f} s | held-out error {err['constant']:.1f} px constant")
    if result['rocking_deg'] is None:
        return text + ' | no IMU data, tilt not checked'
    tilt = 'used' if result['use_tilt'] else 'not used'
    return text + f", {err['tilt']:.1f} px with tilt ({tilt}), rocking {result['rocking_deg']:.0f} deg"
