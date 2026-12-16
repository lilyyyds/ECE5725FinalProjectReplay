"""IMU-only tip calibration: where the IMU sits relative to the pen tip.

Hold the tip on one point and rock the pen. The IMU then moves on a sphere
around the tip, and the accelerometer reads

    f = dw x r + w x (w x r) + g(t)

with w the gyro rate, dw its rate of change, r the vector from the tip to the
IMU in the IMU's own axes, and g(t) the reaction to gravity in those axes.
Gravity is carried with the gyro from the start of each short window, so g(t)
is linear in its value there; r and one gravity vector per window are solved
by least squares. Short windows keep gyro drift out of the gravity estimate.
No camera or LED is used. The fit is repeated on each half of the rocking, and
the two must agree for the result to count.
"""
import json
from pathlib import Path
import time

import numpy as np

FILE = 'imu_tip.json'
STILL_S = 1.         # still at the start, for the gyro bias
HZ = 100.
WINDOW_S = .5          # gravity is re-estimated every half second
SMOOTH = 5             # samples (about 50 ms at 100 Hz) before differentiating the gyro
ROCKING_RAD_S = .5     # gyro rate that counts as rocking
MIN_ROCKING_S = 2.
MAX_HALF_SPREAD = .25  # the halves' lengths may differ by this share of the length
MIN_SIGNAL_RATIO = 1.  # rocking signal (r terms) over what the model leaves unexplained


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation(v):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = skew(v / angle)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def smooth(x, n=SMOOTH):
    if n <= 1:
        return np.asarray(x, float)
    kernel = np.ones(n) / n
    return np.column_stack([np.convolve(np.pad(c, n // 2, mode='edge'), kernel, mode='valid')[:len(c)]
                            for c in np.asarray(x, float).T])


def read(folder):
    """(t s, accel m/s^2, gyro rad/s) from an imu.csv in FOLDER or FOLDER/imu."""
    folder = Path(folder)
    path = folder / 'imu.csv' if (folder / 'imu.csv').is_file() else folder / 'imu' / 'imu.csv'
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    if len(data) < 50:
        raise ValueError('Too few IMU samples')
    return data[:, 0] / 1e9, data[:, 1:4], data[:, 4:7]


def gyro_bias(t, gyro, seconds=.5):
    """Median gyro over the first half second if the pen was still then, else zero."""
    first = gyro[t <= t[0] + seconds]
    if len(first) >= 10 and np.median(np.linalg.norm(first - np.median(first, 0), axis=1)) < .02 \
            and np.linalg.norm(np.median(first, 0)) < .1:
        return np.median(first, 0)
    return np.zeros(3)


def solve(t, accel, gyro, window_s=None):
    """Least squares for r and one gravity vector per window. Returns (r, info)."""
    window_s = WINDOW_S if window_s is None else window_s
    rate = np.gradient(gyro, t, axis=0)
    blocks = np.floor((t - t[0]) / window_s).astype(int)
    count = blocks.max() + 1
    rows = np.zeros((3 * len(t), 3 + 3 * count))
    carry = np.eye(3)
    for i in range(len(t)):
        if i and blocks[i] != blocks[i - 1]:
            carry = np.eye(3)
        elif i:
            carry = carry @ rotation((gyro[i - 1] + gyro[i]) / 2 * (t[i] - t[i - 1]))
        w = skew(gyro[i])
        rows[3 * i:3 * i + 3, :3] = skew(rate[i]) + w @ w
        rows[3 * i:3 * i + 3, 3 + 3 * blocks[i]:6 + 3 * blocks[i]] = carry.T
    target = accel.reshape(-1)
    # Some BLAS builds raise spurious floating point flags in these products.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        x, *_ = np.linalg.lstsq(rows, target, rcond=None)
        left = target - rows @ x
        gravity_only, *_ = np.linalg.lstsq(rows[:, 3:], target, rcond=None)
        without = target - rows[:, 3:] @ gravity_only
        signal = rows[:, :3] @ x[:3]
    if not (np.isfinite(x).all() and np.isfinite(left).all()):
        raise ValueError('The fit did not converge')
    return x[:3], dict(residual=float(np.sqrt(np.mean(left ** 2))),
                       residual_without=float(np.sqrt(np.mean(without ** 2))),
                       signal=float(np.sqrt(np.mean(signal ** 2))))


def calibrate(t, accel, gyro, window_s=None, smoothing=SMOOTH):
    """r (tip to IMU, IMU axes) from a pivot recording, with its checks."""
    gyro = gyro - gyro_bias(t, gyro)
    accel, gyro = smooth(accel, smoothing), smooth(gyro, smoothing)
    moving = np.flatnonzero(np.linalg.norm(gyro, axis=1) >= ROCKING_RAD_S)
    if len(moving) < 2 or t[moving[-1]] - t[moving[0]] < MIN_ROCKING_S:
        raise ValueError(f'Too little rocking: rock the pen for at least {MIN_ROCKING_S:g} s with the tip held still')
    keep = slice(moving[0], moving[-1] + 1)
    t, accel, gyro = t[keep], accel[keep], gyro[keep]
    r, info = solve(t, accel, gyro, window_s)
    half = len(t) // 2
    halves = [solve(t[s], accel[s], gyro[s], window_s)[0] for s in (slice(0, half), slice(half, None))]
    length = float(np.linalg.norm(r))
    lengths = [float(np.linalg.norm(h)) for h in halves]
    spread = abs(lengths[0] - lengths[1]) / max(length, 1e-6)
    cosine = float(halves[0] @ halves[1] / max(lengths[0] * lengths[1], 1e-12))
    ratio = info['signal'] / max(info['residual'], 1e-9)
    reasons = []
    if spread > MAX_HALF_SPREAD:
        reasons.append(f'the two halves disagree ({lengths[0] * 100:.1f} and {lengths[1] * 100:.1f} cm)')
    if ratio < MIN_SIGNAL_RATIO:
        reasons.append(f'the rocking signal is weaker than the noise ({ratio:.2f}x): rock faster')
    return dict(version=1, r_cm=[round(float(v) * 100, 2) for v in r], length_cm=round(length * 100, 2),
                direction=[round(float(v), 4) for v in r / max(length, 1e-12)],
                halves_cm=[round(v * 100, 2) for v in lengths], halves_cosine=round(cosine, 3),
                rocking_s=round(float(t[-1] - t[0]), 2),
                rocking_deg_s=round(float(np.degrees(np.median(np.linalg.norm(gyro, axis=1)))), 1),
                signal_m_s2=round(info['signal'], 3), residual_m_s2=round(info['residual'], 3),
                residual_without_m_s2=round(info['residual_without'], 3),
                ok=not reasons, problems=reasons)


def calibrate_folder(folder):
    result = calibrate(*read(folder))
    result['source'] = Path(folder).name
    return result


def summary(result):
    x, y, z = result['r_cm']
    text = (f"IMU is {result['length_cm']:.1f} cm from the tip (x {x:+.1f}, y {y:+.1f}, z {z:+.1f} cm in IMU axes); "
            f"halves {result['halves_cm'][0]:.1f} and {result['halves_cm'][1]:.1f} cm, "
            f"rocking {result['rocking_s']:.1f} s at {result['rocking_deg_s']:.0f} deg/s")
    return text + ('' if result['ok'] else ' | NOT RELIABLE: ' + '; '.join(result['problems']))


def save(result, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(path)


def record(args, read, clock=time.monotonic_ns, sleep=time.sleep, say=print, data_root='data'):
    """Record a pivot with the IMU alone, fit it and save it. Returns the result."""
    from .capture.record_imu import record_session
    folder = Path(args.out) if args.out else Path(data_root) / time.strftime('imutip_%Y%m%d_%H%M%S')
    total = STILL_S + args.seconds
    say('Put the pen tip on one point and keep it there until "Done".')
    say(f'Hold the pen still for {STILL_S:g} s, then circle it around the tip for {args.seconds:g} s:')
    say('the top of the pen draws a circle, the tip does not move.')
    state = dict(start=None, said=-1)

    def cue():
        now = clock()
        if state['start'] is None:
            state['start'] = now
        elapsed = (now - state['start']) / 1e9
        mark = int(elapsed)
        if mark != state['said']:
            state['said'] = mark
            if elapsed < STILL_S:
                say('  hold still')
            elif mark == int(STILL_S):
                say('  circle now')
            elif total - elapsed > 0:
                say(f'  {int(np.ceil(total - elapsed))}')
        return False

    meta = record_session(read, folder, HZ, total, clock=clock, sleep=sleep, stop=cue,
                          label='imu_tip', session_id=folder.name)
    say('Done: you can lift the pen.')
    if meta.get('status') != 'completed':
        raise ValueError(f"IMU recording {meta.get('status')}: {meta.get('error', '')}")
    result = calibrate_folder(folder)
    save(result, folder / FILE)
    if result['ok']:
        save(result, Path(data_root) / FILE)
    return result

