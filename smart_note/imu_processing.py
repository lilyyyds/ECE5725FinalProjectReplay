"""Replay adaptation of the original imu_app and imu_viewer signal processing."""
import math
from datetime import datetime, timezone

import numpy as np

LOWPASS_HZ = 4.0
HIGHPASS_HZ = 0.15
GRAVITY = 9.81


def butter2(cutoff, fs, kind):
    """2nd-order Butterworth via bilinear transform -> (b, a)."""
    k = math.tan(math.pi * cutoff / fs)
    norm = 1 / (1 + math.sqrt(2) * k + k * k)
    a = np.array([1, 2 * (k * k - 1) * norm, (1 - math.sqrt(2) * k + k * k) * norm])
    if kind == 'low':
        b = np.array([k * k, 2 * k * k, k * k]) * norm
    else:
        b = np.array([1, -2, 1]) * norm
    return b, a


def lfilter(b, a, x, zi):
    y = np.empty_like(x)
    z = zi.copy()
    for i, xi in enumerate(x):
        yi = b[0] * xi + z[0]
        z[0] = b[1] * xi - a[1] * yi + z[1]
        z[1] = b[2] * xi - a[2] * yi
        y[i] = yi
    return y


def filtfilt(b, a, x):
    """Zero-phase filter along axis 0 (same padding/initial state idea as scipy)."""
    x = np.asarray(x, dtype=float)
    pad = min(9, len(x) - 1)
    comp = np.array([[-a[1], 1.0], [-a[2], 0.0]])
    zi = np.linalg.solve(np.eye(2) - comp, b[1:] - a[1:] * b[0])
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        s = x[:, j]
        ext = np.concatenate([2 * s[0] - s[pad:0:-1], s, 2 * s[-1] - s[-2:-pad - 2:-1]])
        y = lfilter(b, a, ext, zi * ext[0])
        y = lfilter(b, a, y[::-1], zi * y[-1])[::-1]
        out[:, j] = y[pad:len(y) - pad]
    return out


def rotvec_to_matrix(v):
    ang = np.linalg.norm(v)
    if ang < 1e-12:
        return np.eye(3)
    x, y, z = v / ang
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)


def cumtrapz(t, v):
    out = np.zeros_like(v)
    out[1:] = np.cumsum(np.diff(t)[:, None] * (v[1:] + v[:-1]) / 2, axis=0)
    return out


TILT_TRUST_M_S2 = 1.0   # use the accelerometer as a tilt reference only while |a| is this close to 1 g


def track_orientation(t, acc, gyr, bias, grav, tilt_gain=0.0):
    """Sensor->start-frame rotations from the gyro. With tilt_gain > 0 (1/s) this is a
    3D complementary filter (Mahony-style): every step nudges the estimate so the
    predicted gravity direction turns toward the measured one, so tilt error cannot
    build up. Yaw (rotation about vertical) is not corrected; it does not affect
    gravity removal. Samples far from 1 g (impacts, fast moves) are not trusted."""
    up = grav / np.linalg.norm(grav)
    g = np.linalg.norm(grav)
    rots = [np.eye(3)]
    for i in range(1, len(t)):
        w = 0.5 * (gyr[i] + gyr[i - 1]) - bias
        if tilt_gain:
            a = acc[i - 1]
            na = np.linalg.norm(a)
            if abs(na - g) < TILT_TRUST_M_S2:
                pred = rots[-1].T @ up
                w = w + tilt_gain * np.cross(a / na, pred)
        rots.append(rots[-1] @ rotvec_to_matrix(w * (t[i] - t[i - 1])))
    return np.array(rots)


FILTER_PRESETS = {'current': 0.15, 'light': 0.075, 'strong': 0.30, 'lowpass_only': 0.0}
COMP_TILT_GAIN = 1.0    # Complementary tilt correction gain in 1/s

# ---------- pen-tap method ----------
TAP_ACCEL_M_S2 = 1.5   # upward (world Z) acceleration spike when the tip hits paper
TAP_SEPARATION_S = 0.15
LIFT_CM = 0.3          # height above the tap level that counts as "in the air"
ACTIVE_HF = 0.15       # accel >8 Hz energy (m/s^2) that counts as moving
ACTIVE_GYRO = 0.35     # rad/s that counts as moving
IMPACT_END_FRAC = 0.15  # impact is over when upward accel falls below this share of its peak
IMPACT_MAX_S = 0.1


def find_taps(t, az, threshold=TAP_ACCEL_M_S2, separation=TAP_SEPARATION_S):
    """Indices of local maxima of upward acceleration above threshold, merged
    when closer than `separation` (the larger peak wins)."""
    taps = []
    for i in range(1, len(az) - 1):
        if az[i] > threshold and az[i] >= az[i - 1] and az[i] >= az[i + 1]:
            if taps and t[i] - t[taps[-1]] < separation:
                if az[i] > az[taps[-1]]:
                    taps[-1] = i
            else:
                taps.append(i)
    return taps


def impact_end(t, az, i, stop=None):
    """First sample after tap i where the impact spike has died away (pen at rest
    vertically). Capped at IMPACT_MAX_S after the peak and before index `stop`."""
    stop = len(az) - 1 if stop is None else stop
    j = i
    while j < stop and az[j + 1] > IMPACT_END_FRAC * az[i] and t[j + 1] - t[i] <= IMPACT_MAX_S:
        j += 1
    return min(j + 1, stop)



def calibrate(samples):
    values = np.asarray(samples, float)
    if values.ndim != 2 or values.shape[1] != 6 or len(values) < 10 or not np.isfinite(values).all():
        raise ValueError('CAL failed: insufficient readings')
    # Suppress isolated spikes, but also check raw outlier frequency so that
    # the median filter cannot hide sustained high-frequency vibration.
    filtered = np.median(np.lib.stride_tricks.sliding_window_view(values, 5, axis=0), axis=-1)
    center = np.median(filtered,axis=0)
    gravity = np.linalg.norm(center[:3])
    rate = np.linalg.norm(center[3:])
    if abs(gravity-GRAVITY) > .8:
        raise ValueError(f'CAL gravity {gravity:.2f} m/s2 (expected 9.81 +/- 0.8)')
    if rate > .25:
        raise ValueError(f'CAL gyro bias {rate:.3f} rad/s (limit 0.25)')
    errors = []
    for axes, limit, raw_limit, label, unit in [
            (slice(3,6), .03, .09, 'gyro', 'rad/s'),
            (slice(0,3), .20, .55, 'accel', 'm/s2')]:
        deviation = np.linalg.norm(filtered[:,axes]-center[axes],axis=1)
        raw = np.linalg.norm(values[:,axes]-center[axes],axis=1)
        spread = float(np.percentile(deviation,95))
        if spread > limit:
            raise ValueError(f'CAL {label} {spread:.3f} {unit} (limit {limit})')
        if np.mean(raw > raw_limit) > .10:
            raise ValueError(f'CAL {label} noisy {np.mean(raw > raw_limit):.0%} (limit 10%)')
        errors.append(deviation/limit)
    good = np.maximum(*errors) <= 1.
    bias = filtered[good,3:].mean(axis=0)
    return dict(gyro_bias_rad_s=bias.tolist(), samples=len(values), used_samples=int(good.sum()),
                gyro_spread_rad_s=float(np.percentile(errors[0],95)*.03),
                accel_spread_m_s2=float(np.percentile(errors[1],95)*.20),
                gravity_norm_m_s2=float(gravity), filter='5-sample median, p95 deviation',
                measured_utc=datetime.now(timezone.utc).isoformat(),seconds=2.,
                method='pen resting on table')


def hold_reference(t, values, cal):
    hold = values[t < 1.]
    if len(hold) < 10 or t[0] > .1 or t[len(hold)-1] < .9:
        raise ValueError('Incomplete one-second hold')
    hold = np.median(np.lib.stride_tricks.sliding_window_view(hold,5,axis=0),axis=-1)
    grav = hold[:,:3].mean(axis=0)
    bias = np.asarray(cal['gyro_bias_rad_s'] if cal else hold[:,3:].mean(axis=0),float)
    if bias.shape != (3,) or not np.isfinite(bias).all() or np.linalg.norm(bias) > .25:
        raise ValueError('Invalid gyro reference')
    if (abs(np.linalg.norm(grav)-GRAVITY) > .8 or
            np.linalg.norm(hold[:,:3]-hold[0,:3],axis=1).max() > 1. or
            np.linalg.norm(hold[:,3:]-bias,axis=1).max() > .3):
        raise ValueError('Moved during hold')
    return grav, bias


MAX_GAP_S = 1.2     # one failed I2C read used to stall for the 1 s kernel timeout


def reconstruct(t, values, cal, preset='current', complementary=True):
    """Offline analysis at uniform spacing, returned on the camera session clock."""
    if len(t)<2 or not np.isfinite(values).all() or not np.isfinite(t).all():
        raise ValueError('Invalid IMU data')
    dt = np.diff(t)
    # Short gaps (a reconnected sensor) are interpolated on the uniform grid below.
    if dt.min() <= 0 or dt.max() > MAX_GAP_S:
        raise ValueError('IMU gap or invalid sample interval')
    grav,bias = hold_reference(t,values,cal)
    if t[-1] < 1.2:
        raise ValueError('Too little motion data after hold')
    grid = np.linspace(t[0], t[-1], len(t))
    fs = 1/(grid[1]-grid[0])
    samples = np.column_stack([np.interp(grid,t,col) for col in values.T])
    acc,gyr = samples[:,:3],samples[:,3:]
    gain = COMP_TILT_GAIN if complementary else 0.
    rotations = track_orientation(grid,acc,gyr,bias,grav,gain)
    up = grav/np.linalg.norm(grav)
    right = np.cross([0.,0.,1.],up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross([0.,1.,0.],up)
    right /= np.linalg.norm(right)
    basis = np.stack([right,np.cross(up,right),up])
    world = np.einsum('nij,nj->ni',rotations,acc)-grav
    linear = np.einsum('nj,ij->ni',world,basis)
    low = min(LOWPASS_HZ, .45*fs)
    filtered = filtfilt(*butter2(low,fs,'low'),linear)
    velocity = cumtrapz(grid, filtered)
    high = FILTER_PRESETS[preset]
    if high:
        velocity = filtfilt(*butter2(high,fs,'high'),velocity)
    position = cumtrapz(grid,velocity)
    z = linear[:,2]
    taps = [i for i in find_taps(grid,z) if grid[i] >= 1.]
    rests = [impact_end(grid,z,i) for i in taps]
    pen = np.full(len(grid),-1)
    if taps:
        vz = cumtrapz(grid,linear)[:,2]
        knots = [0,*rests]
        if knots[-1] != len(grid)-1:
            knots.append(len(grid)-1)
        vz -= np.interp(grid,grid[knots],vz[knots])
        height = cumtrapz(grid,vz[:,None])[:,0]
        height -= np.interp(grid,grid[rests],height[rests])
        for i,rest,end in zip(taps,rests,taps[1:]+[len(grid)]):
            pen[i:end] = 0
            pen[i:rest+1] = 1
            j = rest
            while j < end and height[j] < LIFT_CM/100:
                pen[j] = 1
                j += 1
    hf = filtfilt(*butter2(min(8.,.4*fs),fs,'high'),acc)
    smooth = lambda a: np.convolve(np.linalg.norm(a,axis=1),np.ones(5)/5,'same')
    active = (smooth(hf)>ACTIVE_HF) | (smooth(gyr-bias)>ACTIVE_GYRO)
    def restore(arr):
        return np.column_stack([np.interp(t,grid,col) for col in arr.T])
    idx = np.clip(np.rint((t-grid[0])*fs).astype(int),0,len(grid)-1)
    data = dict(linear=restore(filtered),gyro=values[:,3:]-bias,
                velocity=restore(velocity),position=restore(position),pen=pen[idx],active=active[idx])
    info = dict(bias_source='table' if cal else 'hold',gyro_bias_rad_s=bias.tolist(),
                gravity_m_s2=grav.tolist(),lowpass_hz=low,highpass_hz=high,tilt_gain=gain,
                tap_times_s=grid[taps].tolist(),sampling_hz=float(fs),max_gap_s=float(dt.max()),
                warning='Relative IMU trajectory and contact candidates only. Heading and drift are uncorrected by vision.')
    return data,info
