import json
from types import SimpleNamespace

import numpy as np
import pytest

from smart_note import imu_tip
from smart_note.imu_tip import calibrate, rotation

TRUE = np.array([-.07, .01, .015])          # tip to IMU, metres, in IMU axes


def _log(R):
    angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (.5 if angle < 1e-9 else angle / (2 * np.sin(angle)))


def pivot(seconds=7., still=1., hz=1.2, cone=.3, seed=0):
    """A pen held at 45 degrees, tip fixed, still and then circling: what the IMU reads at 100 Hz."""
    rng = np.random.default_rng(seed)
    dt = 1e-3
    t = np.arange(0, seconds, dt)
    ramp = .5 - .5 * np.cos(np.pi * np.clip((t - still) / .6, 0, 1))
    phase = 2 * np.pi * hz * t
    base = rotation(np.array([np.radians(45), 0, 0]))
    turns = [rotation(cone * ramp[i] * np.array([np.sin(phase[i]), np.cos(phase[i]), 0])) @ base for i in range(len(t))]
    position = np.array([R @ TRUE for R in turns])
    accel = np.gradient(np.gradient(position, dt, axis=0), dt, axis=0)
    force = np.array([R.T @ (a + [0, 0, 9.81]) for R, a in zip(turns, accel)])
    gyro = np.array([_log(turns[max(i - 1, 0)].T @ turns[min(i + 1, len(t) - 1)]) / (2 * dt) for i in range(len(t))])
    k = slice(0, len(t), 10)
    return (t[k], force[k] + rng.normal(0, .03, force[k].shape),
            gyro[k] + np.array([.01, -.005, .008]) + rng.normal(0, .003, gyro[k].shape))


def test_circling_about_the_tip_gives_where_the_imu_is():
    result = calibrate(*pivot())
    assert result['ok'], result['problems']
    assert np.allclose(result['r_cm'], TRUE * 100, atol=.3)
    assert abs(result['halves_cm'][0] - result['halves_cm'][1]) < .3
    assert result['residual_m_s2'] < .06                       # about the sensor noise


def test_a_pen_that_hardly_moves_is_refused():
    t, accel, gyro = pivot(cone=.02)
    with pytest.raises(ValueError, match='Too little rocking'):
        calibrate(t, accel, gyro)


def test_record_fits_and_saves_with_a_fake_sensor(tmp_path):
    t, accel, gyro = pivot()
    now = [0]
    clock = lambda: now[0]

    def sleep(seconds):
        now[0] += max(int(seconds * 1e9), 1_000_000)

    def read():
        i = min(int(now[0] / 1e7), len(t) - 1)
        return (*accel[i], *gyro[i])

    said = []
    args = SimpleNamespace(seconds=6., out=None)
    result = imu_tip.record(args, read, clock=clock, sleep=sleep, say=said.append, data_root=tmp_path)
    assert result['ok'] and np.allclose(result['r_cm'], TRUE * 100, atol=.4)
    folder = next(tmp_path.glob('imutip_*'))
    assert json.loads((folder / imu_tip.FILE).read_text())['length_cm'] == result['length_cm']
    assert (tmp_path / imu_tip.FILE).is_file()                 # a good fit becomes the shared one
    assert '  circle now' in said and said[-1].startswith('Done')
    assert imu_tip.calibrate_folder(folder)['r_cm'] == result['r_cm']    # --refit gives the same
