import numpy as np
import pytest
from smart_note.imu_processing import calibrate, hold_reference, reconstruct


def still(n=300):
    return np.tile([0.,0.,9.81,.012,-.008,.015],(n,1))


def test_table_cal_and_moving_hold():
    raw = still()
    cal = calibrate(raw[:200])
    assert np.allclose(cal['gyro_bias_rad_s'], raw[0,3:])
    raw[25:65,4] += 1
    with pytest.raises(ValueError):
        calibrate(raw[:200])
    with pytest.raises(ValueError):
        hold_reference(np.arange(100)/100,raw[:100],cal)


def test_zero_motion_and_impact():
    raw = still()
    t = np.arange(len(raw))/100
    cal = calibrate(raw[:200])
    original = raw.copy()
    data, info = reconstruct(t,raw,cal)
    assert np.max(np.abs(data['velocity'])) < 1e-8
    assert np.all(data['pen'] == -1)
    assert np.array_equal(original,raw)
    raw[145,2] += 4
    raw[150,2] += 2
    data, info = reconstruct(t,raw,cal)
    assert info['tap_times_s'] == pytest.approx([1.45])
    assert data['pen'][145] == 1
    assert data['pen'][120] == -1


def test_tilt_with_bias_and_gaps():
    t = np.arange(300)/100
    raw = still()
    angle = np.clip(t-1.2,0,1)*.7
    raw[:,1] = 9.81*np.sin(angle)
    raw[:,2] = 9.81*np.cos(angle)
    raw[:,3] += np.gradient(angle,t)
    data, info = reconstruct(t,raw,None)
    assert info['bias_source'] == 'hold'
    assert np.max(np.abs(data['linear'])) < .06
    with pytest.raises(ValueError,match='gap'):
        gap = (t < 1.2) | (t > 2.6)                 # longer than one failed read (1 s I2C timeout)
        reconstruct(t[gap],raw[gap],None)


def test_cal_pin_and_touch(monkeypatch):
    import pygame as pg
    from types import SimpleNamespace
    from smart_note.capture.record_video import guided_input
    for event in [pg.event.Event(pg.KEYDOWN, key=pg.K_UNKNOWN,pin=22),
                  pg.event.Event(pg.MOUSEBUTTONDOWN,button=1,pos=(160,220))]:
        controls = SimpleNamespace(events=lambda size:[event])
        assert guided_input(controls,(320,240),True,False,True)[0] == 'cal'


def test_calibrated_session_uses_filtered_signals(tmp_path):
    from smart_note.session import analyze
    import json
    (tmp_path/'imu').mkdir()
    samples = still()
    samples[:,3] = .12
    cal = calibrate(samples[:200])
    meta = dict(monotonic_origin_ns=100,nominal_video_fps=30,requested_hz=100,
                status='completed',gyro_calibration=cal,hold_required=True)
    for f in [tmp_path,tmp_path/'imu']:
        (f/'metadata.json').write_text(json.dumps(meta))
    (tmp_path/'frames.csv').write_text('frame,timestamp_ns\n0,0\n1,2000000000\n')
    def save():
        np.savetxt(tmp_path/'imu/imu.csv',np.column_stack([np.arange(300)*1e7,samples]),
                   delimiter=',',header='timestamp_ns,ax,ay,az,gx,gy,gz',comments='')
    save()
    report, signals = analyze(tmp_path,tmp_path)
    assert report['processing']['bias_source']=='table'
    assert signals[1].max() == pytest.approx(0,abs=1e-6)
    assert (tmp_path/'imu_filtered.csv').exists()
    samples[30:45,1] = 3
    save()
    report, signals = analyze(tmp_path,tmp_path/'imu')
    assert signals is None and 'hold' in report['fusion']['reason']


def test_guided_recording_saves_cal_and_reports_hold(tmp_path):
    import json
    from smart_note.capture.record_imu import record_session
    from smart_note.models.dataset import load_imu
    now = 0
    def sleep(seconds):
        nonlocal now
        now += round(seconds*1e9)
    raw = still()
    cal = calibrate(raw[:200])
    live = {}
    folder = tmp_path/'imu'
    record_session(lambda: raw[0], folder, seconds=1.5, clock=lambda: now,
                   sleep=sleep, hold_required=True, calibration=cal, on_hold=live.update)
    meta = json.loads((folder/'metadata.json').read_text())
    assert live['hold_status'] == meta['hold_status'] == 'ok'
    assert meta['gyro_calibration'] == cal
    t, values = load_imu(folder/'imu.csv')
    assert np.array_equal(values,raw[:150])
    assert reconstruct(t,values,meta['gyro_calibration'])[1]['bias_source'] == 'table'


def test_cal_suppresses_spikes_and_rejects_vibration():
    raw = still(200)
    raw[0] = 0
    raw[31,4] += 1
    raw[90,2] += 3
    assert np.allclose(calibrate(raw)['gyro_bias_rad_s'], still()[0,3:])
    raw[::3,1] += 1
    with pytest.raises(ValueError,match='accel'):
        calibrate(raw)
    with pytest.raises(ValueError,match='gravity'):
        calibrate(np.zeros_like(raw))
