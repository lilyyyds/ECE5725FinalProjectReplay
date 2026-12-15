import json
import numpy as np
import pytest
from smart_note.capture.record_imu import record_session
from smart_note.models.align_to_image import align_strokes


class Clock:
    def __init__(self): self.now = 1000000000
    def clock(self): return self.now
    def sleep(self, seconds): self.now += max(1, round(seconds * 1e9))


def test_record_uses_one_clock_and_preserves_fault(tmp_path):
    clock = Clock()
    calls = []
    def read():
        calls.append(1)
        if len(calls) >= 4: raise OSError('Disconnected')
        return (0, 0, 9.81, 0, 0, 0)
    session = tmp_path / 'sample'
    meta = record_session(read, session, seconds=1, hz=100, clock=clock.clock, sleep=clock.sleep)
    assert meta['status'] == 'sensor_error'
    assert meta['samples'] == 3
    events = json.loads((session / 'events.json').read_text())
    assert events[0]['event'] == 'START' and events[-1]['event'] == 'DONE'
    assert events[0]['timestamp_ns'] == 0
    assert events[-1]['timestamp_ns'] >= 20000000
    with pytest.raises(FileExistsError):
        record_session(read, session, seconds=1)


def test_record_skips_a_single_failed_read(tmp_path):
    clock = Clock()
    calls = []
    def read():
        calls.append(1)
        if len(calls) in (4, 9, 10): raise OSError('[Errno 121] Remote I/O error')
        return (0, 0, 9.81, 0, 0, 0)
    meta = record_session(read, tmp_path / 'sample', seconds=.2, hz=100, clock=clock.clock, sleep=clock.sleep)
    assert meta['status'] == 'completed'
    assert meta['read_errors'] == 3
    rows = np.loadtxt(tmp_path / 'sample' / 'imu.csv', delimiter=',', skiprows=1)
    assert np.diff(rows[:, 0]).max() <= 30_000_000


def test_record_reopens_a_stuck_sensor(tmp_path):
    clock = Clock()
    state = dict(calls=0, broken=True)
    def read():
        state['calls'] += 1
        if 5 <= state['calls'] and state['broken']:
            raise OSError('[Errno 5] Input/output error')
        return (0, 0, 9.81, 0, 0, 0)
    def reopen():
        state['broken'] = False
        return read
    meta = record_session(read, tmp_path / 'sample', seconds=.3, hz=100, clock=clock.clock,
                          sleep=clock.sleep, reopen=reopen)
    assert meta['status'] == 'completed' and meta['reopened'] == 1
    assert meta['read_errors'] == 4


def test_record_rejects_invalid_rate(tmp_path):
    with pytest.raises(ValueError):
        record_session(lambda: (), tmp_path / 'sample', hz=float('nan'))
    assert not (tmp_path / 'sample').exists()


def test_alignment_orders_and_reverses_from_calibrated_prediction():
    strokes = [{'id': 0, 'points': [[1, 1], [2, 1]]},
               {'id': 1, 'points': [[8, 1], [9, 1]]}]
    xy = np.array([[9, 1], [8, 1], [2, 1], [1, 1]], float)
    result, report = align_strokes(strokes, xy, np.ones(4), np.array([[1, 0, 0], [0, 1, 0]]))
    assert [s['id'] for s in result] == [1, 0]
    assert result[0]['points'][0] == [9, 1]
    assert report['method'] == 'calibrated_nearest_path'


def test_record_accepts_shared_ground_truth_origin(tmp_path):
    clock = Clock()
    ready = []
    meta = record_session(lambda: (0, 0, 9.81, 0, 0, 0), tmp_path / 'paired',
                          seconds=.02, clock=clock.clock, sleep=clock.sleep,
                          origin_ns=clock.now - 1000000, ready=lambda: ready.append(True))
    assert ready == [True]
    assert meta['monotonic_origin_ns'] == 999000000
    assert (tmp_path / 'paired' / 'imu.csv').read_text().splitlines()[1].startswith('1000000,')
