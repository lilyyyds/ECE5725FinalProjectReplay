import csv
import json
import numpy as np
import pytest

from smart_note.vision.extract_ink import extract_ink, skeletonize
from smart_note.vision.extract_strokes import trace_strokes, reorder
from smart_note.replay.replay_engine import ReplayEngine
from smart_note.models.dataset import load_imu, load_pair


def fixture_image():
    image = np.full((60, 80, 3), 255, np.uint8)
    image[8:46, 12:17] = (25, 40, 70)
    image[41:46, 12:55] = (25, 40, 70)
    return image


def test_original_pixels_and_monotonic_reveal():
    image = fixture_image()
    mask = extract_ink(image, min_area=2)
    strokes = trace_strokes(skeletonize(mask))
    engine = ReplayEngine(image, mask, strokes, duration=2)
    assert np.all(engine.frame(0) == 255)
    first, second = engine.frame(.5), engine.frame(1.5)
    assert np.any(first < 255)
    assert np.all((first < 255) <= (second < 255))
    final = engine.frame(engine.duration)
    assert np.array_equal(final[mask], image[mask])
    assert np.all(final[~mask] == 255)


def test_blank_rejected():
    with pytest.raises(ValueError, match='ink'):
        extract_ink(np.full((30, 30, 3), 255, np.uint8))


@pytest.mark.parametrize('shape', ['loop', 'branch', 'dot'])
def test_graph_covers_all_pixels(shape):
    mask = np.zeros((15, 15), bool)
    if shape == 'loop':
        mask[3, 3:11] = mask[10, 3:11] = True
        mask[3:11, 3] = mask[3:11, 10] = True
    elif shape == 'branch':
        mask[2:13, 7] = mask[7, 2:13] = True
    else:
        mask[7, 7] = True
    strokes = trace_strokes(mask)
    covered = {tuple(p) for s in strokes for p in s['points']}
    assert covered == {(int(x), int(y)) for y, x in np.argwhere(mask)}


def test_reorder_requires_permutation():
    strokes = [{'id': 0, 'points': [[0, 0], [1, 1]]}, {'id': 1, 'points': [[3, 3]]}]
    assert reorder(strokes, [1, 0], [0])[1]['points'][0] == [1, 1]
    with pytest.raises(ValueError):
        reorder(strokes, [0, 0])


def test_csv_schema_and_time_validation(tmp_path):
    path = tmp_path / 'imu.csv'
    path.write_text('timestamp_ns,ax,ay,az,gx,gy,gz\n0,0,0,9.8,0,0,0\n10000000,1,0,9.8,0,0,0\n')
    t, x = load_imu(path)
    assert x.shape == (2, 6)
    assert t[1] == .01
    path.write_text(path.read_text().replace('10000000', '0'))
    with pytest.raises(ValueError, match='increasing'):
        load_imu(path)


def test_paired_data_preserves_pen_up(tmp_path):
    (tmp_path / 'imu.csv').write_text('timestamp_ns,ax,ay,az,gx,gy,gz\n0,0,0,9.8,0,0,0\n10000000,1,0,9.8,0,0,0\n20000000,1,0,9.8,0,0,0\n')
    (tmp_path / 'trajectory.csv').write_text('timestamp_ns,x_mm,y_mm,pen_down\n0,0,0,1\n10000000,1,0,0\n20000000,2,1,1\n')
    x, delta, pen, t = load_pair(tmp_path)
    assert pen.tolist() == [1, 0, 1]
    assert np.allclose(delta, [[0, 0], [1, 0], [1, 1]])


def test_pause_restart_and_speed():
    image = fixture_image()
    mask = extract_ink(image)
    engine = ReplayEngine(image, mask, trace_strokes(skeletonize(mask)), duration=2)
    engine.advance(.3)
    assert engine.position == 0
    engine.restart()
    engine.speed = 2
    engine.advance(.3)
    assert engine.position == .6
    engine.playing = False
    engine.advance(1)
    assert engine.position == .6
    engine.restart()
    assert engine.position == 0 and engine.playing


def test_imu_timing_preserves_complete_coverage():
    image = fixture_image()
    mask = extract_ink(image)
    engine = ReplayEngine(image, mask, trace_strokes(skeletonize(mask)), duration=2)
    t = np.linspace(0, 3, 301)
    imu = np.zeros((301, 6))
    imu[:, 2] = 9.81
    imu[100:200, 5] = 2
    engine.apply_motion_timing(t, imu)
    assert engine.duration == 3
    assert np.all(engine.frame(0) == 255)
    assert np.array_equal(engine.frame(3)[mask], image[mask])
    assert np.median(engine.reveal_times[mask]) > .9


def test_thinning_preserves_small_retained_components():
    mask = np.zeros((20, 20), bool)
    mask[3:5, 3:5] = True
    mask[10:18, 12] = True
    skeleton = skeletonize(mask)
    assert skeleton[3:5, 3:5].any()
    assert skeleton[10:18, 12].any()


def test_completion_includes_endpoints_with_floating_rounding():
    mask = np.zeros((30, 30), bool)
    mask[5:15, 5] = mask[5:15, 20] = True
    image = np.full((30, 30, 3), 255, np.uint8)
    image[mask] = 20
    engine = ReplayEngine(image, mask, trace_strokes(mask))
    assert np.array_equal(engine.frame(engine.duration)[mask], image[mask])


def test_disconnected_component_never_reveals_during_neighbor_stroke():
    mask = np.zeros((35, 35), bool)
    mask[5:25, 5:25] = True
    mask[5:25, 26] = True
    image = np.full((35, 35, 3), 255, np.uint8)
    image[mask] = 20
    strokes = trace_strokes(skeletonize(mask))
    strokes.sort(key=lambda stroke: 0 if stroke['points'][0][0] == 26 else 1)
    engine = ReplayEngine(image, mask, strokes)
    first_end = engine.windows[0][1]
    assert np.all(engine.frame(first_end)[5:25, 5:25] == 255)
    assert np.array_equal(engine.frame(engine.duration)[mask], image[mask])
