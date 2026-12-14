import json
import numpy as np
import pytest
from smart_note.cli import main
from smart_note.pipeline import load_engine
from smart_note.replay.ink_timing import detect_reveal_times, fill_nearest, writing_intervals, attach_ink_timing
from smart_note.tracking.demo import make_ink_demo

PAPER, INK, SKIN = 250, 40, 170


def run(frames, mask, final, **options):
    samples = [(np.asarray(f, np.uint8), i / 10) for i, f in enumerate(frames)]
    return detect_reveal_times(samples, mask, np.asarray(final, np.uint8), **options)[0]


def scene(width=6):
    mask = np.zeros((1, width), bool)
    mask[0, 1:5] = True
    final = np.full((1, width), PAPER)
    final[mask] = INK
    return mask, final


def test_ink_pixels_time_in_order_and_hand_over_paper_is_ignored():
    mask, final = scene()
    frames = [np.full((1, 6), PAPER) for _ in range(12)]
    for i in range(3, 12):
        frames[i] = frames[i - 1].copy() if i > 3 else frames[i].copy()
    # Hand rests on future ink pixels 3-4 for frames 2-4 before anything is written, then leaves.
    for i in (2, 3, 4):
        frames[i][0, 3:5] = SKIN
    for column, frame_index in ((1, 5), (2, 6), (3, 7), (4, 8)):
        for i in range(frame_index, 12):
            frames[i][0, column] = INK
    reveal = run(frames, mask, final, baseline_frames=2, persist=2)
    assert reveal[0, 1:5] == pytest.approx([.5, .6, .7, .8])
    assert np.isinf(reveal[0, [0, 5]]).all()


def test_hand_resting_on_fresh_ink_delays_but_never_cancels():
    mask, final = scene()
    frames = [np.full((1, 6), PAPER) for _ in range(12)]
    for i in range(3, 12):
        frames[i][0, 1:5] = INK
    for i in (4, 5, 6):
        frames[i][0, 1:3] = SKIN
    reveal = run(frames, mask, final, baseline_frames=2, persist=2)
    assert reveal[0, 1:5] == pytest.approx([.3] * 4)
    # Covered from the very first inked frame: timed when uncovered, not lost.
    frames = [np.full((1, 6), PAPER) for _ in range(12)]
    for i in range(3, 12):
        frames[i][0, 1:5] = SKIN if i < 6 else INK
    assert run(frames, mask, final, baseline_frames=2, persist=2)[0, 1] == pytest.approx(.6)


def test_pen_passing_quickly_is_not_ink():
    mask, final = scene()
    frames = [np.full((1, 6), PAPER) for _ in range(10)]
    frames[3][0, 1:5] = INK          # one dark frame only: the pen shaft sweeping by
    frames[7][0, 1:5] = INK
    frames[8][0, 1:5] = INK
    frames[9][0, 1:5] = INK
    assert run(frames, mask, final, baseline_frames=2, persist=2)[0, 1] == pytest.approx(.7)


def test_fill_stays_within_component_and_distance():
    mask = np.zeros((1, 9), bool)
    mask[0, :4] = mask[0, 6:] = True
    reveal = np.full(mask.shape, np.inf)
    reveal[0, 0] = 1.
    filled, count = fill_nearest(reveal, mask, 2)
    assert filled[0, :3] == pytest.approx([1, 1, 1]) and np.isinf(filled[0, 3]) and np.isinf(filled[0, 6:]).all()
    assert count == 2
    assert writing_intervals(np.array([.1, .2, .25, .8, .9, .9, 1.5])) == [[.1, .25], [.8, .9]]


def test_markerless_demo_end_to_end(tmp_path):
    report = make_ink_demo(tmp_path / 'demo')
    assert report['method'] == 'markerless_ink_appearance'
    assert report['coverage_fraction'] > .95
    intervals = report['writing_intervals_s']
    assert len(intervals) == 2 and intervals[1][0] - intervals[0][1] > .3   # the pause before the base
    replay = tmp_path / 'demo' / 'replay'
    times = np.load(replay / 'video_timing.npz')['reveal_times']
    assert times[25, 30] < times[50, 30] < times[85, 50] < times[85, 100]
    engine = load_engine(replay)
    assert engine.duration == pytest.approx(report['duration_s'])
    with pytest.raises(FileExistsError):
        attach_ink_timing(replay, tmp_path / 'demo' / 'capture' / 'video.avi', assume_fps=30, same_view=True)


def test_cli_markerless_demo_and_argument_errors(tmp_path, capsys):
    assert main(['video-demo', '--markerless', '--out', str(tmp_path / 'demo')]) == 0
    assert json.loads(capsys.readouterr().out)['method'] == 'markerless_ink_appearance'
    replay = tmp_path / 'demo' / 'replay'
    assert main(['ink-replay', str(replay), '--video', str(tmp_path / 'demo' / 'capture' / 'video.avi'),
                 '--assume-fps', '30', '--same-view']) == 1
    assert 'already exists' in capsys.readouterr().err
