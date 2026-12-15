"""Observed runs after the replay is on screen; the mode list shows it as processing."""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from smart_note import session as session_module
from smart_note.session import add_observed, mark_video, video_status, VIDEO_INPUTS


def test_a_lost_video_pass_is_not_shown_as_running_forever(tmp_path):
    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
    gone.wait()
    mark_video(tmp_path, state='running', started=time.time(), pid=gone.pid)
    assert video_status(tmp_path)['state'] == 'stopped'
    mark_video(tmp_path, state='running', started=time.time(), pid=os.getpid())
    assert video_status(tmp_path)['state'] == 'running'
    mark_video(tmp_path, state='running', started=time.time() - 120)      # never got a pid
    assert video_status(tmp_path)['state'] == 'stopped'
    assert video_status(tmp_path/'missing') is None


def _results(tmp_path):
    out = tmp_path/'results'
    out.mkdir()
    (out/'quality.json').write_text(json.dumps(dict(traced=dict(reached_fraction=.7),
                                                    preferred_mode='traced')))
    np.savez_compressed(out/VIDEO_INPUTS, led=np.zeros((3, 3)), ink=np.ones((4, 4), bool), offset=0.)
    return out


def test_video_pass_keeps_the_traced_replay_if_its_second_run_fails(tmp_path, monkeypatch):
    out = _results(tmp_path)

    def observe(folder, output, report, use_led):
        report['observed'] = dict(frames=10)
        report['preferred_mode'] = 'observed'
        return dict(lower=None)

    def traced(folder, output, report, *args):
        report['traced'] = dict(error='Matched path never touched the ink')

    monkeypatch.setattr(session_module, 'observe', observe)
    monkeypatch.setattr(session_module, 'traced', traced)
    monkeypatch.setattr(session_module, 'hear', lambda folder, report: None)
    add_observed(tmp_path, out)
    report = json.loads((out/'quality.json').read_text())
    assert report['traced']['reached_fraction'] == .7 and 'video_error' in report['traced']
    assert report['preferred_mode'] == 'traced' and report['observed'] == dict(frames=10)
    assert video_status(out)['state'] == 'done'


def test_video_pass_failure_is_reported(tmp_path, monkeypatch):
    out = _results(tmp_path)

    def broken(*args):
        raise ValueError('Video has no frames')

    monkeypatch.setattr(session_module, 'observe', broken)
    with pytest.raises(ValueError):
        add_observed(tmp_path, out)
    status = video_status(out)
    assert status['state'] == 'error' and 'no frames' in status['error']
    assert json.loads((out/'quality.json').read_text())['traced'] == dict(reached_fraction=.7)


def test_menu_line_counts_the_processing_time():
    from smart_note.replay.pitft_ui import menu_text, video_note
    now = time.time()
    assert video_note(dict(state='running', started=now - 65), now) == 'processing video 1:05'
    assert 'processing video' in menu_text('observed', {}, dict(state='running', started=now))
    assert video_note(dict(state='stopped')) == 'video processing failed'
    assert video_note(dict(state='done')) is None


def test_studio_starts_one_background_pass(tmp_path, monkeypatch):
    from smart_note.studio import start_video_job
    folder = tmp_path/'take'
    folder.mkdir()
    (folder/'video.avi').write_bytes(b'x')
    results = _results(folder)
    started = []

    class Job:
        pid = os.getpid()

    def popen(command, **kw):
        started.append((command, kw))
        return Job()

    monkeypatch.setattr(subprocess, 'Popen', popen)
    assert start_video_job(folder, results) is not None
    status = video_status(results)
    assert status['state'] == 'running' and status['pid'] == os.getpid()
    assert 'process-video' in started[0][0] and str(results) in started[0][0]
    assert started[0][1].get('start_new_session')             # survives Ctrl+C in the terminal
    assert start_video_job(folder, results) is None and len(started) == 1   # already running
    os.remove(results/VIDEO_INPUTS)
    mark_video(results, state='error')
    assert start_video_job(folder, results) is None                         # nothing to run on


def test_replay_screen_picks_up_observed_when_the_pass_finishes(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pygame
    from smart_note import pipeline
    from smart_note.replay import pitft_ui
    from smart_note.session import process
    from smart_note.tracking.demo import make_ink_demo
    make_ink_demo(tmp_path/'demo')
    results = tmp_path/'comparison'
    process(tmp_path/'demo'/'capture', results)
    mark_video(results, state='running', started=time.time(), pid=os.getpid())
    replays = [n for n in pitft_ui.REPLAY_MODES if (results/n/'strokes.json').exists() and
               (n == 'image' or (results/n/'video_timing.npz').exists())]
    main = [m for m in replays if m in ('traced', 'observed', 'fused')]
    index = 1 if 'traced' in main else 0          # where the processing entry goes
    loaded = []
    original = pipeline.load_engine
    monkeypatch.setattr(pipeline, 'load_engine', lambda path, *a, **kw: loaded.append(path) or original(path, *a, **kw))
    frame = [0]

    def key(k):
        return [pygame.event.Event(pygame.KEYDOWN, key=k)]

    def events():
        frame[0] += 1
        if frame[0] == 3:
            return key(pygame.K_1 + index)        # still processing: must not load
        if frame[0] == 4:
            assert results/'observed' not in loaded
            shutil.copytree(results/'video', results/'observed')
            mark_video(results, state='done', started=time.time())
        if frame[0] == 75:                        # after the once-a-second check
            return key(pygame.K_1 + index)
        if frame[0] == 80:
            return key(pygame.K_ESCAPE)
        return []

    monkeypatch.setattr(pygame.event, 'get', events)
    pitft_ui.run(comparison=results)
    assert results/'observed' in loaded and not pygame.get_init()
