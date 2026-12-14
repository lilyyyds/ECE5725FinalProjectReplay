import json
import os
from pathlib import Path
import threading
import time
import cv2
import numpy as np
import pytest
from smart_note.cli import main
from smart_note.pipeline import build, load_engine
from smart_note.models.trajectory import split_sessions
from smart_note.models.evaluate import evaluate


def test_cli_demo_export_and_existing_output(tmp_path):
    demo = tmp_path / 'demo'
    assert main(['demo', '--out', str(demo)]) == 0
    assert main(['export', str(demo / 'replay'), '--out', str(tmp_path / 'frames'), '--fps', '2']) == 0
    frames = sorted((tmp_path / 'frames').glob('*.png'))
    assert len(frames) >= 11
    assert np.all(cv2.imread(str(frames[0])) == 255)
    engine = load_engine(demo / 'replay')
    assert np.array_equal(cv2.imread(str(frames[-1]))[engine.mask], engine.image[engine.mask])
    original = (demo / 'replay' / 'strokes.json').read_bytes()
    assert main(['demo', '--out', str(demo)]) == 1
    assert (demo / 'replay' / 'strokes.json').read_bytes() == original


def test_crop_metadata_and_empty_crop(tmp_path):
    image = np.full((100, 120, 3), 255, np.uint8)
    image[20:60, 30:37] = 20
    photo = tmp_path / 'photo.png'
    cv2.imwrite(str(photo), image)
    data = build(photo, tmp_path / 'result', crop=[20, 10, 60, 60], max_size=30)
    assert data['crop_xywh'] == [20, 10, 60, 60]
    assert data['scale_xy'] == [.5, .5]
    assert data['width'] == 30
    with pytest.raises(ValueError, match='Crop'):
        build(photo, tmp_path / 'invalid', crop=[100, 0, 60, 60])
    assert not (tmp_path / 'invalid').exists()


def test_session_split_has_no_leakage(tmp_path):
    for i, session in enumerate(['round1', 'round1', 'round2']):
        sample = tmp_path / str(i)
        sample.mkdir()
        (sample / 'metadata.json').write_text(json.dumps({'session_id': session}))
        (sample / 'trajectory.csv').touch()
    train, validation = split_sessions(tmp_path, {'round2'})
    assert len(train) == 2 and len(validation) == 1
    assert set(train).isdisjoint(validation)
    with pytest.raises(ValueError, match='held-out'):
        split_sessions(tmp_path, {'missing'})


def test_evaluation_translation_and_overlay(tmp_path):
    prediction = tmp_path / 'prediction.csv'
    truth = tmp_path / 'truth.csv'
    prediction.write_text('timestamp_ns,x_mm,y_mm,pen_probability\n0,0,0,1\n10000000,1,2,0\n20000000,2,4,1\n')
    truth.write_text('timestamp_ns,x_mm,y_mm,pen_down\n0,10,20,1\n10000000,11,22,0\n20000000,12,24,1\n')
    report = evaluate(prediction, truth, tmp_path / 'eval')
    assert report['rmse_mm'] == 0 and report['pen_accuracy'] == 1
    assert cv2.imread(str(tmp_path / 'eval' / 'trajectory_overlay.png')) is not None


def test_pygame_dummy_replay_loop(tmp_path, monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_AUDIODRIVER', 'dummy')
    import pygame
    from smart_note.replay.pitft_ui import run
    assert main(['demo', '--out', str(tmp_path / 'demo')]) == 0
    def quit_soon():
        for _ in range(100):
            if pygame.display.get_surface() is not None:
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                return
            time.sleep(.01)
    worker = threading.Thread(target=quit_soon)
    worker.start()
    run(tmp_path / 'demo' / 'replay')
    worker.join(2)
    assert not worker.is_alive()
