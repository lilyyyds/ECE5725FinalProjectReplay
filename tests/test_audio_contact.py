"""Microphone: pen-on-paper sound as evidence of contact, recorded on the take's clock."""
import json
import os
import signal
import stat
import struct
import sys
import time

import cv2
import numpy as np

from smart_note.audio_contact import (contact_from_sound, load_sound, pen_sound, read_wav,
                                      sound_level)
from smart_note.capture.record_audio import AudioRecorder, find_microphone
from smart_note.replay.trace import trace

RATE = 16000


def _wav(path, samples, rate=RATE, finished=True):
    pcm = (np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes()
    size = len(pcm) if finished else 0          # arecord killed before fixing the header
    header = (b'RIFF' + struct.pack('<I', 36 + size) + b'WAVEfmt ' +
              struct.pack('<IHHIIHH', 16, 1, 1, rate, rate * 2, 2, 16) + b'data' + struct.pack('<I', size))
    path.write_bytes(header + pcm)


def _desk(seconds, bursts, seed=0):
    """Room noise with mains hum, plus pen scratches (band noise 3-6 kHz) in `bursts`."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    x = .002 * rng.normal(size=len(t)) + .02 * sum(np.sin(2 * np.pi * f * t) for f in (50, 100, 150))
    scratch = np.fft.irfft(np.fft.rfft(rng.normal(size=len(t))) *
                           ((np.fft.rfftfreq(len(t), 1 / RATE) > 3000) &
                            (np.fft.rfftfreq(len(t), 1 / RATE) < 6000)), len(t))
    for a, b in bursts:
        m = (t >= a) & (t < b)
        x[m] += .3 * scratch[m] / scratch.std()
    return x


def test_a_toggling_tone_is_not_the_pen():
    # Take 24 on the Pi: a loud narrow line near 3 kHz switched on and off
    # between strokes. Its energy sits in the pen band, but only in one
    # frequency, while paper scratch raises the whole band.
    bursts = [(.5, .9), (2.4, 2.9)]
    x = _desk(4., bursts, seed=3)
    t = np.arange(len(x)) / RATE
    tone = np.zeros(len(x))
    for a, b in ((1.1, 1.6), (1.9, 2.2), (3.1, 3.7)):
        m = (t >= a) & (t < b)
        tone[m] = .5 * np.sin(2 * np.pi * 3070 * t[m])
    times, level = sound_level(x + tone, RATE)
    on = pen_sound(level)
    for a, b in bursts:
        assert on[(times > a + .05) & (times < b - .05)].all()
    for a, b in ((1.1, 1.6), (1.9, 2.2), (3.1, 3.7)):
        assert not on[(times > a + .05) & (times < b - .05)].any()


def test_unfinished_header_still_reads(tmp_path):
    x = _desk(1., [])
    _wav(tmp_path/'a.wav', x, finished=False)
    samples, rate = read_wav(tmp_path/'a.wav')
    assert rate == RATE and len(samples) == len(x)


def test_scratches_are_heard_and_hum_is_not():
    bursts = [(.5, .9), (1.5, 2.6), (3., 3.08)]          # two strokes and a tap
    t, level = sound_level(_desk(4., bursts), RATE)
    on = pen_sound(level)
    truth = np.zeros(len(t), bool)
    for a, b in bursts:
        truth |= (t >= a) & (t < b)
    edge = np.zeros(len(t), bool)
    for a, b in bursts:
        edge |= (abs(t - a) < .03) | (abs(t - b) < .03)
    assert np.all(on[~edge] == truth[~edge])


def test_long_silence_and_the_edges_count_as_pen_up_short_ones_do_not():
    at = np.arange(0, 10, .01)
    on = ((at > 2) & (at < 3)) | ((at > 3.5) & (at < 4.5)) | ((at > 6) & (at < 7))
    sound = dict(t=at, on=on, info=dict(pen_heard=True))
    prior = contact_from_sound(np.array([1., 2.5, 3.25, 5.25, 8., 12.]), sound)
    # before first sound, writing, 0.5 s gap (no evidence), 1.5 s gap, after last sound, past the audio
    assert prior[0] < .1 and prior[1] > .8 and np.isnan(prior[2])
    assert prior[3] < .1 and prior[4] < .1 and np.isnan(prior[5])
    quiet = dict(sound, info=dict(pen_heard=False))
    assert np.isnan(contact_from_sound(np.array([1.]), quiet)).all()


def test_load_sound_puts_audio_on_the_session_clock(tmp_path):
    _wav(tmp_path/'audio.wav', _desk(3., [(1., 2.)]))
    meta = dict(audio=dict(status='ok', file='audio.wav', start_ns=500_000_000))
    (tmp_path/'metadata.json').write_text(json.dumps(meta))
    sound = load_sound(tmp_path)
    heard = sound['t'][sound['on']]
    assert abs(heard[0] - 1.5) < .03 and abs(heard[-1] - 2.5) < .03
    assert sound['info']['pen_heard']


def test_find_microphone_prefers_usb():
    listing = ('**** List of CAPTURE Hardware Devices ****\n'
               'card 0: sndrpihifiberry [snd_rpi_hifiberry], device 0: HiFi [HiFi]\n'
               'card 2: Device [USB PnP Sound Device], device 0: USB Audio [USB Audio]\n')
    assert find_microphone(listing) == 'plughw:2,0'
    assert find_microphone('') is None


FAKE_ARECORD = '''#!{python}
import signal, struct, sys, time
path = sys.argv[-1]
with open(path, 'wb') as out:
    out.write(b'RIFF' + struct.pack('<I', 36) + b'WAVEfmt ' +
              struct.pack('<IHHIIHH', 16, 1, 1, 16000, 32000, 2, 16) + b'data' + struct.pack('<I', 0))
    out.write(b'\\0\\0' * 8000)
    out.flush()
    signal.signal(signal.SIGINT, lambda *a: sys.exit(0))
    while True:
        time.sleep(.05)
'''


def test_recorder_times_the_file_from_its_end(tmp_path, monkeypatch):
    bin_dir = tmp_path/'bin'
    bin_dir.mkdir()
    fake = bin_dir/'arecord'
    fake.write_text(FAKE_ARECORD.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')
    take = tmp_path/'take'
    take.mkdir()
    origin = time.monotonic_ns()
    recorder = AudioRecorder(take, origin, 'plughw:9,0')
    assert recorder.info['status'] == 'recording'
    time.sleep(.6)
    info = recorder.stop()
    assert info['status'] == 'ok' and info['samples'] == 8000
    assert info['start_ns'] == info['stop_ns'] - 500_000_000


def test_no_arecord_means_no_audio(tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', str(tmp_path))
    assert AudioRecorder(tmp_path, 0, 'auto').stop()['status'] == 'no_arecord'
    assert AudioRecorder(tmp_path, 0, 'off').stop()['status'] == 'off'


def test_a_slow_silent_sweep_is_not_writing_when_the_pen_is_heard():
    """Too slow for the speed rule: without the microphone the line replays backwards."""
    mask = np.zeros((240, 320), np.uint8)
    cv2.polylines(mask, [np.int32([(60, 150), (280, 150)])], False, 1, 2)
    sweep = np.column_stack([np.linspace(300, 40, 160), np.full(160, 150.)])
    back = np.column_stack([np.linspace(40, 60, 8), np.full(8, 150.)])
    write = np.column_stack([np.linspace(60, 280, 180), np.full(180, 150.)])
    xy = np.r_[sweep, back, write]
    t = np.arange(len(xy)) / 125.
    rng = np.random.default_rng(2)
    measured = xy + rng.normal(0, 3, xy.shape)
    start = t[len(sweep) + len(back)]
    at = np.arange(0, t[-1] + .5, .01)
    # Slow writing is not always audible: every third 0.3 s is quiet.
    on = (at >= start) & (at <= t[-1]) & (((at - start) // .3) % 3 != 2)
    prior = contact_from_sound(t, dict(t=at, on=on, info=dict(pen_heard=True)))
    ys, xs = np.nonzero(mask)
    without, _, _ = trace(t, measured, mask > 0)
    with_mic, info, _ = trace(t, measured, mask > 0, sound=prior)
    assert np.corrcoef(xs, without[ys, xs])[0, 1] < 0          # the sweep wins without sound
    assert np.corrcoef(xs, with_mic[ys, xs])[0, 1] > .95, info
