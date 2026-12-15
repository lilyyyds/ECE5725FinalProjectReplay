"""Pen-on-paper sound from the microphone, as evidence that the pen touches the paper.

Two test recordings with a USB microphone on the desk (December 2026):
writing is 30-48 dB over the room noise in 2.5-8 kHz, one burst per stroke
(0.1-2 s); holding the pen still is silent; a tap is a short burst (< 0.13 s).
Silence does not prove the pen is up: slow writing made sound only 45% of
the time, in bursts with silences of up to 0.74 s. So sound counts as
evidence of contact, and silence only when it is too long for writing or
comes before the first or after the last sound (bringing the pen in and
taking it away), and only in a take where the pen was clearly heard.
Speech reaches the same band (s, sh, x): do not talk while recording.
"""
import json
from pathlib import Path

import numpy as np

BAND_HZ = (2500., 7500.)
FRAME_S, HOP_S = .02, .01
ON_DB, OFF_DB = 10., 6.        # over the room noise of the take; hysteresis
GAP_S = .04                    # shorter silences inside a stroke are closed
HEARD_DB = 20.                 # the pen counts as heard when bursts reach this
LONG_SILENCE_S = .9            # writing was never quiet longer than 0.74 s
EDGE_S = .2                    # a first stroke may start quietly


def read_wav(path):
    """Mono float samples and rate from a 16-bit PCM WAV, also one whose header
    arecord could not finish (data length 0 or too long)."""
    data = Path(path).read_bytes()
    if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError(f'Not a WAV file: {path}')
    pos, fmt = 12, None
    while pos + 8 <= len(data):
        kind, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], 'little')
        body = pos + 8
        if kind == b'fmt ':
            tag, channels, rate = (int.from_bytes(data[body:body + 2], 'little'),
                                   int.from_bytes(data[body + 2:body + 4], 'little'),
                                   int.from_bytes(data[body + 4:body + 8], 'little'))
            bits = int.from_bytes(data[body + 14:body + 16], 'little')
            fmt = (tag, channels, rate, bits)
        elif kind == b'data':
            if fmt is None:
                raise ValueError('WAV data before format')
            tag, channels, rate, bits = fmt
            if tag not in (1, 0xFFFE) or bits != 16:
                raise ValueError('Only 16-bit PCM WAV is supported')
            if size == 0 or body + size > len(data):
                size = len(data) - body
            size -= size % (2 * channels)
            samples = np.frombuffer(data[body:body + size], '<i2').astype(np.float32) / 32768.
            return samples.reshape(-1, channels).mean(axis=1), rate
        pos = body + size + (size & 1)
    raise ValueError('WAV file has no data')


def sound_level(samples, rate):
    """Pen-band level in dB over the room noise of this take, every 10 ms.

    Each frequency is compared with its own quiet level, and the frame takes
    the median over the band: the pen is broadband and lifts most of it, while
    electrical interference on the Pi (a line near 3 kHz that comes and goes,
    take 24) lifts only a few frequencies and would otherwise fill the gaps
    between strokes.
    """
    n, hop = int(round(FRAME_S * rate)), int(round(HOP_S * rate))
    if len(samples) < n + hop:
        raise ValueError('Audio too short')
    frames = np.lib.stride_tricks.sliding_window_view(samples, n)[::hop] * np.hanning(n)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    f = np.fft.rfftfreq(n, 1 / rate)
    band = (f >= BAND_HZ[0]) & (f < min(BAND_HZ[1], .45 * rate))
    # The quiet fifth of the take is the room: hum, fans, the microphone itself.
    # (Not the median: the pen may be heard for more than half of a take.)
    floor = np.maximum(np.percentile(power[:, band], 20, axis=0), 1e-20)
    level = np.median(10 * np.log10(power[:, band] / floor + 1e-12), axis=1)
    t = (np.arange(len(level)) * hop + n / 2) / rate
    return t, level


def pen_sound(level):
    """True where the pen is heard on the paper (hysteresis, short gaps closed)."""
    on = np.zeros(len(level), bool)
    state = False
    for k, value in enumerate(level):
        state = value > (OFF_DB if state else ON_DB)
        on[k] = state
    gap = int(round(GAP_S / HOP_S))
    change = np.flatnonzero(np.diff(on.astype(np.int8)))
    falls, rises = change[on[change]] + 1, change[~on[change]] + 1
    for fall in falls:
        rise = rises[np.searchsorted(rises, fall):][:1]
        if len(rise) and rise[0] - fall <= gap:
            on[fall:rise[0]] = True
    return on


def load_sound(folder):
    """Sound evidence on the session clock, or None when the take has no usable audio."""
    folder = Path(folder)
    meta = json.loads((folder/'metadata.json').read_text())
    audio = meta.get('audio') or {}
    path = folder/audio.get('file', 'audio.wav')
    if audio.get('status') != 'ok' or not path.exists():
        return None
    samples, rate = read_wav(path)
    t, level = sound_level(samples, rate)
    t = t + audio['start_ns'] / 1e9
    on = pen_sound(level)
    peak = float(np.percentile(level, 99.5))
    info = dict(device=audio.get('device'), duration_s=float(len(samples) / rate),
                start_s=float(audio['start_ns'] / 1e9), sounding_fraction=float(on.mean()),
                peak_db=peak, pen_heard=bool(peak >= HEARD_DB and on.mean() >= .02))
    return dict(t=t, level=level, on=on, info=info)


def contact_from_sound(t, sound, near_s=.03, heard=.85, silent=.05):
    """Contact prior at times `t` (NaN = no evidence).

    `heard` where the pen sounds within `near_s`. `silent` only where silence
    is long enough to rule out writing: before the pen is first heard and
    after it is last heard (approaching and leaving the page), and inside a
    silence longer than LONG_SILENCE_S. Shorter silences say nothing, since
    slow strokes are often quiet. Silence counts only in a take where the
    pen was clearly heard.
    """
    t = np.asarray(t, float)
    at, on = sound['t'], sound['on']
    count = np.r_[0, np.cumsum(on)]

    def sounding(width):
        a = np.searchsorted(at, t - width)
        b = np.searchsorted(at, t + width, side='right')
        return count[b] - count[a] > 0

    prior = np.full(len(t), np.nan)
    inside = (t >= at[0]) & (t <= at[-1])
    if sound['info']['pen_heard'] and on.any():
        first, last = at[on][[0, -1]]
        outside = (t < first - EDGE_S) | (t > last + EDGE_S)
        prior[inside & (outside | ~sounding(LONG_SILENCE_S / 2))] = silent
    prior[inside & sounding(near_s)] = heard
    return prior
