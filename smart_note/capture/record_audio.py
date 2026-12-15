"""Record a USB microphone during a take, on the clock of the video and the IMU.

Pen on paper is loud for a microphone on the desk (30-48 dB over the room in
2.5-8 kHz), so the sound tells when the pen touches the paper. arecord
(alsa-utils) records in a child process, so the camera loop is not slowed down.

Timing: arecord opens the device some time after it is started, so the start
of the file is taken from its end instead. The file stops when arecord is
interrupted, and with 10 ms periods the last sample is at most a period or two
before that moment: start = stop - samples / rate, good to about 20 ms.
"""
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

RATE = 16000  # the pen sound sits in 2.5-8 kHz


def find_microphone(listing=None):
    """ALSA device of the first capture card, a USB one if there is one ('plughw:CARD,DEV')."""
    if listing is None:
        try:
            listing = subprocess.run(['arecord', '-l'], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    cards = re.findall(r'^card (\d+): .*?\[(.*?)\], device (\d+):', listing, re.M)
    if not cards:
        return None
    usb = [card for card in cards if 'usb' in card[1].lower()]
    card, _, device = (usb or cards)[0]
    return f'plughw:{card},{device}'


def wav_frames(path):
    """Number of 16-bit mono samples in a WAV file, tolerating a header left unfinished."""
    from ..audio_contact import read_wav
    try:
        samples, rate = read_wav(path)
    except (OSError, ValueError):
        return 0, None
    return len(samples), rate


class AudioRecorder:
    """Start with the take, stop with it; `stop()` returns what goes into metadata.json."""

    def __init__(self, folder, origin_ns, device='auto', rate=RATE):
        self.path = Path(folder)/'audio.wav'
        self.origin, self.rate, self.proc, self.log = origin_ns, rate, None, None
        self.info = dict(file=self.path.name, status='off')
        if device in (None, 'off'):
            return
        if shutil.which('arecord') is None:
            self.info['status'] = 'no_arecord'
            return
        device = find_microphone() if device == 'auto' else device
        if device is None:
            self.info['status'] = 'no_microphone'
            return
        command = ['arecord', '-q', '-D', device, '-f', 'S16_LE', '-r', str(rate), '-c', '1',
                   '-t', 'wav', '--buffer-time=100000', '--period-time=10000', str(self.path)]
        self.info.update(device=device, launch_ns=time.monotonic_ns() - origin_ns)
        try:
            self.log = (Path(folder)/'audio.log').open('w')
            self.proc = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=self.log)
        except OSError as exc:
            self.info.update(status='error', error=str(exc))
            return
        self.info['status'] = 'recording'

    @property
    def failed(self):
        """arecord quit by itself (device busy or missing)."""
        return self.proc is not None and self.proc.poll() is not None

    def stop(self):
        if self.proc is None:
            return self.info
        stop_ns = time.monotonic_ns() - self.origin
        early = self.proc.poll() is not None
        if not early:
            self.proc.send_signal(signal.SIGINT)   # arecord finishes the WAV header
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.log:
            self.log.close()
        samples, rate = wav_frames(self.path)
        if not samples or early:
            text = (self.path.parent/'audio.log').read_text(errors='replace').strip()[-300:]
            self.info.update(status='error', error=text or 'arecord stopped early',
                             samples=samples)
            return self.info
        start_ns = stop_ns - round(samples * 1e9 / rate)
        self.info.update(status='ok', rate=rate, samples=samples, stop_ns=stop_ns, start_ns=start_ns,
                         timestamp_basis='start = stop - samples / rate; about 20 ms')
        return self.info
