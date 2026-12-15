"""Timestamped original video, manual contact labels, and optional synchronous IMU."""
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import threading
import time
import cv2
import numpy as np
from ..tracking.color_tip import ColorTipTracker, GreenLEDTracker


class VideoSession:
    def __init__(self, folder, fps=30., origin_ns=0):
        if not math.isfinite(fps) or not 1 <= fps <= 120:
            raise ValueError('Capture FPS must be between 1 and 120')
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.fps, self.writer, self.shape = fps, None, None
        self.count, self.last, self.photos = 0, None, 0
        self.closed = False
        self.meta = dict(schema_version=1, status='recording', started_utc=datetime.now(timezone.utc).isoformat(), monotonic_origin_ns=origin_ns,
                         nominal_video_fps=fps, frames=0, contact_source='manual',
                         timestamp_basis='host frame receipt relative to monotonic origin; not exposure time',
                         timing_file='frames.csv', warning='Use sidecar timing, not AVI nominal playback rate.')
        self.stream = (self.folder/'frames.csv').open('x', newline='', encoding='utf-8')
        self.csv = csv.writer(self.stream)
        self.csv.writerow(['frame','timestamp_ns','pen_down','segment_start'])
        self._metadata()

    def _metadata(self):
        (self.folder/'metadata.json').write_text(json.dumps(self.meta,indent=2),encoding='utf-8')

    def write(self, frame, timestamp_ns, pen_down, segment_start=False):
        if self.closed:
            raise ValueError('Recording is already closed')
        if timestamp_ns < 0 or (self.last is not None and timestamp_ns <= self.last) or pen_down not in (-1,0,1):
            raise ValueError('Frame timestamps must increase; contact must be -1, 0, or 1')
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype.name != 'uint8':
            raise ValueError('Expected an 8-bit BGR camera frame')
        if self.writer is None:
            self.shape = frame.shape
            height, width = frame.shape[:2]
            if width % 2 or height % 2:
                raise ValueError('MJPEG recording requires even frame dimensions')
            self.writer = cv2.VideoWriter(str(self.folder/'video.avi'),cv2.VideoWriter_fourcc(*'MJPG'),
                                          self.fps,(width,height))
            if not self.writer.isOpened():
                raise RuntimeError('MJPEG video encoder is unavailable')
            self.meta.update(width=width,height=height)
        elif frame.shape != self.shape:
            raise ValueError('Camera dimensions changed while recording')
        self.writer.write(frame)
        self.csv.writerow([self.count,int(timestamp_ns),pen_down,int(bool(segment_start))])
        self.count += 1
        self.last = timestamp_ns
        if self.count % 30 == 0:
            self.stream.flush()

    def save_reference(self, name, frames):
        """Save the aligned median of a short burst without overlays or MJPEG artifacts."""
        image = frames.image() if isinstance(frames, SteadyBurst) else aligned_median(frames)
        path = self.folder / (name+'.png')
        if not cv2.imwrite(str(path),image):
            raise OSError(f'Could not save {path}')
        self.meta[name] = path.name

    def save_photo(self, frame):
        if self.closed or self.shape is None or frame.shape != self.shape:
            raise ValueError('Photo must match the active video geometry')
        name = f'handwriting_{self.photos:03d}.png'
        if not cv2.imwrite(str(self.folder/name),frame):
            raise OSError('Could not save final photo')
        self.photos += 1
        self.meta['latest_photo'] = name
        self._metadata()
        return self.folder/name

    def close(self, status='completed', error=None):
        if self.closed:
            return
        self.closed = True
        if self.writer is not None:
            self.writer.release()
        self.stream.close()
        self.meta.update(status=status,frames=self.count,last_timestamp_ns=self.last)
        if error:
            self.meta['error'] = error
        self._metadata()


AF_MANUAL, AF_AUTO, AF_CONTINUOUS = 0, 1, 2   # libcamera AfMode values
MANUAL = 1                                     # libcamera ExposureTimeMode / AnalogueGainMode


def _frame_shift(reference, image):
    """Translation (dx, dy) in px that moves `image` onto `reference`, and its confidence."""
    blur = lambda g: cv2.GaussianBlur(np.float32(g), (0, 0), 1)
    (dx, dy), response = cv2.phaseCorrelate(blur(reference), blur(image))
    return np.array([dx, dy]), response


def aligned_median(frames):
    """Median of a burst after undoing small camera shake.

    A 1-2 px wide stroke survives a plain median only if every frame lines
    up; a tap on the screen moves the camera by a pixel or more, which turns
    thin lines into dashes. Frames that are blurred or cannot be matched are
    dropped.
    """
    frames = [np.asarray(f) for f in frames]
    reference = frames[-1]
    sharp = [cv2.Laplacian(np.float32(f), cv2.CV_32F).var() for f in frames]
    limit = 12 * reference.shape[1] / 640.
    kept = []
    for frame, sharpness in zip(frames, sharp):
        if frame is not reference and sharpness < .8 * max(sharp):
            continue
        shift, response = _frame_shift(reference, frame)
        if frame is not reference and (response < .3 or np.hypot(*shift) > limit):
            continue
        kept.append(cv2.warpAffine(frame, np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]]),
                                   frame.shape[1::-1], flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE))
    return np.median(kept, axis=0).round().astype(np.uint8)


class SteadyBurst:
    """Collect frames until the camera is still, for a sharp reference photo.

    Tapping the screen or pressing a key on it shakes the camera for a few
    frames. Collect until `need` consecutive frames each move less than
    MAX_STEP_PX from the one before, or `max_frames` have passed.
    """
    MAX_STEP_PX = 1.

    def __init__(self, need=5, max_frames=45, keep=12):
        self.need, self.max_frames, self.keep = need, max_frames, keep
        self.frames, self.count, self.run = [], 0, 0

    def add(self, gray):
        if self.frames:
            small = lambda g: cv2.resize(g, (320, round(320 * g.shape[0] / g.shape[1])),
                                         interpolation=cv2.INTER_AREA)
            shift, response = _frame_shift(small(self.frames[-1]), small(gray))
            step = 2 * np.hypot(*shift)                 # in 640 px wide units
            self.run = self.run + 1 if step < self.MAX_STEP_PX and response > .3 else 0
        self.frames = (self.frames + [gray])[-self.keep:]
        self.count += 1
        return self.done

    @property
    def steady(self):
        return self.run >= self.need

    @property
    def done(self):
        return self.steady or self.count >= self.max_frames

    def image(self):
        frames = self.frames[-(self.run + 1):] if self.steady else self.frames
        return aligned_median(frames)


class CameraStream:
    PAGE_LENS = (1.5, 6.)      # dioptres: the page is 17-65 cm away
    DEFAULT_LENS = 2.6         # about 38 cm, what successful scans found

    def __init__(self, backend, device, size, fps, focus='auto', focus_memory=None):
        self.backend, self.camera = backend, None
        self.settings = {}
        self.focus_memory = focus_memory
        try:
            if backend == 'picamera2':
                from picamera2 import Picamera2
                self.camera = Picamera2()
                # Picamera2 RGB888 produces BGR byte triples required by OpenCV.
                self.camera.configure(self.camera.create_video_configuration(
                    main={'size':tuple(size),'format':'RGB888'},controls={'FrameRate':fps}))
                self.camera.start()
                time.sleep(1)
                self.settings['focus'] = self.focus(focus)
            elif backend == 'opencv':
                self.camera = cv2.VideoCapture(device)
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH,size[0])
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT,size[1])
                self.camera.set(cv2.CAP_PROP_FPS,fps)
                if not self.camera.isOpened():
                    raise RuntimeError('Cannot open USB camera')
            else:
                raise ValueError('Unknown camera backend')
        except BaseException:
            self.close()
            raise

    def _has(self, name):
        try:
            return name in self.camera.camera_controls
        except Exception:
            return False

    def focus(self, mode='auto'):
        """Focus on the page: one autofocus scan that then holds, continuous, a fixed
        lens position in dioptres (1 / distance in metres), or off (driver default).

        The page is 20-40 cm away; the driver default lens position is set for far
        scenes, so without this the page can be out of focus."""
        mode = str(mode).lower()
        if self.backend != 'picamera2' or mode == 'off':
            return dict(mode='off')
        if not self._has('AfMode'):
            return dict(mode=mode, status='camera has no autofocus')
        try:
            if mode == 'continuous':
                self.camera.set_controls({'AfMode': AF_CONTINUOUS})
                return dict(mode=mode, status='ok')
            if mode == 'auto':
                self.camera.set_controls({'AfMode': AF_AUTO})
                cycle = getattr(self.camera, 'autofocus_cycle', None)
                if cycle is not None:
                    ok = bool(cycle())
                else:
                    # Older Picamera2: trigger a scan and wait for Focused (2) or Failed (3).
                    self.camera.set_controls({'AfTrigger': 0})
                    end, ok = time.monotonic() + 3., False
                    while time.monotonic() < end:
                        state = self.camera.capture_metadata().get('AfState')
                        if state in (2, 3):
                            ok = state == 2
                            break
                lens = self.camera.capture_metadata().get('LensPosition')
                low, high = self.PAGE_LENS
                if ok and lens is not None and low <= lens <= high:
                    self._remember_lens(float(lens))
                    return dict(mode=mode, status='ok', lens_position=float(lens))
                # Blank paper gives the scan nothing to lock on, and it can stop at
                # a lens position far from the page. The camera does not move, so
                # the last good position is still right.
                saved = self._saved_lens()
                fallback = saved if saved is not None else self.DEFAULT_LENS
                self.camera.set_controls({'AfMode': AF_MANUAL, 'LensPosition': fallback})
                return dict(mode=mode, status='scan failed, used '+('saved' if saved is not None else 'default')+' lens',
                            lens_position=fallback, scan_lens_position=None if lens is None else float(lens))
            position = float(mode)
            if not 0 <= position <= 32:
                raise ValueError('Lens position must be 0..32 dioptres')
            self.camera.set_controls({'AfMode': AF_MANUAL, 'LensPosition': position})
            return dict(mode='manual', status='ok', lens_position=position)
        except Exception as exc:
            print(f'Camera focus not set ({type(exc).__name__}) {exc}', flush=True)
            return dict(mode=mode, status='error', error=str(exc))

    def _saved_lens(self):
        try:
            lens = float(json.loads(Path(getattr(self, 'focus_memory', None)).read_text())['lens_position'])
        except (TypeError, OSError, ValueError, KeyError):
            return None
        low, high = self.PAGE_LENS
        return lens if low <= lens <= high else None

    def _remember_lens(self, lens):
        if getattr(self, 'focus_memory', None) is None:
            return
        try:
            Path(self.focus_memory).write_text(json.dumps(dict(lens_position=lens)))
        except OSError:
            pass

    def lock_exposure(self):
        """Freeze auto exposure and white balance at their current values.

        Auto exposure otherwise shifts paper brightness by more than the ink contrast
        while the hand moves in and out of view. Call with the page in view and no hand."""
        if self.backend != 'picamera2':
            return dict(status='not supported by this backend')
        try:
            meta = self.camera.capture_metadata()
            controls = {}
            if self._has('ExposureTimeMode'):        # libcamera 0.5 and later
                controls.update(ExposureTimeMode=MANUAL, AnalogueGainMode=MANUAL)
            else:
                controls['AeEnable'] = False
            controls.update(ExposureTime=int(meta['ExposureTime']), AnalogueGain=float(meta['AnalogueGain']))
            if self._has('AwbEnable') and meta.get('ColourGains'):
                controls.update(AwbEnable=False, ColourGains=tuple(float(g) for g in meta['ColourGains']))
            self.camera.set_controls(controls)
            time.sleep(.2)                              # a few frames for the controls to apply
            locked = dict(status='locked', exposure_us=controls['ExposureTime'],
                          analogue_gain=controls['AnalogueGain'])
            if 'ColourGains' in controls:
                locked['colour_gains'] = list(controls['ColourGains'])
            return locked
        except Exception as exc:
            print(f'Camera exposure not locked ({type(exc).__name__}) {exc}', flush=True)
            return dict(status='error', error=str(exc))

    def read(self):
        if self.backend == 'picamera2':
            return self.camera.capture_array('main')
        ok, frame = self.camera.read()
        if not ok:
            raise RuntimeError('Camera stopped delivering frames')
        return frame

    def close(self):
        if self.camera is not None:
            if self.backend == 'picamera2':
                self.camera.close()
            else:
                self.camera.release()


def preview_buttons(ready, allow_cal=False, allow_tip=False):
    """Actions of the bottom buttons, left to right."""
    return (['primary'] + (['cal'] if ready and allow_cal else [])
            + (['tip'] if ready and allow_tip else []) + ['cancel'])


def overlay(screen, frame, label, primary, hidden=False, allow_cal=False, allow_tip=False):
    """Fill the display with a center crop. Never draw into stored camera frames."""
    import pygame as pg
    width, height = screen.get_size()
    h, w = frame.shape[:2]
    scale = max(width/w, height/h)
    cw, ch = max(1, round(width/scale)), max(1, round(height/scale))
    x, y = (w-cw)//2, (h-ch)//2
    view = cv2.resize(frame[y:y+ch,x:x+cw], (width,height), interpolation=cv2.INTER_AREA)
    screen.blit(pg.image.frombuffer(cv2.cvtColor(view,cv2.COLOR_BGR2RGB).tobytes(),
                                    (width,height),'RGB'), (0,0))
    if not hidden:
        font = pg.font.Font(None, 22)
        text = font.render(label,True,'white')
        if text.get_width() > width-26:
            text = pg.transform.smoothscale(text,(width-26,text.get_height()))
        pg.draw.rect(screen,(19,31,45),(5,5,text.get_width()+16,26),border_radius=6)
        screen.blit(text,(13,11))
        names = dict(primary=primary, cal='CAL', tip='TIP', cancel='Cancel')
        colors = dict(primary=(0,105,83), cal=(40,78,150), tip=(150,96,20), cancel=(146,46,42))
        buttons = preview_buttons(True, allow_cal, allow_tip)
        step = width//len(buttons)
        for i,action in enumerate(buttons):
            rect = pg.Rect(6+i*step,height-50,step-12,44)
            pg.draw.rect(screen,colors[action],rect,border_radius=8)
            text = pg.font.Font(None,28).render(names[action],True,'white')
            if text.get_width() > rect.width-6:
                text = pg.transform.smoothscale(text,(rect.width-6,text.get_height()))
            screen.blit(text,text.get_rect(center=rect.center))
    pg.display.flip()


def guided_input(controls, size, ready, hidden, allow_cal=False, allow_tip=False):
    import pygame as pg
    events = controls.events(size) if controls else pg.event.get()
    action = None
    for event in events:
        if event.type == pg.QUIT:
            action = 'cancel'
        elif event.type == pg.KEYDOWN:
            pin = getattr(event,'pin',None)
            if pin == 23 or event.key in (pg.K_ESCAPE,pg.K_q):
                action = 'cancel'
            elif ready and allow_tip and (pin == 27 or event.key == pg.K_t):
                # The fourth key starts and ends a tip calibration; touch the view to hide.
                action = action or 'tip'
            elif pin == 27 or event.key == pg.K_h:
                hidden = not hidden
            elif ready and allow_cal and (pin == 22 or event.key == pg.K_c):
                action = action or 'cal'
            elif pin == (17 if ready else 22) or event.key in (pg.K_SPACE,pg.K_RETURN,pg.K_p):
                action = action or 'primary'
        elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            x,y = event.pos
            if hidden:
                hidden = False
            elif size[1]-50 <= y < size[1]-6:
                buttons = preview_buttons(ready, allow_cal, allow_tip)
                step = size[0]//len(buttons)
                i = min(x//step, len(buttons)-1)
                if i*step+6 <= x < (i+1)*step-6:
                    if buttons[i] == 'cancel':
                        action = 'cancel'
                    else:
                        action = action or buttons[i]
            elif y < size[1]-50:
                hidden = True
    return action, hidden


def led_preview(frame, observation):
    """Annotate a display copy only."""
    view = frame.copy()
    if observation['point'] is not None:
        point = tuple(round(v) for v in observation['point'])
        cv2.circle(view,point,15,(255,0,255),3)
    return view


class TipCapture:
    """Pivot calibration in the preview with one press of TIP.

    TIP, then make a dot, rock the pen and take it away: once the LED has been
    seen pivoting for a while and then stays gone with a still view, the page
    is photographed and the fit runs. A second TIP press finishes early.
    The clean page before is likewise taken only once the LED is gone and the
    view is steady, so the pen may still be in view when TIP is pressed.
    """
    CLEAR_FRAMES = 8
    AUTO_CLEAR_FRAMES = 12     # a longer quiet spell ends the pivot by itself
    MIN_PIVOT_S, MIN_PIVOT_LED = 2., 30
    STEADY_GRAY = 2.5
    TIMEOUT_S = 30.

    def __init__(self, root, address=0x6A, reader=None):
        self.root, self.address = Path(root), address
        self.reader = reader
        self.phase = None          # None, 'clear_before', 'rocking' or 'clear_after'
        self.message = None
        self.result = None

    @property
    def active(self):
        return self.phase is not None

    def press(self, frame=None):
        if self.phase is None:
            self.t0 = time.monotonic_ns()
            self.before, self.after, self.led, self.imu = [], [], [], []
            self.error, self.message, self.result, self.read_errors = None, None, None, 0
            self.stop = threading.Event()
            self.worker = threading.Thread(target=self._read_imu, daemon=True)
            self.worker.start()
            self._wait_clear('clear_before')
        elif self.phase == 'rocking':
            self._wait_clear('clear_after')     # optional: finish now

    def _wait_clear(self, phase):
        self.phase = phase
        self.recent, self.previous, self.waiting_since = [], None, time.monotonic()

    def _open(self):
        if self.reader is not None:
            return self.reader()
        from .record_imu import ISM330Reader
        return ISM330Reader(self.address)

    def _read_imu(self):
        """Read the IMU until stopped. Rocking flexes the cable, so a failed read is
        skipped and the sensor reopened after a run of failures. The IMU only adds
        the tilt check: without it the fit falls back to a constant offset."""
        reader, failures, reopened = None, 0, 0
        while not self.stop.is_set():
            try:
                if reader is None:
                    reader = self._open()
                values = reader.read()
                self.imu.append((time.monotonic_ns()-self.t0, *values))
                failures = 0
            except Exception as exc:
                failures += 1
                self.read_errors = getattr(self, 'read_errors', 0) + 1
                self.error = f'{type(exc).__name__}: {exc}'
                if reader is None:
                    reopened += 1      # opening the sensor itself failed
                elif failures >= 5:
                    try:
                        reader.close()
                    except Exception:
                        pass
                    reader, failures = None, 0
                    reopened += 1
                if reopened > 3:
                    print(f'TIP: IMU unavailable ({self.error}); fitting without tilt', flush=True)
                    break
                self.stop.wait(.05)
                continue
            self.stop.wait(.008)
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass

    def frame(self, frame, point):
        """Feed every preview frame and the LED point seen in it."""
        if self.phase is None:
            return
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (80,60), interpolation=cv2.INTER_AREA).astype(np.float32)
        steady = self.previous is not None and np.abs(small-self.previous).mean() < self.STEADY_GRAY
        self.previous = small
        # A clear frame: no LED and nothing moving. Keep only an unbroken run.
        self.recent = self.recent+[gray] if point is None and steady else []
        if self.phase == 'rocking':
            self.led.append((time.monotonic_ns()-self.t0, point))
            seen = sum(p is not None for _, p in self.led)
            if (len(self.recent) >= self.AUTO_CLEAR_FRAMES and seen >= self.MIN_PIVOT_LED
                    and time.monotonic()-self.rocking_since >= self.MIN_PIVOT_S):
                self.after = self.recent[-3:]
                self._finish()
            return
        if len(self.recent) >= self.CLEAR_FRAMES:
            if self.phase == 'clear_before':
                self.before = self.recent[-5:]
                self.rocking_since = time.monotonic()
                self.recent, self.led = [], []
                self.phase = 'rocking'
            else:
                self.after = self.recent[-3:]
                self._finish()
        elif time.monotonic()-self.waiting_since > self.TIMEOUT_S:
            self.cancel()
            self.message = 'TIP failed | View never cleared'

    def label(self):
        if self.phase == 'clear_before':
            return 'TIP | Pen out of view first'
        if self.phase == 'rocking':
            return f'TIP {time.monotonic()-self.rocking_since:.0f}s | Dot, rock, take pen away'
        if self.phase == 'clear_after':
            return 'TIP | Move hand and pen out of view'
        return self.message

    def cancel(self):
        if self.phase is not None:
            self.stop.set()
            self.worker.join(timeout=2)
            self.phase = None

    def _finish(self):
        from .. import tip_calibration
        self.stop.set()
        self.worker.join(timeout=2)
        self.phase = None
        try:
            if self.error:
                print(f'TIP: {getattr(self, "read_errors", 0)} IMU read errors, last {self.error}', flush=True)
            folder = self.root/time.strftime('tipcal_%Y%m%d_%H%M%S')
            tip_calibration.write_take(folder, self.before, self.after, self.led, self.imu)
            self.result = tip_calibration.calibrate_session(folder)
            tip_calibration.save(self.result, self.root/tip_calibration.FILE)
            dx, dy = self.result['offset_px']
            self.message = f'TIP OK | tip {dx:+.0f},{dy:+.0f} px from LED'
            if self.result.get('rocking_deg') is None:
                self.message += ' (no IMU)'
            print(tip_calibration.summary(self.result), flush=True)
            print(f'Saved {self.root/tip_calibration.FILE}', flush=True)
        except (ValueError, OSError) as exc:
            print(f'Tip calibration failed: {exc}', flush=True)
            self.message = 'TIP failed | ' + str(exc).split(':')[0]


def record_video(folder, backend='picamera2', device=0, size=(640,480), fps=30.,
                 with_imu=False, address=0x6A, session_id='video_round_01',
                 display_size=(640,480), tracker=None, guided=False, fullscreen=False, controls=None,
                 cal_state=None, green_led=False, filter_preset='current', complementary=True,
                 focus='auto', exposure='lock', write_hint='Write now', mic='off'):
    import pygame
    from .record_imu import ISM330Reader, record_session
    if Path(folder).exists():
        raise FileExistsError(f'Video session already exists: {folder}')
    if (not math.isfinite(fps) or not 1 <= fps <= 120 or min(size) < 16 or
            any(v % 2 for v in size) or min(display_size) < 240):
        raise ValueError('Use even camera dimensions >=16, display >=240, and FPS 1..120')
    camera = sensor = session = worker = audio = None
    stop = threading.Event()
    imu_result = {}
    cal_state = {} if cal_state is None else cal_state
    cal_worker = None
    led = GreenLEDTracker() if green_led and guided else None
    tip = TipCapture(Path(folder).parent, address) if led and with_imu else None
    led_stream = None
    tracker = tracker or ColorTipTracker()

    def collect_bias():
        from ..imu_processing import calibrate
        try:
            reader = ISM330Reader(address)
            try:
                # Discard startup readings and vibration from pressing the button.
                until = time.monotonic()+.4
                while time.monotonic() < until:
                    reader.read()
                    if stop.wait(.01):
                        return
                samples = []
                start = time.monotonic()
                while time.monotonic()-start < 2.:
                    samples.append(reader.read())
                    if stop.wait(.01):
                        return
                cal_state['bias'] = calibrate(samples)
                print(f"CAL OK {cal_state['bias']}", flush=True)
            finally:
                reader.close()
        except Exception as exc:
            print(f'CAL failed ({type(exc).__name__}) {exc}',flush=True)
            if isinstance(exc,ImportError):
                reason = f"CAL missing {exc.name or 'driver'}"
            elif isinstance(exc,(OSError,RuntimeError)):
                reason = 'CAL I2C read failed'
            elif str(exc).startswith('CAL'):
                reason = str(exc).split(' (')[0]
            elif 'identity' in str(exc):
                reason = 'CAL wrong chip ID'
            else:
                reason = 'CAL error | See terminal'
            cal_state['error'] = reason + (' | Old CAL' if 'bias' in cal_state else '')

    try:
        pygame.init()
        screen = pygame.display.set_mode(display_size, pygame.FULLSCREEN if fullscreen else 0)
        display_size = screen.get_size()
        pygame.display.set_caption('Video Tip Capture')
        font = pygame.font.Font(None,18)
        camera = CameraStream(backend,device,size,fps,focus,Path(folder).parent/'camera_focus.json')
        hidden = False
        if guided:
            pygame.mouse.set_visible(False)
            clock = pygame.time.Clock()
            while True:
                preview = camera.read()
                busy = cal_worker is not None and cal_worker.is_alive()
                label = 'Ready | Preview only'
                if busy:
                    label = f'CAL | Keep still {max(0.,cal_end-time.monotonic()):.1f}s'
                elif 'error' in cal_state:
                    label = cal_state['error']
                elif 'bias' in cal_state:
                    label = 'CAL OK | Grip pen, then Start'
                elif with_imu:
                    label = 'Ready | Rest pen on table for CAL'
                if led:
                    raw = preview
                    observation = led.detect(preview)
                    preview = led_preview(preview,observation)
                    if not busy and 'error' not in cal_state:
                        label = ('CAL OK | ' if 'bias' in cal_state else 'Ready | ') + 'LED ' + observation['status']
                    if tip:
                        tip.frame(raw, observation['point'])
                        label = tip.label() or label
                        busy = busy or tip.active
                overlay(screen,preview,label,'Wait' if busy else 'Start',hidden,with_imu,tip is not None)
                action, hidden = guided_input(controls,display_size,True,hidden,with_imu,tip is not None)
                if action == 'cancel':
                    if tip:
                        tip.cancel()
                    return dict(status='cancelled')
                if action == 'tip' and not (cal_worker is not None and cal_worker.is_alive()):
                    hidden = False
                    tip.press(raw)
                if not busy and action == 'cal':
                    hidden = False
                    cal_state.pop('error', None)
                    cal_end = time.monotonic()+2.4
                    cal_worker = threading.Thread(target=collect_bias,daemon=True)
                    cal_worker.start()
                if not busy and action == 'primary':
                    hidden = False
                    break
                clock.tick(fps)
        if with_imu:
            try:
                sensor = ISM330Reader(address)
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                if not guided:
                    raise
                imu_result.update(status='error', error=str(exc))
                print(f'IMU unavailable, continuing with video only: {exc}', flush=True)
        camera_settings = dict(getattr(camera,'settings',{}))
        if exposure == 'lock' and hasattr(camera,'lock_exposure'):
            # Start is pressed with the page in view and hands out of it.
            camera_settings['exposure'] = camera.lock_exposure()
        else:
            camera_settings['exposure'] = dict(status='auto')
        origin = time.monotonic_ns()
        session = VideoSession(folder,fps,origin)
        session.meta.update(camera_backend=backend,session_id=session_id,imu_enabled=with_imu,
                            camera_settings=camera_settings)
        if led:
            led_stream = (Path(folder)/'led.csv').open('x',newline='')
            led_csv = csv.writer(led_stream)
            led_csv.writerow(['timestamp_ns','x_px','y_px','status'])
            session.meta['direction_marker'] = 'green_led'
            session.meta['led_tracker'] = 'halo_v2'
        session._metadata()
        if mic not in (None, 'off'):
            from .record_audio import AudioRecorder
            audio = AudioRecorder(folder, origin, mic)
            if audio.info['status'] != 'recording':
                print(f"Microphone not recording: {audio.info['status']}", flush=True)
        if sensor is not None:
            def reopen():
                nonlocal sensor
                try:
                    sensor.close()
                except Exception:
                    pass
                sensor = ISM330Reader(address)
                return sensor.read

            def record_sensor():
                try:
                    imu_result.update(record_session(sensor.read,Path(folder)/'imu',stop=stop.is_set,
                                                     origin_ns=origin,session_id=session_id,
                                                     hold_required=guided,calibration=cal_state.get('bias'),
                                                     on_hold=imu_result.update,filter_preset=filter_preset,
                                                     complementary=complementary,reopen=reopen))
                except Exception as exc:
                    imu_result.update(status='error',error=str(exc))
                finally:
                    sensor.close()
            worker = threading.Thread(target=record_sensor,daemon=True)
            worker.start()
        pen_down, status = -1, 'Space: contact | P: photo | Esc: stop'
        clock = pygame.time.Clock()
        finish_at = None
        before, after = [], None
        running = True
        while running:
            frame = camera.read()
            stamp = time.monotonic_ns()-origin
            width,height = display_size
            buttons = [pygame.Rect(i*width//3+2,height-34,width//3-4,32) for i in range(3)]
            photo_requested = False
            segment_start = False
            if guided:
                action, hidden = guided_input(controls, display_size, False, hidden)
                photo_requested = action == 'primary'
                running = action != 'cancel'
            for event in ([] if guided else pygame.event.get()):
                action = None
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE,pygame.K_q): running=False
                    elif event.key == pygame.K_SPACE: action=0
                    elif event.key == pygame.K_p: action=1
                    elif event.key == pygame.K_u:
                        pen_down=-1
                        segment_start=True
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    action=next((i for i,rect in enumerate(buttons) if rect.collidepoint(event.pos)),None)
                if action == 0:
                    pen_down=0 if pen_down == 1 else 1
                    segment_start=True
                elif action == 1: photo_requested=True
                elif action == 2: running=False
            session.write(frame,stamp,pen_down,segment_start)
            if guided and session.count <= 5:
                before.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            holding = (guided and sensor is not None and not imu_result.get('status')
                       and 'hold_status' not in imu_result and stamp < 1_500_000_000)
            if guided and photo_requested and finish_at is None and not holding:
                if session.count < 8:
                    status = 'Wait for clean paper, then write'
                else:
                    # Last ink may have been hidden until the Finish frame, and
                    # the tap shakes the camera: wait until the view is still.
                    finish_at = session.count
                    after = SteadyBurst()
            if guided and finish_at is not None and session.count > finish_at:
                after.add(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            if guided and running and after is not None and after.done:
                session.save_reference('page_before',before)
                session.save_reference('page_after',after)
                session.save_photo(frame)
                running = False
            elif not guided and photo_requested:
                if pen_down != 0:
                    status='Set contact UP and remove pen first'
                else:
                    path=session.save_photo(frame)
                    status=f'Saved {path.name}'
            if guided:
                label = 'Hold still...' if finish_at else ('REC | Hands out' if session.count < 8
                                                          else f'REC {stamp/1e9:.1f}s | {write_hint}')
                if holding:
                    label = f'Hold still {max(0.,1.-stamp/1e9):.1f}s | Hands out'
                    hidden = False
                elif imu_result.get('status') in ('error','sensor_error'):
                    label += ' | IMU off'
                elif imu_result.get('hold_status','ok') != 'ok' and not finish_at:
                    label = f'Hold failed | {write_hint} (video)'
                if led:
                    observation = led.detect(frame)
                    led_csv.writerow([stamp,*(observation['point'] or ('','')),observation['status']])
                    frame = led_preview(frame,observation)
                    if not holding and not finish_at:
                        label += ' | LED ' + observation['status']
                overlay(screen,frame,label,'Finish' if session.count >= 8 and not holding else 'Wait',hidden)
                clock.tick(fps)
                continue
            observation = tracker.detect(frame)
            preview=frame.copy()
            if observation['point']:
                point=tuple(round(v) for v in observation['point'])
                cv2.circle(preview,point,8,(0,0,255),2)
            rgb=cv2.cvtColor(preview,cv2.COLOR_BGR2RGB)
            surface=pygame.image.frombuffer(rgb.tobytes(),(rgb.shape[1],rgb.shape[0]),'RGB')
            scale=min(width/rgb.shape[1],(height-70)/rgb.shape[0])
            surface=pygame.transform.smoothscale(surface,(int(rgb.shape[1]*scale),int(rgb.shape[0]*scale)))
            screen.fill((22,28,38))
            screen.blit(surface,((width-surface.get_width())//2,32))
            state={-1:'UNKNOWN',0:'UP',1:'DOWN'}[pen_down]
            label=f'{state} | {observation["status"]} | {session.count} frames'
            if imu_result.get('status') in ('error','sensor_error'):
                label='IMU ERROR - video continues; see metadata'
            screen.blit(font.render(label,True,'white'),(4,2))
            screen.blit(font.render(status,True,'white'),(4,17))
            labels = [state,'Photo','Stop']
            for rect,text in zip(buttons,labels):
                if not text:
                    continue
                pygame.draw.rect(screen,(45,85,105),rect,border_radius=3)
                rendered=font.render(text,True,'white')
                screen.blit(rendered,rendered.get_rect(center=rect.center))
            pygame.display.flip()
            clock.tick(fps)
    except BaseException as exc:
        if session:
            session.close('stopped' if isinstance(exc,KeyboardInterrupt) else 'error',str(exc))
        raise
    finally:
        stop.set()
        if audio is not None and session:
            session.meta['audio'] = audio.stop()
        if led_stream:
            led_stream.close()
        if cal_worker:
            cal_worker.join(timeout=3)
        if worker:
            worker.join(timeout=3)
        elif sensor:
            sensor.close()
        if camera:
            camera.close()
        if session:
            session.meta['imu_status'] = ('worker_still_stopping' if worker and worker.is_alive()
                                          else imu_result.get('status','disabled'))
            if imu_result.get('error'):
                session.meta['imu_error']=imu_result['error']
            session.close('cancelled' if guided and not session.photos else 'completed')
            session._metadata()
        pygame.quit()
    if session.count >= 2:
        from ..session import analyze, save_report
        report, _ = analyze(session.folder, session.folder)
        save_report(session.folder/'quality.json', report)
    return session.meta
