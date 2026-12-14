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
        """Save the median of a short burst without overlays or MJPEG artifacts."""
        image = np.median(frames,axis=0).astype(np.uint8)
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


class CameraStream:
    def __init__(self, backend, device, size, fps):
        self.backend, self.camera = backend, None
        try:
            if backend == 'picamera2':
                from picamera2 import Picamera2
                self.camera = Picamera2()
                # Picamera2 RGB888 produces BGR byte triples required by OpenCV.
                self.camera.configure(self.camera.create_video_configuration(
                    main={'size':tuple(size),'format':'RGB888'},controls={'FrameRate':fps}))
                self.camera.start()
                time.sleep(1)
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


def overlay(screen, frame, label, primary, hidden=False, allow_cal=False):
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
        buttons = [(primary,(0,105,83)),('Cancel',(146,46,42))]
        if allow_cal:
            buttons.insert(1,('CAL',(40,78,150)))
        step = width//len(buttons)
        for i,(name,color) in enumerate(buttons):
            rect = pg.Rect(6+i*step,height-50,step-12,44)
            pg.draw.rect(screen,color,rect,border_radius=8)
            text = pg.font.Font(None,28).render(name,True,'white')
            screen.blit(text,text.get_rect(center=rect.center))
    pg.display.flip()


def guided_input(controls, size, ready, hidden, allow_cal=False):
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
                step = size[0]//(3 if ready and allow_cal else 2)
                if 6 <= x < step-6:
                    action = action or 'primary'
                elif ready and allow_cal and step+6 <= x < step*2-6:
                    action = action or 'cal'
                elif size[0]-step+6 <= x < size[0]-6:
                    action = 'cancel'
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


def record_video(folder, backend='picamera2', device=0, size=(640,480), fps=30.,
                 with_imu=False, address=0x6A, session_id='video_round_01',
                 display_size=(640,480), tracker=None, guided=False, fullscreen=False, controls=None,
                 cal_state=None, green_led=False, filter_preset='current', complementary=True):
    import pygame
    from .record_imu import ISM330Reader, record_session
    if Path(folder).exists():
        raise FileExistsError(f'Video session already exists: {folder}')
    if (not math.isfinite(fps) or not 1 <= fps <= 120 or min(size) < 16 or
            any(v % 2 for v in size) or min(display_size) < 240):
        raise ValueError('Use even camera dimensions >=16, display >=240, and FPS 1..120')
    camera = sensor = session = worker = None
    stop = threading.Event()
    imu_result = {}
    cal_state = {} if cal_state is None else cal_state
    cal_worker = None
    led = GreenLEDTracker() if green_led and guided else None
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
        camera = CameraStream(backend,device,size,fps)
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
                    observation = led.detect(preview)
                    preview = led_preview(preview,observation)
                    if not busy and 'error' not in cal_state:
                        label = ('CAL OK | ' if 'bias' in cal_state else 'Ready | ') + 'LED ' + observation['status']
                overlay(screen,preview,label,'Wait' if busy else 'Start',hidden,with_imu)
                action, hidden = guided_input(controls,display_size,True,hidden,with_imu)
                if action == 'cancel':
                    return dict(status='cancelled')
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
        origin = time.monotonic_ns()
        session = VideoSession(folder,fps,origin)
        session.meta.update(camera_backend=backend,session_id=session_id,imu_enabled=with_imu)
        if led:
            led_stream = (Path(folder)/'led.csv').open('x',newline='')
            led_csv = csv.writer(led_stream)
            led_csv.writerow(['timestamp_ns','x_px','y_px','status'])
            session.meta['direction_marker'] = 'green_led'
            session.meta['led_tracker'] = 'halo_v2'
        session._metadata()
        if sensor is not None:
            def record_sensor():
                try:
                    imu_result.update(record_session(sensor.read,Path(folder)/'imu',stop=stop.is_set,
                                                     origin_ns=origin,session_id=session_id,
                                                     hold_required=guided,calibration=cal_state.get('bias'),
                                                     on_hold=imu_result.update,filter_preset=filter_preset,
                                                     complementary=complementary))
                except Exception as exc:
                    imu_result.update(status='error',error=str(exc))
                finally:
                    sensor.close()
            worker = threading.Thread(target=record_sensor,daemon=True)
            worker.start()
        pen_down, status = -1, 'Space: contact | P: photo | Esc: stop'
        clock = pygame.time.Clock()
        finish_at = None
        before, after = [], []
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
                    # Last ink may have been hidden until the Finish frame.
                    finish_at = session.count + 2
            if guided and finish_at is not None:
                after.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            if guided and running and finish_at == session.count:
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
                                                          else f'REC {stamp/1e9:.1f}s | Write now')
                if holding:
                    label = f'Hold still {max(0.,1.-stamp/1e9):.1f}s | Hands out'
                    hidden = False
                elif imu_result.get('status') in ('error','sensor_error'):
                    label += ' | IMU off'
                elif imu_result.get('hold_status','ok') != 'ok' and not finish_at:
                    label = 'Hold failed | Write now (video)'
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
