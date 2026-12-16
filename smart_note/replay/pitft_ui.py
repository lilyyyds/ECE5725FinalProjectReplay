"""Touch-friendly desktop/Pi UI; blocking hardware jobs run outside the UI loop."""
from pathlib import Path
from queue import Queue, Empty
import threading
import json
from uuid import uuid4
import cv2
import numpy as np


def focus_view(engine, frame, paper=False):
    """Display-only crop and contrast boost. Keep exported ink unchanged."""
    x,y,w,h = cv2.boundingRect(engine.mask.astype(np.uint8))
    if paper:
        from .paper import ink_density
        if not hasattr(engine, '_paper_ink'):
            density = ink_density(engine.image, engine.mask)
            engine._paper_ink = (255-density[:,:,None]*np.array([208,222,230])).astype(np.uint8)
        visible = engine.mask & (engine.reveal_times<=engine.position)
        frame[visible] = engine._paper_ink[visible]
        if hasattr(engine,'return_times'):
            light = visible & (engine.return_times>engine.position) & (engine.first_share<1)
            frame[light] = 255-(255-frame[light])*engine.first_share[light,None]
    pad = max(8, round(max(w,h)*.12))
    view = frame[max(0,y-pad):y+h+pad,max(0,x-pad):x+w+pad]
    return view if paper else np.clip(255 - (255-view.astype(np.int16))*3,0,255).astype(np.uint8)


REPLAY_MODES = ('traced', 'observed', 'fused', 'image', 'video', 'estimated')
# Studio's default menu: Fused, the page, its text and the IMU-alone path.
# Traced and Observed (which need the background video pass) and the earlier
# methods (image, video, estimated) are listed only with --all-modes.
DEMO_MODES = ('fused', 'photo', 'ocr', 'imu')
# Short names for the mode button, which shows the current choice.
MENU_SHORT = dict(traced='Traced', observed='Observed', fused='Fused', photo='Photo', ocr='Text',
                  image='Image', video='Video', estimated='Estimated', imu='IMU only')


def video_note(video, now=None):
    """Menu detail for Observed while the background video pass is not done."""
    import time
    if not video or video.get('state') == 'done':
        return None
    if video.get('state') == 'running':
        seconds = int((now or time.time()) - video.get('started', now or time.time()))
        return f'processing video {seconds // 60}:{seconds % 60:02d}'
    return 'video processing failed'


def menu_text(name, report, video=None):
    """One line per mode in the selection list: what it shows and which sensors it uses."""
    note = video_note(video) if name == 'observed' else None
    if note:
        return f'{MENU_SHORT[name]}  -  {note}'
    method = report.get('fusion', {}).get('method')
    imu = report.get('observed', {}).get('imu_used')
    traced = report.get('traced', {})
    detail = dict(traced=('LED + IMU' if traced.get('tip_source') == 'led_gyro' else 'LED')
                  + (' + video' if report.get('observed', {}).get('frames') else '')
                  + (' + mic' if traced.get('mic') else '') + ', pen path',
                  observed='video + LED + IMU' if imu else 'video + LED', photo='final page', ocr='recognized text',
                  image='order guessed from photo', video='LED only, first method, no IMU or mic',
                  estimated='LED + IMU, line estimate',
                  fused='LED + IMU, no mic' if method == 'led_gyro_tip' else 'IMU timing',
                  imu='IMU alone, no camera: first attempt')[name]
    star = ' *' if report.get('preferred_mode') == name else ''
    return f'{MENU_SHORT[name]}{star}  -  {detail}'


MENU_KEYS = '27 up | 23 down | 22 OK | 17 exit'


SENSORS = ('CAM', 'LED', 'IMU', 'MIC')
SENSOR_COLOURS = dict(CAM=(95, 165, 235), LED=(70, 200, 100), IMU=(245, 165, 60), MIC=(200, 130, 235))


def sensors_used(name, report, mic=False):
    """Which of camera, green LED, IMU and pen mic a mode's replay uses."""
    traced = report.get('traced', {})
    gyro = {'IMU'} if traced.get('tip_source') == 'led_gyro' else set()
    used = dict(traced={'CAM', 'LED'} | gyro | ({'MIC'} if traced.get('mic') else set()),
                observed={'CAM', 'LED'} | ({'IMU'} if report.get('observed', {}).get('imu_used') else set()),
                fused={'CAM', 'IMU'} | ({'LED'} if report.get('fusion', {}).get('method') == 'led_gyro_tip' else set()),
                estimated={'CAM', 'LED', 'IMU'}, video={'CAM', 'LED'},
                image={'CAM'}, photo={'CAM'}, ocr={'CAM'},
                imu={'IMU'} | ({'MIC'} if mic else set())).get(name, set())
    return [sensor for sensor in SENSORS if sensor in used]


def fit_status(text, fits):
    """Drop trailing ' | ' parts until the status fits beside the sensor tags."""
    parts = text.split(' | ')
    while len(parts) > 1 and not fits(' | '.join(parts)):
        parts.pop()
    return ' | '.join(parts)


def draw_sensors(screen, font, used, right, top=4):
    """All four sensors in the top bar, lit when the mode uses them. Returns the left edge."""
    import pygame
    x = right
    for name in reversed(SENSORS):
        lit = name in used
        label = font.render(name, True, (18, 22, 30) if lit else (95, 105, 120))
        box = pygame.Rect(0, top, label.get_width() + 6, label.get_height() + 4)
        x -= box.width
        box.x = x
        if lit:
            pygame.draw.rect(screen, SENSOR_COLOURS[name], box, border_radius=3)
        else:
            pygame.draw.rect(screen, (60, 68, 82), box, 1, border_radius=3)
        screen.blit(label, (x + 3, top + 2))
        x -= 3
    return x


def menu_rects(count, width, bottom, top=26, max_h=60):
    """Large tiles over the replay area, two columns when there are more than three
    modes, so a finger hits them; the button rows below stay usable."""
    import pygame
    columns = 2 if count > 3 else 1
    rows = -(-count // columns)
    step = max(24, min(max_h, (bottom - 6 - top) // max(rows, 1)))
    gap, left = 6, 6
    tile = (width - 2*left - (columns-1)*gap) // columns
    return [pygame.Rect(left + (i % columns)*(tile+gap), top + (i // columns)*step, tile, step - gap)
            for i in range(count)]


def start_comparison(engine):
    engine.restart()
    if not hasattr(engine, 'mask'):    # IMU only: a path, not ink
        return
    visible = engine.reveal_times[engine.mask]
    visible = visible[np.isfinite(visible)]
    if len(visible):
        engine.position = max(0.,float(visible.min())-.15)



def run(folder=None, data_root='data', size=(320, 240), fullscreen=False,
        camera_backend='picamera2', address=0x6A, session_id='session_01', duration=5., imu=None, comparison=None, controls=None,
        menu=None):
    """menu: the modes to list (e.g. DEMO_MODES); None lists every mode. When none of
    the listed replays exists, the preferred replay is listed instead."""
    import pygame
    from .transcript import edit, read_text, transcript_root, wrap_rows
    from ..pipeline import load_engine, build
    from ..capture.record_imu import ISM330Reader, record_session
    from ..capture.capture_photo import capture_photo

    pygame.init()
    screen = pygame.display.set_mode(size, pygame.FULLSCREEN if fullscreen else 0)
    pygame.display.set_caption('Original Ink Replay')
    font = pygame.font.Font(None, 18)
    tag_font = pygame.font.Font(None, 15)
    clock = pygame.time.Clock()
    engine = load_engine(folder, duration, imu=imu) if folder else None
    status = 'Ready' if engine else 'Record or load a photo with the CLI'
    text_root = comparison or (transcript_root(folder) if folder else None)
    video = None
    if comparison:
        from ..session import video_status
        video = video_status(comparison)
        imu_path = None
        if (comparison/'imu_filtered.csv').exists():
            from .imu_path import ImuPath
            try:
                imu_path = ImuPath(comparison/'imu_filtered.csv',
                                   json.loads((comparison/'quality.json').read_text()))
            except (OSError, ValueError, KeyError) as exc:
                print(f'IMU only not available: {exc}', flush=True)

        def mode_list():
            replays = [name for name in REPLAY_MODES if (comparison/name/'strokes.json').exists() and
                       (name == 'image' or (comparison/name/'video_timing.npz').exists())]
            # Menu order: measured and IMU replays first, then the page, then comparisons.
            main = [m for m in replays if m in ('traced','observed','fused')]
            if video_note(video) and 'observed' not in main:
                main.insert(1 if 'traced' in main else 0, 'observed')   # shown as processing
            # Photo and Text show a replay's page: a take with only IMU data has none.
            page = (['photo'] + (['ocr'] if transcript else [])) if replays else []
            modes = main + page + [m for m in replays if m not in main] + (['imu'] if imu_path else [])
            if menu is not None:
                modes = [m for m in modes if m in menu]
                if replays and not any(m in replays for m in modes):
                    best = report.get('preferred_mode')
                    modes.insert(0, best if best in replays else replays[0])
            return replays, modes
        report = json.loads((comparison/'quality.json').read_text())
        transcript = read_text(text_root, report)
        replays, modes = mode_list()
        if not modes:
            raise ValueError(f'Nothing to replay in {comparison}')
        fallback = next((m for m in modes if m in replays), modes[0])
        fps = report.get('camera', {}).get('actual_hz')
        hz = report.get('imu', {}).get('actual_hz')
        rates = ' | '.join(([f'{fps:.1f} fps'] if fps is not None else []) + ([f'{hz:.1f} Hz'] if hz is not None else []))
        if 'fused' not in replays and report.get('imu_status') not in ('disabled', None):
            rates += ' | No fusion'
        preferred = report.get('preferred_mode',fallback)
        selected = modes.index(preferred if preferred in modes else fallback)
        coverage = report.get('video_coverage',0.)
        def mode_label(name):
            if name=='fused' and report.get('fusion',{}).get('method')=='image_imu_activity':
                return f"Fused | IMU estimate {report['fusion']['span_s']:.2f}s"
            if name=='fused' and report.get('fusion',{}).get('method')=='led_gyro_tip':
                return f"Fused | LED + IMU | {report['fusion']['span_s']:.2f}s"
            if name=='estimated':
                return 'Estimated | LED + IMU'
            if name=='traced':
                info = report.get('traced',{})
                return f"Traced | pen path on ink {info.get('reached_fraction',0):.0%}"
            if name=='observed':
                info = report.get('observed',{})
                ratio = (info.get('imu_check') or {}).get('ratio')
                imu = f' | IMU check {ratio:.2f}' if ratio is not None else ''
                return f"Observed | paper {info.get('registered_fraction',0):.0%}{imu}"
            if name=='video':
                return f'Video | Timed ink {coverage:.0%} | {fps:.1f} fps'
            if name=='ocr':
                return 'OCR | Tap OCR to edit'
            if name=='imu':
                width, height = imu_path.extent
                return f'IMU only | {imu_path.filter_name} | {width:.0f}x{height:.0f} cm'
            return name.title()+' | '+rates
        engines = {}
        def mode_engine(name):
            # Decoding PNG and timing files is slow on a Pi; load each mode once.
            if name == 'imu' and not imu_path.sound_checked:
                # Read the pen sound only when IMU only is first shown: it takes a moment on a Pi.
                from ..audio_contact import load_sound
                take = comparison.parent if comparison.name == 'results' else comparison
                imu_path.sound_checked = True
                try:
                    imu_path.hear(load_sound(take))
                except (OSError, ValueError, KeyError) as exc:
                    print(f'IMU only: no pen sound: {exc}', flush=True)
            if name not in engines:
                engines[name] = imu_path if name == 'imu' else load_engine(comparison/name)
            return engines[name]
        engine = mode_engine(modes[selected])
        start_comparison(engine)
        status = mode_label(modes[selected])
    menu_open, highlight = False, 0

    def waiting(name):
        return comparison and name == 'observed' and name not in replays and video_note(video)

    def refresh():
        """The video pass finished: read the new report and timings."""
        nonlocal report, replays, modes, selected, highlight, status
        current = modes[selected]
        report = json.loads((comparison/'quality.json').read_text())
        replays, modes = mode_list()
        selected = modes.index(current) if current in modes else 0
        highlight = min(highlight, len(modes) - 1)
        for name in list(engines):
            if name != current:
                del engines[name]          # the next choice or Replay loads the new timing
        stale.add(current)
        status = ('Video processing failed' if 'observed' not in replays
                  else 'Video done - Observed ready' if 'observed' in modes
                  else 'Video done - Traced updated')

    stale = set()

    def choose(index):
        """Switch mode, keeping the same share of the replay so modes compare at one moment."""
        nonlocal selected, engine, status
        if waiting(modes[index]):
            status = 'Observed: ' + video_note(video)
            return
        if modes[index] in stale:
            engines.pop(modes[index], None)
            stale.discard(modes[index])
        selected = index
        if modes[selected] in ('photo','ocr'):
            if not hasattr(engine, 'image'):    # IMU only has no page photo
                engine = mode_engine(replays[0] if replays else 'photo')
            engine.playing = False
        else:
            share = engine.position/engine.duration if engine.duration else 0.
            playing = engine.playing
            engine = mode_engine(modes[selected])
            start_comparison(engine)
            if share > 0:
                engine.position = max(engine.position, share*engine.duration)
                engine.playing = playing
        status = mode_label(modes[selected])
    session = None
    photo = None
    busy = None
    worker = None
    queue = Queue()
    stop = threading.Event()
    error_text = ''
    speeds = [.25, .5, 1., 2., 4.]

    def launch(kind, job):
        nonlocal busy, worker, status, error_text
        busy, status, error_text = kind, kind, ''
        def execute():
            try:
                queue.put((kind, job(), None))
            except Exception as exc:
                queue.put((kind, None, f'{type(exc).__name__}: {exc}'))
        worker = threading.Thread(target=execute, daemon=False)
        worker.start()

    def new_session():
        from ..studio import next_recording
        return next_recording(Path(data_root))

    def record_job():
        reader = ISM330Reader(address)
        try:
            return record_session(reader.read, session, stop=stop.is_set, session_id=session_id)
        finally:
            reader.close()

    running = True
    checked = 0.
    try:
        while running:
            elapsed = clock.tick(30) / 1000.
            checked += elapsed
            if comparison and video and video.get('state') == 'running' and checked >= 1.:
                checked = 0.
                video = video_status(comparison)
                if not video or video.get('state') != 'running':
                    refresh()
            try:
                kind, result, error = queue.get_nowait()
                busy = None
                if error:
                    error_text, status = error, 'Error - see terminal'
                    print(error, flush=True)
                elif kind == 'Recording':
                    status = f"Saved {result['samples']} samples ({result['status']})"
                    if result.get('error'):
                        print(result['error'], flush=True)
                elif kind == 'Capturing':
                    photo, status = Path(result), 'Photo saved - press Build'
                elif kind == 'Building':
                    engine, status = result, 'Replay ready'
                    text_root = destination
            except Empty:
                pass
            width, height = screen.get_size()
            button_w = width // 3
            button_h = 32
            controls_y = height - 2 * button_h
            labels = ['Stop' if busy == 'Recording' else 'Record', 'Capture', 'Build',
                      'Pause' if engine and engine.playing else 'Play', 'Replay',
                      f'{engine.speed:g}x' if engine else 'Speed']
            if comparison:
                labels[:3] = [MENU_SHORT[modes[selected]]+(' ^' if menu_open else ' v'), 'New', 'Exit']
            buttons = [pygame.Rect((i % 3) * button_w + 2, controls_y + (i // 3) * button_h + 2,
                                   button_w - 4, button_h - 4) for i in range(6)]
            if text_root:
                labels.append('OCR')
                buttons[3:] = [pygame.Rect(i*width//4+2,height-button_h+2,width//4-4,button_h-4)
                               for i in range(4)]
            action = None
            items = menu_rects(len(modes), width, controls_y) if comparison and menu_open else []
            for event in (controls.events(screen.get_size()) if controls else pygame.event.get()):
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if comparison and hasattr(event,'pin'):
                        # Side keys, top to bottom 27, 23, 22, 17: up, down, OK, exit.
                        # With the list closed, up or down opens it and OK replays.
                        if event.pin == 17:
                            running = False
                        elif not menu_open and event.pin in (27, 23):
                            menu_open, highlight = True, selected
                        elif not menu_open and event.pin == 22:
                            action = 4
                        elif event.pin == 27:
                            highlight = (highlight-1) % len(modes)
                        elif event.pin == 23:
                            highlight = (highlight+1) % len(modes)
                        elif event.pin == 22:
                            menu_open = False
                            choose(highlight)
                    elif comparison and pygame.K_1 <= event.key < pygame.K_1+len(modes):
                        menu_open = False
                        choose(event.key-pygame.K_1)
                    elif event.key in (pygame.K_ESCAPE, pygame.K_q): running = False
                    elif event.key == pygame.K_F2 and text_root: action = 6
                    elif event.key == pygame.K_SPACE: action = 3
                    elif event.key == pygame.K_r: action = 4
                    elif event.key == pygame.K_f and comparison and modes[selected] == 'imu':
                        imu_path.next_filter()
                        status = mode_label('imu')
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    picked = next((i for i, rect in enumerate(items) if rect.collidepoint(event.pos)), None)
                    if picked is not None:
                        menu_open = False
                        choose(picked)
                        continue
                    action = next((i for i, rect in enumerate(buttons) if rect.collidepoint(event.pos)), None)
                    if (action is None and comparison and not menu_open and modes[selected] == 'imu'
                            and 25 <= event.pos[1] < controls_y):
                        imu_path.next_filter()          # tap the drawing: next high-pass filter
                        status = mode_label('imu')
                    if menu_open and action != 0:
                        menu_open = False   # tapping elsewhere closes the list
            if action == 6 and text_root and not busy:
                try:
                    transcript = edit(screen, controls, text_root, read_text(text_root))
                except (OSError, ValueError) as exc:
                    status = 'Cannot read OCR text'
                    print(exc, flush=True)
                else:
                    if transcript is None:
                        return
                clock.tick()
                continue
            if comparison and action in (0, 1, 2):
                if action == 1:
                    return 'new'
                if action == 2:
                    return
                menu_open, highlight = not menu_open, selected
            elif action == 0:
                if busy == 'Recording':
                    stop.set()
                    status = 'Stopping recording'
                elif not busy:
                    session, photo = new_session(), None
                    stop.clear()
                    launch('Recording', record_job)
            elif action == 1 and not busy:
                if session is None:
                    session = new_session()
                destination = session / ('handwriting_' + uuid4().hex[:6] + '.jpg')
                launch('Capturing', lambda: capture_photo(destination, camera_backend))
            elif action == 2 and not busy:
                if photo is None:
                    status = 'Capture a photo first'
                else:
                    destination = session / ('replay_' + uuid4().hex[:6])
                    def process():
                        build(photo, destination)
                        return load_engine(destination, duration)
                    launch('Building', process)
            elif comparison and modes[selected] in ('photo','ocr'):
                labels[3:6] = ['', '', '']
            elif action == 3 and engine:
                if engine.position >= engine.duration: start_comparison(engine) if comparison else engine.restart()
                else: engine.playing = not engine.playing
            elif action == 4 and engine:
                if comparison and modes[selected] in stale:
                    choose(selected)       # replay with the timing the video pass just wrote
                start_comparison(engine) if comparison else engine.restart()
            elif action == 5 and engine:
                engine.speed = speeds[(speeds.index(engine.speed) + 1) % len(speeds)]
            screen.fill((22, 28, 38))
            room = width - 5
            if comparison:
                mic = modes[selected] == 'imu' and imu_path.contact is not None
                room = draw_sensors(screen, tag_font, sensors_used(modes[selected], report, mic), width - 4) - 8
            line = font.render(fit_status(status, lambda text: font.size(text)[0] <= room - 5), True, (235, 240, 245))
            screen.blit(line, (5, 5), pygame.Rect(0, 0, room - 5, line.get_height()))
            if comparison and modes[selected] == 'ocr':
                preview = pygame.font.Font(None,25)
                rows = wrap_rows(transcript,preview,width-20)
                step = preview.get_linesize()+2
                limit = max(1,(controls_y-53)//step)
                for i,(start,end) in enumerate(rows[:limit]):
                    line = preview.render(transcript[start:end],True,(245,250,255))
                    screen.blit(line,(10,30+i*step))
                if len(rows)>limit:
                    screen.blit(font.render('Tap OCR for more',True,(184,202,212)),(10,controls_y-21))
            elif engine:
                engine.advance(elapsed)
                frame = engine.frame()
                if comparison:
                    if modes[selected] == 'photo':
                        frame = engine.image
                    elif modes[selected] != 'imu':
                        frame = focus_view(engine, frame, paper=True)
                if comparison and modes[selected] != 'photo':
                    screen.fill((255,255,255), (0, 25, width, controls_y-29))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                surface = pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), 'RGB')
                available = (width - 10, controls_y - 33)
                scale = min(available[0] / rgb.shape[1], available[1] / rgb.shape[0])
                scaled = pygame.transform.smoothscale(surface, (max(1, int(rgb.shape[1] * scale)),
                                                                max(1, int(rgb.shape[0] * scale))))
                top = 25 + (available[1] - scaled.get_height()) // 2
                screen.blit(scaled, ((width - scaled.get_width()) // 2, top))
                pygame.draw.rect(screen, (76, 185, 160), (0, controls_y - 4,
                                 int(width * engine.position / engine.duration), 3))
            if comparison:
                # Events above may have changed the mode or opened the list.
                labels[0] = MENU_SHORT[modes[selected]]+(' ^' if menu_open else ' v')
            for i, rect in enumerate(buttons):
                if not labels[i]:
                    continue
                enabled = not busy if i in (1, 2) else (bool(engine) if i >= 3 else busy in (None, 'Recording'))
                if i == 6:
                    enabled = not busy
                color = (15,120,103) if i == 6 else (47,91,112)
                pygame.draw.rect(screen, color if enabled else (44, 49, 55), rect, border_radius=4)
                rendered = font.render(labels[i], True, (255, 255, 255))
                screen.blit(rendered, rendered.get_rect(center=rect.center))
            if comparison and menu_open:
                pygame.draw.rect(screen, (12, 16, 22), (0, 0, width, controls_y))
                screen.blit(font.render(MENU_KEYS, True, (235, 240, 245)), (5, 5))
                title = pygame.font.Font(None, 24)
                for i, rect in enumerate(menu_rects(len(modes), width, controls_y)):
                    if i == highlight:
                        fill = (76, 185, 160)
                    elif waiting(modes[i]):
                        fill = (26, 30, 36)
                    elif i == selected:
                        fill = (47, 91, 112)
                    else:
                        fill = (34, 42, 54)
                    pygame.draw.rect(screen, fill, rect, border_radius=6)
                    if i == highlight:
                        pygame.draw.rect(screen, (255, 255, 255), rect, 2, border_radius=6)
                    name, _, detail = menu_text(modes[i], report, video).partition('  -  ')
                    lines = [(title, name), (font, detail)] if rect.height >= 34 else [(font, name)]
                    y = rect.centery - sum(f.get_linesize() for f, _ in lines) // 2
                    for face, line in lines:
                        text = face.render(line, True, (255, 255, 255))
                        if text.get_width() > rect.width - 10:
                            text = pygame.transform.smoothscale(text, (rect.width - 10, text.get_height()))
                        screen.blit(text, (rect.left + 6, y))
                        y += face.get_linesize()
            pygame.display.flip()
    finally:
        stop.set()
        if worker and worker.is_alive():
            worker.join(timeout=5)
        pygame.quit()
