"""Touch workflow for a fixed camera and an ordinary pen."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import json
import shutil
import time

from .capture.record_video import record_video
from .session import process
from .retention import review_video
import cv2
from .replay import pitft_ui
from . import tip_calibration


def next_recording(root):
    """Choose the next numeric ID, ignoring existing UUID and custom names."""
    numbers = [int(match[1]) for path in root.glob('writing_*')
               if (match := re.fullmatch(r'writing_([0-9]{1,9})',path.name))]
    return root / f'writing_{max(numbers,default=0)+1:06d}'


def processed_results(path):
    """Results folder of a processed recording: SESSION/results or the results folder itself."""
    path = Path(path)
    for folder in (path/'results', path):
        report = folder/'quality.json'
        if report.is_file():
            try:
                json.loads(report.read_text(encoding='utf-8'))
            except ValueError:
                raise ValueError(f'{report} is empty or incomplete (processing was probably interrupted). '
                                 f'Reprocess with: python -m smart_note process-session {path} '
                                 f'--out {folder}') from None
            return folder
    raise ValueError(f'No processed results in {path}; run Studio or process-session first')


def studio(args):
    from .controls import Controls, check_inputs
    if args.input_test:
        return check_inputs(args)
    results = processed_results(args.open) if getattr(args, 'open', None) else None
    controls = Controls(args.touch_device,args.touch_rotation,not args.no_gpio)
    try:
        if results is not None:
            # Replay a finished take. New continues into an ordinary recording.
            action = pitft_ui.run(size=tuple(args.size), fullscreen=args.fullscreen,
                                  comparison=results, controls=controls)
            if action != 'new':
                return
        root = args.out.parent if args.out else Path('data')
        cal_state = {}
        if getattr(args, 'calibrate_tip', False):
            if calibrate_tip(args, controls, root, cal_state) != 'write':
                return
        return _run(args,controls,cal_state)
    finally:
        controls.close()


def _record(args, controls, folder, cal_state, hint='Write now'):
    return record_video(folder, args.backend, args.device, with_imu=args.with_imu,
                        address=args.address, session_id=folder.name, display_size=tuple(args.size),
                        guided=True, fullscreen=args.fullscreen, controls=controls,
                        cal_state=cal_state, green_led=getattr(args,'green_led',False),
                        filter_preset=getattr(args,'imu_filter','current'),
                        complementary=not getattr(args,'gyro_only',False),
                        focus=getattr(args,'focus','auto'), exposure=getattr(args,'exposure','lock'),
                        write_hint=hint)


def _wrap(font, line, width):
    words, rows = line.split(), ['']
    for word in words:
        candidate = (rows[-1] + ' ' + word).strip()
        if rows[-1] and font.size(candidate)[0] > width:
            rows.append(word)
        else:
            rows[-1] = candidate
    return rows


def choice_screen(args, controls, lines, labels):
    """Show a short message with up to three buttons (GPIO 17, 22, 27). Returns the index or None."""
    import pygame as pg
    pins = (17, 22, 27)[:len(labels)]
    pg.init()
    try:
        screen = pg.display.set_mode(tuple(args.size), pg.FULLSCREEN if args.fullscreen else 0)
        width, height = screen.get_size()
        font = pg.font.Font(None, 20)
        clock = pg.time.Clock()
        step = width // len(labels)
        rects = [pg.Rect(i*step+5, height-56, step-10, 50) for i in range(len(labels))]
        colors = [(0,104,84), (40,78,150), (146,46,42)]
        while True:
            screen.fill((18,29,42))
            y = 12
            for line in lines:
                for row in _wrap(font, line, width-16):
                    screen.blit(font.render(row, True, 'white'), (8, y))
                    y += 20
            for rect, label, color in zip(rects, labels, colors):
                pg.draw.rect(screen, color, rect, border_radius=7)
                text = font.render(label, True, 'white')
                screen.blit(text, text.get_rect(center=rect.center))
            pg.display.flip()
            for event in controls.events(screen.get_size()):
                if event.type == pg.QUIT:
                    return None
                if event.type == pg.KEYDOWN:
                    pin = getattr(event, 'pin', None)
                    if pin == 23 or event.key in (pg.K_ESCAPE, pg.K_q):
                        return None
                    if pin in pins:
                        return pins.index(pin)
                    keys = (pg.K_1, pg.K_2, pg.K_3)[:len(labels)]
                    if event.key in keys:
                        return keys.index(event.key)
                elif event.type == pg.MOUSEBUTTONDOWN:
                    hit = next((i for i, r in enumerate(rects) if r.collidepoint(event.pos)), None)
                    if hit is not None:
                        return hit
            clock.tick(30)
    finally:
        pg.quit()


def calibrate_tip(args, controls, root, cal_state):
    """Record pivot calibration takes until one is accepted. Returns 'write' or None."""
    if not (args.with_imu and getattr(args, 'green_led', False)):
        raise ValueError('Tip calibration needs --with-imu --green-led')
    root.mkdir(parents=True, exist_ok=True)
    print('Tip calibration | Start, press the tip to make one dot, keep the tip still and rock '
          'the pen forward, back, left and right for 3 s, lift straight up, hands out, Finish', flush=True)
    while True:
        folder = root / time.strftime('tipcal_%Y%m%d_%H%M%S')
        meta = _record(args, controls, folder, cal_state, 'Dot, rock 3 s')
        if not meta.get('latest_photo'):
            print('Tip calibration cancelled.', flush=True)
            return None
        try:
            result = tip_calibration.calibrate_session(folder)
            tip_calibration.save(result, root / tip_calibration.FILE)
            print(tip_calibration.summary(result), flush=True)
            print(f'Saved {root / tip_calibration.FILE}', flush=True)
            dx, dy = result['offset_px']
            error = result['heldout_error_px']['tilt' if result['use_tilt'] else 'constant']
            lines = ['Tip calibration saved', f'Tip is {dx:+.0f}, {dy:+.0f} px from LED',
                     f"Spread {error:.1f} px, rocked {result['rocking_deg']:.0f} deg",
                     'Tilt model used' if result['use_tilt'] else 'Constant offset (tilt did not help)']
        except (ValueError, OSError) as exc:
            print(f'Tip calibration failed: {exc}', flush=True)
            lines = ['Tip calibration failed', str(exc)]
        choice = choice_screen(args, controls, lines, ['Write (17)', 'Again (22)', 'Quit (27)'])
        if choice != 1:
            return 'write' if choice == 0 else None


def _run(args, controls, cal_state=None):
    import pygame
    folder = args.out
    root = folder.parent if folder else Path('data')
    print('Studio | Registered ink v3',flush=True)
    cal_state = {} if cal_state is None else cal_state
    shared = root / tip_calibration.FILE
    if shared.is_file():
        print(f'Tip calibration: {shared}', flush=True)
    while True:
        folder = folder or next_recording(root)
        print(f'Next recording: {folder}', flush=True)
        meta = _record(args, controls, folder, cal_state)
        if meta.get('latest_photo'):
            latest = root/'latest.txt'
            # This pointer stays valid when raw video is discarded.
            if re.fullmatch(r'writing_[0-9]{6,9}',folder.name):
                try:
                    latest.write_text(folder.name+'\n')
                except OSError as exc:
                    print(f'Could not update latest recording pointer: {exc}',flush=True)
        if not meta.get('latest_photo'):
            print('Capture cancelled.')
            review_video(folder,args,controls,'Capture cancelled')
            return
        if shared.is_file() and not (folder/shared.name).exists():
            # Keep the calibration used for this take with the take.
            shutil.copy2(shared, folder/shared.name)
        results = folder/'results'
        cancelled = False
        failure = "Check photo / lighting"
        pygame.init()
        try:
            screen = pygame.display.set_mode(tuple(args.size), pygame.FULLSCREEN if args.fullscreen else 0)
            font = pygame.font.Font(None, 20)
            clock = pygame.time.Clock()
            with ThreadPoolExecutor(max_workers=1) as pool:
                job = pool.submit(process, folder, results, ocr=getattr(args,'ocr','auto'),
                                   observed=getattr(args,'observed',False))
                while not job.done():
                    # Discard capture-stage input so old presses cannot switch replay modes.
                    for event in controls.events(screen.get_size()):
                        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and
                                (event.key in (pygame.K_ESCAPE,pygame.K_q) or getattr(event,'pin',None) == 23)):
                            cancelled = True
                    screen.fill((22,28,38))
                    screen.blit(font.render('Processing handwriting...', True, 'white'), (12,20))
                    pygame.display.flip()
                    clock.tick(10)
                try:
                    report = job.result()
                except (ValueError, OSError, RuntimeError, cv2.error) as exc:
                    print(f'Processing failed: {exc}', flush=True)
                    report = None
                    if str(exc) in ("No new ink detected","Too much page change","Page alignment failed"):
                        failure = str(exc)
            print(json.dumps(report, indent=2), flush=True)
        finally:
            pygame.quit()
        if report is None or cancelled:
            review_video(folder,args,controls,failure if report is None else 'Processing stopped')
            return
        action = pitft_ui.run(size=tuple(args.size), fullscreen=args.fullscreen, comparison=results, controls=controls)
        review_video(folder,args,controls)
        if action != 'new':
            return
        folder = None
