"""Touch workflow for a fixed camera and an ordinary pen."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import json
import shutil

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


def menu_modes(args):
    """Modes the replay menu lists: the demo set unless --all-modes."""
    return None if getattr(args, 'all_modes', False) else pitft_ui.DEMO_MODES


def video_pass(args):
    """Run the background video pass? --observed / --no-observed decide; by
    default only when the menu lists a mode that uses it (Observed, Traced)."""
    asked = getattr(args, 'observed', None)
    if asked is not None:
        return bool(asked)
    menu = menu_modes(args)
    return menu is None or any(name in menu for name in ('observed', 'traced'))


def studio(args):
    from .controls import Controls, check_inputs
    if args.input_test:
        return check_inputs(args)
    results = processed_results(args.open) if getattr(args, 'open', None) else None
    controls = Controls(args.touch_device,args.touch_rotation,not args.no_gpio)
    try:
        if results is not None:
            # Replay a finished take. New continues into an ordinary recording.
            if video_pass(args):
                start_video_job(results.parent if results.name == 'results' else results, results)
            action = pitft_ui.run(size=tuple(args.size), fullscreen=args.fullscreen,
                                  comparison=results, controls=controls, menu=menu_modes(args))
            if action != 'new':
                return
            # A video pass still running would starve the next recording.
            review_video(results.parent if results.name == 'results' else results, args, controls,
                         new=True, video_only=True, results=results)
        return _run(args,controls)
    finally:
        controls.close()


def start_video_job(folder, results):
    """Observed, and Traced with the video, in a background process at low
    priority, so the replay is on screen at once. The mode list shows
    'processing' until it is done. Returns the process, or None."""
    import os
    import subprocess
    import sys
    import time
    from .session import video_status, mark_video, VIDEO_INPUTS
    folder, results = Path(folder), Path(results)
    if not (results/VIDEO_INPUTS).is_file() or not (folder/'video.avi').is_file():
        return None
    status = video_status(results)
    if status and status['state'] in ('running', 'done'):
        return None
    mark_video(results, state='running', started=time.time())   # the menu shows it at once
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    log = (results/'observed.log').open('w')
    try:
        job = subprocess.Popen([sys.executable, '-m', 'smart_note', 'process-video', str(folder),
                                '--out', str(results)], stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, env=env, cwd=Path(__file__).resolve().parent.parent,
                               # Its own session: Ctrl+C or closing the terminal after
                               # Studio exits does not stop it.
                               start_new_session=True)
    except OSError as exc:
        mark_video(results, state='error', started=time.time(), error=str(exc))
        return None
    finally:
        log.close()
    status = video_status(results) or {}
    if status.get('state') == 'running' and not status.get('pid'):
        mark_video(results, **dict(status, pid=job.pid))
    return job


def _record(args, controls, folder, cal_state, hint='Write now'):
    return record_video(folder, args.backend, args.device, with_imu=args.with_imu,
                        address=args.address, session_id=folder.name, display_size=tuple(args.size),
                        guided=True, fullscreen=args.fullscreen, controls=controls,
                        cal_state=cal_state, green_led=getattr(args,'green_led',False),
                        filter_preset=getattr(args,'imu_filter','current'),
                        complementary=not getattr(args,'gyro_only',False),
                        focus=getattr(args,'focus','auto'), exposure=getattr(args,'exposure','lock'),
                        write_hint=hint, mic=getattr(args,'mic','off'))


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
                # The video pass (Observed) takes minutes on a Pi: it runs after the
                # replay is on screen, see start_video_job.
                job = pool.submit(process, folder, results, ocr=getattr(args,'ocr','auto'), observed=False)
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
            # Back to the preview for another take, not out of Studio: CAL lives
            # only in memory and would otherwise have to be done again.
            review_video(folder,args,controls,failure if report is None else 'Processing stopped',new=True)
            folder = None
            continue
        if video_pass(args):
            start_video_job(folder, results)
        action = pitft_ui.run(size=tuple(args.size), fullscreen=args.fullscreen, comparison=results, controls=controls,
                              menu=menu_modes(args))
        review_video(folder,args,controls,new=action == 'new')
        if action != 'new':
            return
        folder = None
