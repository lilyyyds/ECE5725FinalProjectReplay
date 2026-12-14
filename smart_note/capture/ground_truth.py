"""Collect calibrated absolute-pointer ground truth with an IMU on the same host."""
import csv
import json
import math
from pathlib import Path
import threading
import time
from .record_imu import ISM330Reader, record_session


def collect(folder, mm_per_pixel, session_id, label='', address=0x6A):
    """Use an absolute-mapped tablet. A relative mouse is only a software demo."""
    import pygame
    if not math.isfinite(mm_per_pixel) or mm_per_pixel <= 0:
        raise ValueError('Calibrated millimeters per canvas pixel must be positive')
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f'Session already exists: {folder}')
    sensor = ISM330Reader(address)
    stop, ready = threading.Event(), threading.Event()
    errors = []
    origin = time.monotonic_ns()

    def record():
        try:
            result = record_session(sensor.read, folder, stop=stop.is_set, label=label,
                                    session_id=session_id, origin_ns=origin, ready=ready.set)
            if result.get('error'):
                errors.append(result['error'])
        except Exception as exc:
            errors.append(str(exc))
        finally:
            stop.set()
            ready.set()

    worker = threading.Thread(target=record, daemon=False)
    worker.start()
    try:
        if not ready.wait(5) or errors or stop.is_set():
            raise RuntimeError('; '.join(errors) or 'Recorder could not start')
        pygame.init()
        screen = pygame.display.set_mode((800, 600))
        pygame.display.set_caption('Ground truth - draw below the header; Esc saves')
        canvas = pygame.Surface((800, 560))
        canvas.fill('white')
        font = pygame.font.Font(None, 24)
        clock = pygame.time.Clock()
        previous = None
        with (folder / 'trajectory.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['timestamp_ns', 'x_mm', 'y_mm', 'pen_down'])
            while not stop.is_set():
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        stop.set()
                x, screen_y = pygame.mouse.get_pos()
                y = screen_y - 40
                down = bool(pygame.mouse.get_pressed()[0] and 0 <= x < 800 and 0 <= y < 560
                            and pygame.mouse.get_focused())
                writer.writerow([time.monotonic_ns() - origin, x * mm_per_pixel, y * mm_per_pixel, int(down)])
                if down:
                    pygame.draw.line(canvas, (20, 25, 35), previous or (x, y), (x, y), 5)
                    pygame.draw.circle(canvas, (20, 25, 35), (x, y), 2)
                previous = (x, y) if down else None
                screen.fill((25, 30, 40))
                screen.blit(font.render('Draw with an absolute-mapped tablet. Esc: save and stop.', True, 'white'), (10, 10))
                screen.blit(canvas, (0, 40))
                pygame.display.flip()
                clock.tick(100)
        pygame.image.save(canvas, str(folder / 'tablet_ink.png'))
        (folder / 'calibration.json').write_text(json.dumps(dict(
            mm_per_pixel=mm_per_pixel, device_mode='absolute_pointer',
            coordinate_origin='canvas top-left', pen_down_source='pointer button',
            trajectory_units='mm', timestamp_basis='same host monotonic origin as IMU',
            limitation='Host polling includes tablet/OS latency; pointer button is not calibrated pressure.'
        ), indent=2), encoding='utf-8')
    finally:
        stop.set()
        worker.join(timeout=5)
        if not worker.is_alive():
            sensor.close()
        pygame.quit()
    if errors:
        raise RuntimeError('; '.join(errors))
    return folder
