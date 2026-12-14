"""Capture a still on Raspberry Pi or from a desktop USB camera."""
from pathlib import Path
import time
import cv2


def capture_photo(path, backend='picamera2', device=0):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Photo already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if backend == 'picamera2':
        from picamera2 import Picamera2
        camera = Picamera2()
        try:
            camera.configure(camera.create_still_configuration(main={'size': (1920, 1080)}))
            camera.start()
            time.sleep(2)
            camera.capture_file(str(path))
        finally:
            camera.close()
    elif backend == 'opencv':
        camera = cv2.VideoCapture(device)
        try:
            if not camera.isOpened():
                raise RuntimeError('Cannot open camera')
            for _ in range(10):
                ok, frame = camera.read()
            if not ok or not cv2.imwrite(str(path), frame):
                raise RuntimeError('Could not capture or save the photo')
        finally:
            camera.release()
    else:
        raise ValueError('Camera backend must be picamera2 or opencv')
    return path
