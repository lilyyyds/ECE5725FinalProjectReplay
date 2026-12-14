"""Persist a reproducible image pipeline and reload it for playback."""
import json
from pathlib import Path
import cv2
import numpy as np
from .vision.extract_ink import extract_ink, skeletonize
from .vision.extract_strokes import trace_strokes, reorder
from .replay.replay_engine import ReplayEngine


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not save image: {path}')


def build(photo, output, crop=None, threshold='otsu', min_area=8, max_size=1200, ink_mask=None, continuous=False):
    image = cv2.imread(str(photo))
    if image is None:
        raise ValueError(f'Cannot read photo: {photo}')
    original_h, original_w = image.shape[:2]
    crop = [0, 0, original_w, original_h] if crop is None else list(crop)
    x, y, w, h = crop
    if x < 0 or y < 0 or w < 3 or h < 3 or x + w > original_w or y + h > original_h:
        raise ValueError('Crop must lie inside the image and be at least 3x3')
    if max_size < 16:
        raise ValueError('Maximum image size must be at least 16')
    image = image[y:y + h, x:x + w]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        image = cv2.resize(image, (max(3, round(w * scale)), max(3, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    if ink_mask is None:
        mask = extract_ink(image, min_area, threshold)
    else:
        if ink_mask.shape != (original_h, original_w):
            raise ValueError('Ink mask and photo dimensions differ')
        mask = cv2.resize(ink_mask[y:y+h,x:x+w].astype(np.uint8), image.shape[1::-1],
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        if not mask.any():
            raise ValueError('No ink detected in the writing area')
    skeleton = skeletonize(mask)
    strokes = trace_strokes(skeleton)
    if continuous:
        from .replay.handwriting import join_strokes
        strokes = join_strokes(strokes)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save_image(output / 'source.png', image)
    save_image(output / 'ink_mask.png', mask.astype(np.uint8) * 255)
    save_image(output / 'skeleton.png', skeleton.astype(np.uint8) * 255)
    data = dict(schema_version=1, width=image.shape[1], height=image.shape[0],
                source_photo=str(Path(photo).resolve()), original_size=[original_w, original_h], crop_xywh=crop,
                scale_xy=[image.shape[1] / w, image.shape[0] / h],
                method='image_graph_heuristic', strokes=strokes, continuous=continuous,
                order=[s['id'] for s in strokes], reverse=[],
                warning='Graph edges are candidate segments, not verified physical pen strokes.')
    (output / 'strokes.json').write_text(json.dumps(data, indent=2), encoding='utf-8')
    preview = np.full_like(image, 255)
    preview[mask] = image[mask]
    for stroke in strokes:
        points = np.asarray(stroke['points'], np.int32)
        start = tuple(points[0])
        cv2.circle(preview, start, 3, (0, 0, 220), -1)
        cv2.putText(preview, str(stroke['id']), start, cv2.FONT_HERSHEY_SIMPLEX, .4, (220, 80, 0), 1)
        if len(points) > 3:
            cv2.arrowedLine(preview, start, tuple(points[min(12, len(points) - 1)]), (0, 150, 0), 1)
    save_image(output / 'stroke_order.png', preview)
    return data


def load_engine(folder, duration=None, pause=None, imu=None):
    folder = Path(folder)
    data = json.loads((folder / 'strokes.json').read_text(encoding='utf-8'))
    image = cv2.imread(str(folder / 'source.png'))
    mask = cv2.imread(str(folder / 'ink_mask.png'), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise ValueError('Replay folder is missing source.png or ink_mask.png')
    timing_path = folder / 'video_timing.npz'
    if timing_path.exists():
        if imu is not None:
            raise ValueError('Cannot replace measured video timing with an IMU activity heuristic')
        with np.load(timing_path, allow_pickle=False) as timing:
            key = 'stroke_times' if 'stroke_times' in timing else 'reveal_times'
            engine = ReplayEngine.from_timing(image, mask > 0, timing[key], float(timing['duration']))
            if 'return_times' in timing:
                engine.return_times = timing['return_times']
                engine.first_share = timing['first_share']
            return engine
    pacing = data.get('studio_pacing',{})
    if duration is None:
        duration = pacing.get('duration_s',5.)
    if pause is None:
        pause = pacing.get('pause_s',.15)
    engine = ReplayEngine(image, mask > 0, reorder(data['strokes'], data['order'], data.get('reverse', [])),
                          duration, pause, ease=data.get("continuous",False))
    if imu is not None:
        from .models.dataset import load_imu
        engine.apply_motion_timing(*load_imu(imu))
    return engine


def export_frames(folder, output, duration=None, fps=15, imu=None):
    if not 1 <= fps <= 120:
        raise ValueError('FPS must be between 1 and 120')
    engine = load_engine(folder, duration, imu=imu)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    count = int(np.ceil(engine.duration * fps)) + 1
    for index in range(count):
        save_image(output / f'frame_{index:05d}.png', engine.frame(min(engine.duration, index / fps)))
    return count
