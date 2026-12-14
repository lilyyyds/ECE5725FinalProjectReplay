"""Offline marker observations with authoritative timestamp and contact sidecars."""
import csv
import json
import math
from pathlib import Path
import cv2
import numpy as np
from .color_tip import ColorTipTracker, motion_rows

FIELDS = ['timestamp_ns', 'x_px', 'y_px', 'tracked', 'pen_down', 'status', 'marker_area', 'segment_start',
          'vx_px_s', 'vy_px_s', 'speed_px_s', 'direction_deg']


def read_timestamps(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not {'frame', 'timestamp_ns'} <= set(reader.fieldnames or []):
            raise ValueError('Frame sidecar needs frame,timestamp_ns and optional pen_down')
        result = []
        for index, row in enumerate(reader):
            stamp, number = int(row['timestamp_ns']), int(row['frame'])
            contact = int(row.get('pen_down', '-1'))
            segment_start = int(row.get('segment_start', '0'))
            if segment_start not in (0, 1):
                raise ValueError('segment_start must be 0 or 1')
            if number != index or stamp < 0 or contact not in (-1, 0, 1):
                raise ValueError('Frame indices must be consecutive from zero; contact must be -1, 0, or 1')
            if result and stamp <= result[-1][0]:
                raise ValueError('Frame timestamps must be strictly increasing')
            result.append((stamp, contact, segment_start))
    if len(result) < 2:
        raise ValueError('At least two frame timestamps required')
    return result


def read_contacts(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not {'timestamp_ns', 'pen_down'} <= set(reader.fieldnames or []):
            raise ValueError('Contact file needs timestamp_ns,pen_down')
        events = [(int(r['timestamp_ns']), int(r['pen_down'])) for r in reader]
    if not events or any(t < 0 or state not in (-1, 0, 1) for t, state in events):
        raise ValueError('Contact timestamps must be nonnegative and states -1, 0, or 1')
    if any(b[0] <= a[0] for a, b in zip(events, events[1:])):
        raise ValueError('Contact timestamps must be strictly increasing')
    return events


def read_observations(path):
    rows = []
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not {'timestamp_ns', 'x_px', 'y_px', 'tracked', 'pen_down'} <= set(reader.fieldnames or []):
            raise ValueError('Trajectory needs timestamp_ns,x_px,y_px,tracked,pen_down')
        for row in reader:
            stamp, tracked, contact = int(row['timestamp_ns']), int(row['tracked']), int(row['pen_down'])
            if stamp < 0 or tracked not in (0, 1) or contact not in (-1, 0, 1):
                raise ValueError('Invalid trajectory timestamp or state')
            x, y = (float(row['x_px']), float(row['y_px'])) if tracked else (None, None)
            if tracked and not all(math.isfinite(v) for v in (x, y)):
                raise ValueError('Tracked coordinates must be finite')
            if rows and stamp <= rows[-1]['timestamp_ns']:
                raise ValueError('Trajectory timestamps must be strictly increasing')
            segment_start = int(row.get('segment_start', 0))
            if segment_start not in (0, 1):
                raise ValueError('segment_start must be 0 or 1')
            rows.append(dict(timestamp_ns=stamp, x_px=x, y_px=y, tracked=tracked, pen_down=contact,
                             segment_start=segment_start))
    if len(rows) < 2:
        raise ValueError('At least two trajectory rows required')
    return rows


def track_video(video, output, timestamps=None, contacts=None, assume_fps=None, tracker=None):
    sidecar = read_timestamps(timestamps) if timestamps else None
    contact_events = read_contacts(contacts) if contacts else []
    if sidecar is None and (assume_fps is None or not math.isfinite(assume_fps) or not 0 < assume_fps <= 240):
        raise ValueError('Provide --timestamps, or explicitly --assume-fps for constant-frame-rate video')
    if sidecar is not None and assume_fps is not None:
        raise ValueError('Use timestamps or assumed FPS, not both')
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Tracking output exists: {output}')
    capture = cv2.VideoCapture(str(video))
    tracker = tracker or ColorTipTracker()
    rows, event_index, contact = [], 0, -1
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {video}')
        overlay = None
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index = len(rows)
            if sidecar and index >= len(sidecar):
                raise ValueError('Video has more frames than its timestamp sidecar')
            stamp, state, segment_start = sidecar[index] if sidecar else (round(index * 1e9 / assume_fps), -1, 0)
            segment_start = max(segment_start, int(index == 0))
            if contact_events:
                while event_index < len(contact_events) and contact_events[event_index][0] <= stamp:
                    contact = contact_events[event_index][1]
                    segment_start = 1
                    event_index += 1
                state = contact
            observation = tracker.detect(frame)
            point = observation['point']
            rows.append(dict(timestamp_ns=stamp, x_px=point[0] if point else None,
                             y_px=point[1] if point else None, tracked=int(point is not None),
                             pen_down=state, status=observation['status'], marker_area=observation['area'],
                             segment_start=segment_start))
            if overlay is None:
                height, width = frame.shape[:2]
                overlay = np.full_like(frame, 255)
            elif frame.shape[:2] != (height, width):
                raise ValueError('Video dimensions changed within the recording')
            if point:
                color = (50, 140, 20) if state == 1 else (0, 150, 230) if state == -1 else (210, 100, 40)
                cv2.circle(overlay, tuple(np.rint(point).astype(int)), 2, color, -1)
        if len(rows) < 2 or (sidecar and len(rows) != len(sidecar)):
            raise ValueError('Video is too short, truncated, or mismatched with its timestamps')
        rows = motion_rows(rows)
        output.mkdir(parents=True, exist_ok=False)
        with (output / 'trajectory.csv').open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        report = dict(schema_version=1, width=width, height=height, frames=len(rows),
                      video=str(Path(video).resolve()),
                      timestamp_source='sidecar' if sidecar else 'assumed_constant_fps', assumed_fps=assume_fps,
                      contact_source='imported_events' if contact_events else 'frame_sidecar' if sidecar else 'unknown',
                      tracked_fraction=sum(r['tracked'] for r in rows) / len(rows),
                      known_contact_fraction=sum(r['pen_down'] != -1 for r in rows) / len(rows),
                      duration_s=(rows[-1]['timestamp_ns']-rows[0]['timestamp_ns'])/1e9,
                      position_units='video_pixels', speed_units='video_pixels_per_second',
                      direction='degrees clockwise from image +X; not pen tilt',
                      hsv_lower=tracker.lower.tolist(), hsv_upper=tracker.upper.tolist(),
                      warning='Marker centroid is a tip proxy. Missing observations are not interpolated.')
        (output / 'metadata.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        if not cv2.imwrite(str(output / 'tracking_overlay.png'), overlay):
            raise OSError('Could not save tracking overlay')
        return report
    finally:
        capture.release()


def retrack_led(folder, output):
    """Re-detect the LED on saved frames, preserving the live log."""
    from .color_tip import GreenLEDTracker
    tracker = GreenLEDTracker()
    frames = read_timestamps(folder/'frames.csv')
    cap = cv2.VideoCapture(str(folder/'video.avi'))
    try:
        with (output/'led.csv').open('x',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['timestamp_ns','x_px','y_px','status'])
            for stamp,_,_ in frames:
                ok,frame = cap.read()
                if not ok:
                    raise ValueError('Missing video frame for LED tracking')
                hit = tracker.detect(frame)
                writer.writerow([stamp,*(hit['point'] or ('','')),hit['status']])
    finally:
        cap.release()
