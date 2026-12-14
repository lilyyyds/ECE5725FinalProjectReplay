"""Markerless replay timing: watch each ink pixel of the final photo appear in the video.

No pen marker or tracker is needed. The final photo says WHERE the ink is; the video says
WHEN each ink pixel first turned dark and stayed that way. Order, speed, and pauses then
come from real observations, and pen-down is implied by new ink appearing.

Per pixel, in replay-image coordinates:
  paper-like  = close to the clean-paper baseline (first frames of the video)
  ink-like    = darker than the baseline by `threshold` AND close to the final photo
  reveal time = first ink-like sighting since the pixel last looked like clean paper,
                confirmed once ink has been seen in `persist` frames. A hand or pen passing
                over paper returns to paper and is discarded; a hand covering fresh ink
                neither cancels it nor delays it, unless the ink was never seen before
                being covered (then it is timed when first uncovered).
"""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from ..tracking.video import read_timestamps
from .video_timing import validate_homography

WRITING_GAP_S = .15


def _processed_mapping(data, video_size, same_view, homography):
    """Matrix from video pixels to processed replay-image pixels (photo crop + resize)."""
    if same_view == (homography is not None):
        raise ValueError('Choose exactly one of same-view confirmation or a homography')
    if same_view:
        if list(data.get('original_size', [])) != list(video_size):
            raise ValueError('Same-view requires identical video and original photo dimensions')
        matrix = np.eye(3)
    else:
        matrix = validate_homography(homography)
    x, y = data['crop_xywh'][:2]
    sx, sy = data['scale_xy']
    to_processed = np.array([[sx, 0, -x * sx], [0, sy, -y * sy], [0, 0, 1.]])
    return to_processed @ matrix, matrix


def writing_intervals(times, gap=WRITING_GAP_S, min_pixels=3):
    """Group finite reveal times into intervals where new ink kept appearing.

    Groups with fewer than `min_pixels` pixels are ignored as specks (for example ink
    hidden under a resting pen tip); per-pixel timing itself is not changed.
    """
    values = np.sort(times[np.isfinite(times)])
    if not values.size:
        return []
    breaks = np.flatnonzero(np.diff(values) > gap) + 1
    groups = np.split(values, breaks)
    return [[float(g[0]), float(g[-1])] for g in groups if g.size >= min_pixels]


def fill_nearest(reveal, mask, max_px):
    """Give never-observed ink the time of the nearest observed pixel in the same ink component."""
    known = np.isfinite(reveal) & mask
    missing = mask & ~known
    if max_px <= 0 or not missing.any() or not known.any():
        return reveal, 0
    _, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    distance, labels = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)
    lookup_time = np.full(labels.max() + 1, np.inf)
    lookup_comp = np.full(labels.max() + 1, -1)
    lookup_time[labels[ys, xs]] = reveal[ys, xs]
    lookup_comp[labels[ys, xs]] = components[ys, xs]
    nearest = labels[missing]
    ok = (distance[missing] <= max_px) & (lookup_comp[nearest] == components[missing])
    result = reveal.copy()
    target = np.zeros_like(mask)
    target[missing] = ok
    result[target] = lookup_time[nearest[ok]]
    return result, int(ok.sum())


def detect_reveal_times(samples, mask, final_gray, threshold=40, match_tol=60, persist=3, baseline_frames=5):
    """Core detector. `samples` yields (grayscale image in replay coordinates, seconds) pairs."""
    if persist < 1 or baseline_frames < 1 or not 0 < threshold < 255 or not 0 < match_tol <= 255:
        raise ValueError('Invalid ink timing parameters')
    final = final_gray.astype(np.int16)
    candidate = np.full(mask.shape, np.inf)
    first_seen = np.full(mask.shape, np.inf)
    seen = np.zeros(mask.shape, np.int32)
    baseline, warmup, count, last = None, [], 0, None
    for image, stamp in samples:
        count, last = count + 1, stamp
        if baseline is None:
            warmup.append((image.astype(np.int16), stamp))
            if len(warmup) < baseline_frames:
                continue
            baseline = np.median(np.stack([g for g, _ in warmup]), axis=0).astype(np.int16)
            pending = warmup
        else:
            pending = [(image.astype(np.int16), stamp)]
        for gray, when in pending:
            darker = baseline - gray
            paper = np.abs(darker) < threshold / 2
            ink = mask & (darker >= threshold) & (np.abs(gray - final) <= match_tol)
            # Returning to clean paper cancels anything seen so far (hand or pen passed over).
            candidate[paper] = np.inf
            first_seen[paper] = np.inf
            seen[paper] = 0
            first_seen[ink & ~np.isfinite(first_seen)] = when
            seen[ink] += 1
            confirmed = ink & (seen >= persist) & ~np.isfinite(candidate)
            candidate[confirmed] = first_seen[confirmed]
    if baseline is None:
        raise ValueError('Video is shorter than the clean-paper baseline')
    return np.where(mask, candidate, np.inf), count, last


def attach_ink_timing(folder, video, timestamps=None, assume_fps=None, same_view=False, homography=None,
                      threshold=40, match_tol=60, persist=3, baseline_frames=5, fill_px=0.):
    """Write video_timing.npz/json and video_coverage.png for a built replay folder, markerless."""
    folder = Path(folder)
    if (folder / 'video_timing.npz').exists() or (folder / 'video_timing.json').exists():
        raise FileExistsError('Video timing already exists; use a new replay folder')
    if (timestamps is None) == (assume_fps is None):
        raise ValueError('Provide exactly one of timestamps or an assumed FPS')
    if assume_fps is not None and (not math.isfinite(assume_fps) or not 0 < assume_fps <= 240):
        raise ValueError('Assumed FPS must be in 0..240')
    if not math.isfinite(fill_px) or fill_px < 0:
        raise ValueError('Fill distance must be nonnegative')
    data = json.loads((folder / 'strokes.json').read_text(encoding='utf-8'))
    mask = cv2.imread(str(folder / 'ink_mask.png'), cv2.IMREAD_GRAYSCALE)
    final = cv2.imread(str(folder / 'source.png'), cv2.IMREAD_GRAYSCALE)
    if mask is None or final is None:
        raise ValueError('Replay folder is missing source.png or ink_mask.png')
    mask = mask > 0
    if not mask.any():
        raise ValueError('Empty ink mask')
    height, width = mask.shape
    sidecar = read_timestamps(timestamps) if timestamps else None
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f'Cannot open video: {video}')
    video_size = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    to_replay, matrix = _processed_mapping(data, video_size, same_view, homography)
    origin = sidecar[0][0] if sidecar else 0

    def samples():
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if [frame.shape[1], frame.shape[0]] != video_size:
                raise ValueError('Video dimensions changed within the recording')
            if sidecar and index >= len(sidecar):
                raise ValueError('Video has more frames than its timestamp sidecar')
            stamp = (sidecar[index][0] - origin) / 1e9 if sidecar else index / assume_fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Out-of-view replay pixels are filled with white paper, so they never look like ink.
            yield cv2.warpPerspective(gray, to_replay, (width, height), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=255), stamp
            index += 1

    try:
        reveal, count, duration = detect_reveal_times(samples(), mask, final, threshold, match_tol,
                                                      persist, baseline_frames)
    finally:
        capture.release()
    if count < 2 or (sidecar and count != len(sidecar)):
        raise ValueError('Video is too short, truncated, or mismatched with its timestamps')
    observed = np.isfinite(reveal) & mask
    if not observed.any():
        raise ValueError('No ink appeared in the video; check calibration, lighting, and the clean-paper start')
    reveal, filled = fill_nearest(reveal, mask, fill_px)
    covered = np.isfinite(reveal) & mask
    report = dict(schema_version=1, method='markerless_ink_appearance', duration_s=float(duration),
                  frames=count, coverage_fraction=float(observed.sum() / mask.sum()),
                  observed_ink_pixels=int(observed.sum()), filled_ink_pixels=filled,
                  total_ink_pixels=int(mask.sum()),
                  writing_intervals_s=writing_intervals(reveal[covered]),
                  threshold=threshold, match_tolerance=match_tol, persist_frames=persist,
                  baseline_frames=baseline_frames, fill_distance_px=fill_px,
                  timestamp_source='sidecar' if sidecar else 'assumed_constant_fps',
                  video_to_original_photo=matrix.tolist(), video=str(Path(video).resolve()),
                  warning='Ink hidden by the hand is timed when it is first uncovered. '
                          'Unobserved ink remains hidden unless filled.')
    np.savez_compressed(folder / 'video_timing.npz', reveal_times=reveal, duration=np.array(float(duration)))
    (folder / 'video_timing.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    coverage = np.full((height, width, 3), 255, np.uint8)
    coverage[mask & ~covered] = (0, 0, 220)
    coverage[covered & ~observed] = (0, 170, 230)
    coverage[observed] = (30, 130, 30)
    if not cv2.imwrite(str(folder / 'video_coverage.png'), coverage):
        raise OSError('Could not save coverage diagnostic')
    order = np.full((height, width, 3), 255, np.uint8)
    if duration > 0:
        scaled = np.clip(reveal[covered] / duration * 255, 0, 255).astype(np.uint8)
        order[covered] = cv2.applyColorMap(scaled.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    if not cv2.imwrite(str(folder / 'ink_timing_order.png'), order):
        raise OSError('Could not save timing diagnostic')
    return report
