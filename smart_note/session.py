"""Sampling diagnostics and optional local motion timing for ordinary-pen video."""
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .models.dataset import load_imu
from .pipeline import build, save_image, load_engine
from .replay.ink_timing import attach_ink_timing, writing_intervals
from .tracking.video import read_timestamps


def quality(t, target):
    dt = np.diff(t)
    if (not len(dt) or not np.isfinite(t).all() or np.any(dt <= 0)
            or not np.isfinite(target) or target <= 0):
        raise ValueError('Need increasing timestamps and a positive target rate')
    return dict(samples=len(t), target_hz=target, actual_hz=float(1 / dt.mean()),
                span_s=float(t[-1]-t[0]), max_gap_ms=float(dt.max()*1000),
                p95_gap_ms=float(np.percentile(dt, 95)*1000),
                estimated_missing_slots=int(np.maximum(np.rint(dt*target)-1, 0).sum()))


def motion(t, values, output, filtered=None):
    """Dimensionless experimental activity, using SI inputs and a short rotation window."""
    dt = np.diff(t, prepend=t[0])
    accel = values[:, :3]
    delta = np.linalg.norm(np.diff(accel, axis=0, prepend=accel[:1]), axis=1)
    gyro = np.linalg.norm(values[:, 3:], axis=1)
    valid = (dt > 0) & (dt <= .05)
    delta[~valid] = 0
    activity = np.maximum(delta / .4 - .25, 0) + np.maximum(gyro / .5 - .1, 0)
    if filtered is not None:
        speed = np.linalg.norm(filtered['velocity'][:,:2], axis=1)
        activity += np.where(filtered['active'], np.minimum(speed/.1, 2.), 0.)
        activity[t < 1.] = 0.
    activity[~valid] = 0
    # Absolute angular travel, not attitude or heading. Reset after a sampling gap.
    angle = np.cumsum(np.where(valid, (gyro + np.roll(gyro, 1)) * .5 * dt, 0))
    start = np.maximum(np.searchsorted(t, t-.1),
                       np.maximum.accumulate(np.where(valid, 0, np.arange(len(t)))))
    travel = np.degrees(angle - angle[start])
    with output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_ns','accel_change_m_s2','gyro_norm_rad_s',
                         'angular_travel_last_100ms_deg','activity','state','turn_candidate'])
        for i, stamp in enumerate(t):
            state = 'unknown' if not valid[i] else 'moving' if activity[i] > .2 else 'quiet'
            writer.writerow([round(stamp*1e9),delta[i],gyro[i],travel[i],activity[i],
                             state,int(valid[i] and gyro[i] >= 1.)])
    return activity


def analyze(folder, output):
    folder, output = Path(folder), Path(output)
    meta = json.loads((folder/'metadata.json').read_text())
    frames = read_timestamps(folder/'frames.csv')
    video = np.array([stamp for stamp, *_ in frames]) / 1e9
    report = dict(camera=quality(video, meta['nominal_video_fps']),
                  capture_status=meta.get('status'), imu_status=meta.get('imu_status'),
                  fusion=dict(reason='No synchronized IMU recording'))
    signals = None
    if (folder/'imu').exists() or meta.get('imu_enabled'):
        try:
            sensor = json.loads((folder/'imu/metadata.json').read_text())
            t, values = load_imu(folder/'imu/imu.csv')
            report['imu'] = quality(t, sensor['requested_hz'])
            report['imu_status'] = sensor['status']
            filtered = None
            if sensor.get('hold_required'):
                from .imu_processing import reconstruct
                filtered, report['processing'] = reconstruct(
                    t, values, sensor.get('gyro_calibration'), sensor.get('filter_preset','current'),
                    sensor.get('complementary',True))
                values = np.column_stack([filtered['linear'],filtered['gyro']])
                names = ['linear_m_s2','gyro_rad_s','velocity_m_s','position_m']
                header = [f'{name}_{axis}' for name in names for axis in 'xyz']
                with (output/'imu_filtered.csv').open('x',newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['timestamp_ns',*header,'pen_candidate','active'])
                    for i,stamp in enumerate(t):
                        writer.writerow([round(stamp*1e9),*values[i],*filtered['velocity'][i],
                                         *filtered['position'][i],int(filtered['pen'][i]),int(filtered['active'][i])])
            activity = motion(t, values, output/'motion.csv',filtered)
            dt = np.diff(t)
            valid = dt <= .05
            report['motion'] = dict(
                moving_s=float(dt[valid & (activity[1:] > .2)].sum()),
                quiet_s=float(dt[valid & (activity[1:] <= .2)].sum()),
                unknown_s=float(dt[~valid].sum()),
                peak_gyro_rad_s=float(np.linalg.norm(values[:, 3:], axis=1).max()))
            if meta.get('monotonic_origin_ns') is None or sensor.get('monotonic_origin_ns') != meta['monotonic_origin_ns']:
                raise ValueError('Clock origin mismatch or missing origin')
            overlap = max(0., min(video[-1], t[-1])-max(video[0], t[0]))
            report['sync'] = dict(first_imu_minus_camera_ms=float((t[0]-video[0])*1000),
                                  overlap_s=float(overlap))
            if sensor['status'] != 'completed' or meta.get('imu_status') in ('worker_still_stopping','sensor_error','error'):
                raise ValueError('Incomplete IMU recording')
            if overlap <= 0:
                raise ValueError('No timestamp overlap')
            signals = t-video[0], activity
            report['fusion'] = dict(ready=True)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            report['fusion'] = dict(reason=str(exc))
    return report, signals


def refine(times, t, activity):
    """Spread simultaneous ink along local growth, constrained by nearby video anchors."""
    result = times.copy()
    ys, xs = np.nonzero(np.isfinite(times))
    order = np.argsort(times[ys, xs])
    stamps = times[ys[order], xs[order]]
    groups = np.split(order, np.flatnonzero(np.diff(stamps)) + 1)
    for group in groups:
        if len(group) < 3:
            continue
        y, x = ys[group], xs[group]
        end = times[y[0], x[0]]
        top, left = max(0, y.min()-1), max(0, x.min()-1)
        patch = times[top:y.max()+2, left:x.max()+2]
        count, labels, stats, _ = cv2.connectedComponentsWithStats((patch == end).astype('uint8'))
        for index in range(1, count):
            a, b, w, h, area = stats[index]
            if area < 3:
                continue
            roi = np.s_[max(0,b-1):b+h+1, max(0,a-1):a+w+1]
            blob = labels[roi] == index
            borders = cv2.dilate(blob.astype('uint8'), np.ones((3,3),'uint8')).astype(bool)
            earlier = borders & (patch[roi] < end)
            if not earlier.any():
                continue
            begin = patch[roi][earlier].max()
            if end-begin > .15 or begin < t[0] or end > t[-1]:
                continue
            i = max(0, t.searchsorted(begin, side='right')-1)
            j = t.searchsorted(end)
            if j-i < 2 or np.diff(t[i:j+1]).max() > .05:
                continue
            grid = np.unique(np.r_[begin, t[i+1:j], end])
            signal = np.interp(grid, t, activity)
            if signal.max() <= .2:
                continue
            weights = np.cumsum((signal[:-1]+signal[1:]) * .5 * np.diff(grid))
            if weights[-1] <= 0:
                continue
            seeds = earlier & (patch[roi] == begin)
            distance = cv2.distanceTransform((~seeds).astype('uint8'), cv2.DIST_L2, 5)[blob]
            if distance.max() == distance.min():
                continue
            progress = np.r_[0., weights / weights[-1]]
            # Blend with video timing to limit speculative changes to half the interval.
            inferred = np.interp(distance/distance.max(), progress, grid)
            result[top:y.max()+2, left:x.max()+2][roi][blob] = .5*(end+inferred)
    return result


def save_report(path, report):
    # Write a temporary file and rename it, so an interrupted run never leaves half a file.
    path = Path(path)
    text = json.dumps(report, indent=2, allow_nan=False)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def changed_ink(photo, movie, meta, output, report):
    """Find new dark marks even when the starting page already contains ink."""
    final = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
    if final is None:
        raise ValueError('Final photo unavailable')
    if 'page_before' in meta and 'page_after' in meta:
        paper,after = [cv2.imread(str(movie.parent/meta[key]),cv2.IMREAD_GRAYSCALE)
                       for key in ('page_before','page_after')]
        if any(frame is None or frame.shape != final.shape for frame in (paper,after)):
            raise ValueError('Page reference missing or mismatched')
    else:
        # Older recordings have only an MJPEG video and a final still.
        capture = cv2.VideoCapture(str(movie))
        initial = []
        try:
            for _ in range(5):
                ok, frame = capture.read()
                if not ok or frame.shape[:2] != final.shape:
                    raise ValueError('Missing starting page frames')
                initial.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
        finally:
            capture.release()
        paper = np.median(initial,axis=0).astype(np.uint8)
        after = final
    from .vision.page_change import ink_contrast, register_page, recover_strokes
    after = np.maximum(after,final)
    paper,stats = register_page(paper,after)
    report['page_comparison'] = stats
    save_image(output/'aligned_before.png',paper)
    # A sharper or darker copy of existing ink is still the same writing.
    existing = cv2.dilate(ink_contrast(paper),np.ones((3,3),np.uint8)) >= 14
    if stats['original_ink_pixels'] >= 80 and stats['overlap_after'] < .45:
        raise ValueError('Page alignment failed')
    exposure = int(np.median(paper.astype(np.int16)-after))
    prior = cv2.erode(paper,np.ones((3,3),np.uint8))
    delta = prior.astype(np.int16)-after-exposure
    delta[existing] = 0
    save_image(output/'new_ink_difference.png',np.clip(delta,0,255).astype(np.uint8))
    local = cv2.GaussianBlur(after,(0,0),7).astype(np.int16)-after
    changed = (delta >= 17) & ((local >= 7) | (delta >= 75))
    # Ink is on paper: the edge of a dark object that moved a little (a sleeve,
    # the desk, the stand) is not writing.
    shade = np.minimum(cv2.GaussianBlur(paper,(0,0),7),cv2.GaussianBlur(after,(0,0),7))
    off_paper = cv2.dilate((shade < .6*np.median(after)).astype(np.uint8),np.ones((15,15),np.uint8)) > 0
    report['off_paper_fraction'] = round(float(off_paper.mean()),3)
    changed &= ~off_paper
    core,mask = recover_strokes(paper,after,changed,stats['overlap_before'] < .9)
    report['ink_pixels'] = int(mask.sum())
    if mask.sum() < 8:
        raise ValueError('No new ink detected')
    if mask.mean() >= .25:
        raise ValueError('Too much page change')
    return core,mask


def process(folder, output, ocr='auto', retrack=False, use_led=True, observed=False):
    folder, output = Path(folder), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report, signals = analyze(folder, output)
    save_report(output/'quality.json', report)
    meta = json.loads((folder/'metadata.json').read_text())
    if not meta.get('latest_photo'):
        raise ValueError('No final photo saved in this session')
    image, video, fused = (output/name for name in ('image','video','fused'))
    photo = folder/meta['latest_photo']
    try:
        core,mask = changed_ink(photo,folder/'video.avi',meta,output,report)
    except ValueError as exc:
        report.update(ink_error=str(exc))
        save_report(output/'quality.json',report)
        raise
    report['ink_source'] = 'new_dark_pixels'
    from .ocr import transcribe
    report['ocr'] = transcribe(output,core,folder/meta.get('page_after',meta['latest_photo']),ocr,expanded=mask)
    data = build(photo, image, continuous=True, threshold='adaptive', min_area=5, ink_mask=mask)
    from .replay.handwriting import read_led, stroke_timing, estimate_line
    from .replay.pacing import imu_window, image_pacing, map_order
    offset = read_timestamps(folder/'frames.csv')[0][0]/1e9
    taps = [stamp-offset for stamp in report.get('processing',{}).get('tap_times_s',[])]
    window = imu_window(signals,taps,report['camera']['span_s'])
    report['image'] = data['studio_pacing'] = image_pacing(data['strokes'],window)
    save_report(image/'strokes.json',data)
    engine = load_engine(image)
    ink = engine.mask
    order = engine.reveal_times
    report['preferred_mode'] = 'image'

    # Build the complete IMU replay before reading either video timing or LED data.
    if window is not None:
        grid,progress,details = window
        paced = map_order(ink,order,grid,progress)
        shutil.copytree(image,fused)
        np.savez_compressed(fused/'video_timing.npz',reveal_times=paced,
                            estimated_mask=ink,duration=details['end_s'])
        report['fusion'] = dict(**details,method='image_imu_activity',
            estimated_pixels=int(ink.sum()),uses_led=False,
            warning='All times are estimates from motion. Order comes from the image.')
        report['preferred_mode'] = 'fused'
    elif signals is not None:
        report['fusion'] = dict(reason='No sustained usable IMU motion')

    led = None
    if use_led and (retrack or meta.get('direction_marker')=='green_led'):
        try:
            if retrack:
                from .tracking.video import retrack_led
                retrack_led(folder,output)
            led = read_led(output if retrack else folder)
            frame_clock = np.array([r[0] for r in read_timestamps(folder/'frames.csv')])/1e9
            if (len(led)!=len(frame_clock) or np.any(np.diff(led[:,0])<=0)
                    or not np.allclose(led[:,0],frame_clock-offset,rtol=0,atol=1e-6)):
                raise ValueError('LED frame count or timestamps invalid')
            report['led_source'] = 'retracked_video' if retrack else 'live'
        except (OSError,IndexError,ValueError,KeyError,TypeError) as exc:
            led = None
            report['led_error'] = str(exc)
    if led is not None:
        report['led_coverage'] = float(np.isfinite(led[:,1]).mean())
    if window is not None and led is not None and (output/'imu_filtered.csv').exists():
        from .replay.tip_fusion import process_tip
        try:
            report['fusion'] = process_tip(output, led, offset, ink, window, report.get('ocr'), folder/'video.avi', taps=taps)
        except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            report['fusion']['tip_fallback_reason'] = str(exc)

    shutil.copytree(image,video)
    try:
        info = attach_ink_timing(video,folder/'video.avi',folder/'frames.csv',
                                 same_view=True,threshold=17)
    except (ValueError,OSError) as exc:
        report.update(video_coverage=0.,timing_error=str(exc))
        if window is not None:
            report['fusion']['without_video_time'] = int(ink.sum())
            save_report(fused/'video_timing.json',report['fusion'])
        save_report(output/'quality.json',report)
        return report
    report['video_coverage'] = info['coverage_fraction']
    if window is None and info['coverage_fraction']>=.55:
        report['preferred_mode'] = 'video'
    with np.load(video/'video_timing.npz',allow_pickle=False) as arrays:
        times = arrays['reveal_times']
    # Video remains an independent comparison, with missing observations hidden.
    playback,_ = stroke_timing(times,data['strokes'],ink)
    np.savez_compressed(video/'video_timing.npz',reveal_times=times,
                        stroke_times=playback,duration=info['duration_s'])
    info['playback'] = 'Centerline timing in stroke_times. Original observations in reveal_times.'
    save_report(video/'video_timing.json',info)
    if window is not None:
        report['fusion']['without_video_time'] = int((ink & ~np.isfinite(times)).sum())
        save_report(fused/'video_timing.json',report['fusion'])

    if window is not None and led is not None and taps:
        # Use the same tap bounds as Fused so approach and withdrawal are
        # not mistaken for LED travel across the line.
        start,end = grid[0],grid[-1]
        bounded = led[(led[:,0]>=start)&(led[:,0]<=end)]
        estimate = estimate_line(bounded,signals,[v for v in taps if start<=v<=end+.05],
                                 ink,order,times)
        if estimate is not None:
            inferred,details = estimate
            estimated = output/'estimated'
            shutil.copytree(image,estimated)
            np.savez_compressed(estimated/'video_timing.npz',reveal_times=inferred,
                                estimated_mask=ink,duration=details['end_s'])
            active = (led[:,0]>=details['start_s']) & (led[:,0]<=details['end_s'])
            details['led_frames'] = int(active.sum())
            details['led_detected'] = int(np.isfinite(led[active,1]).sum())
            save_report(estimated/'video_timing.json',details)
            report['estimated'] = details
            if report['fusion'].get('method') != 'led_gyro_tip' and 'tip_fallback_reason' not in report['fusion']:
                report['preferred_mode'] = 'estimated'
    seen = None
    if observed:
        # Slow on a Pi (minutes per take); off unless asked for.
        seen = observe(folder, output, report, use_led)
    sound = hear(folder, report)
    if led is not None and use_led:
        # Kept for the video pass (add_observed), which runs Traced again with brackets.
        np.savez_compressed(output/VIDEO_INPUTS, led=led, ink=ink, offset=offset)
        traced(folder, output, report, led, ink, offset, seen, sound)
    save_report(output/'quality.json',report)
    return report


VIDEO_STATUS = 'observed_status.json'
VIDEO_INPUTS = 'traced_inputs.npz'


def mark_video(output, **status):
    save_report(Path(output)/VIDEO_STATUS, status)


def _alive(pid):
    import os
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)    # our own child: reap it if it ended
        return done == 0
    except ChildProcessError:
        pass
    except OSError:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def video_status(output):
    """State of the background video pass: None, or a dict whose state is
    running, done, error or stopped (the process went away without finishing)."""
    import time
    try:
        status = json.loads((Path(output)/VIDEO_STATUS).read_text())
    except (OSError, ValueError):
        return None
    if status.get('state') == 'running':
        pid = status.get('pid')
        lost = (not _alive(pid)) if pid else time.time() - status.get('started', 0) > 60
        if lost:
            status['state'] = 'stopped'
    return status


class _deferred_stop:
    """Hold SIGTERM while the replay on screen is rewritten; it lands after."""
    def __enter__(self):
        import signal
        self.mask = (signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
                     if hasattr(signal, 'pthread_sigmask') else None)

    def __exit__(self, *exc):
        import signal
        if self.mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, self.mask)


# Everything the background video pass writes. The first pass (quality.json,
# traced/, VIDEO_INPUTS) and the raw video are not in it.
VIDEO_OUTPUTS = ('observed', 'observed.log', VIDEO_STATUS)


def stop_video(output, wait=30.):
    """Stop the background video pass and delete what it wrote, leaving the
    replay of the first pass as it was; process-video can run it again later.
    Returns True when stopped and deleted, False when it had finished first
    (its results stay), None when it would not stop."""
    import os
    import signal
    import time
    output = Path(output)
    status = video_status(output) or {}
    if status.get('state') == 'done':
        return False
    pid = status.get('pid') if status.get('state') == 'running' else None
    if pid:
        try:
            # Its own session (start_video_job): stop its whole process group.
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        end = time.time() + wait
        while _alive(pid) and time.time() < end:
            time.sleep(.05)
        if _alive(pid):
            return None
    if (video_status(output) or {}).get('state') == 'done':
        return False
    for name in VIDEO_OUTPUTS:
        path = output/name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()
    return True


def add_observed(folder, output):
    """Second pass, run in the background while the replay is already on screen:
    Observed from the video, then Traced again with the video brackets. Slow on
    a Pi (minutes). Progress goes to observed_status.json; quality.json is
    replaced only at the end."""
    import os
    import time
    folder, output = Path(folder), Path(output)
    started = time.time()
    mark_video(output, state='running', started=started, pid=os.getpid())
    try:
        report = json.loads((output/'quality.json').read_text())
        inputs = np.load(output/VIDEO_INPUTS)
        before, preferred = report.get('traced'), report.get('preferred_mode')
        seen = observe(folder, output, report, True)
        # Traced is rewritten in place from here: a stop (stop_video) waits for it.
        with _deferred_stop():
            sound = hear(folder, report)
            traced(folder, output, report, inputs['led'], inputs['ink'], float(inputs['offset']), seen, sound)
            if 'error' in report['traced'] and before and 'error' not in before:
                # Keep the replay already on screen rather than lose Traced.
                report['traced'] = dict(before, video_error=report['traced']['error'])
                if preferred == 'traced':
                    report['preferred_mode'] = 'traced'
            save_report(output/'quality.json', report)
    except Exception as exc:
        mark_video(output, state='error', started=started, error=f'{type(exc).__name__}: {exc}')
        raise
    observed = report.get('observed', {})
    mark_video(output, state='error' if 'error' in observed else 'done', started=started,
               seconds=time.time() - started, error=observed.get('error'))
    return report


def hear(folder, report):
    """Pen-on-paper sound from the take's microphone recording, if it has one."""
    from .audio_contact import load_sound
    try:
        sound = load_sound(folder)
    except (ValueError, OSError, KeyError) as exc:
        report['audio'] = dict(error=str(exc))
        return None
    if sound is not None:
        report['audio'] = sound['info']
    return sound


MIN_HEARD_SHARE = .25   # the mic must hear the pen along this share of its path to be used


def traced(folder, output, report, led, ink, offset, seen=None, sound=None):
    """Traced mode: the measured pen path matched onto the ink centreline.

    Tip path: LED + gyro from Fused when it succeeded (about 100 Hz), otherwise the
    LED alone with the LED-to-tip offset that best fits the ink. With Observed,
    the video brackets forbid writing ink that is still blank, and its times
    replace ink the path never reached. With a microphone recording, hearing
    the pen on the paper marks when it writes.
    """
    from .replay.trace import trace, global_offset
    from .replay.observed import compress_pauses
    from .replay.ink_timing import fill_nearest
    try:
        tip_file = output/'fused'/'tip.csv'
        if report.get('fusion',{}).get('method') == 'led_gyro_tip' and tip_file.exists():
            rows = np.genfromtxt(tip_file, delimiter=',', names=True)
            t, tip, source = rows['time_s'], np.column_stack([rows['tip_x'], rows['tip_y']]), 'led_gyro'
        else:
            points = seen['led'] if seen is not None else led
            shift, _ = global_offset(points[:,1:], ink)
            t, tip, source = points[:,0], points[:,1:] + shift, 'led'
        brackets = (seen['lower'], seen['upper'], seen['xy']) if seen is not None else (None, None, None)
        prior, heard_share = None, None
        if sound is not None:
            from .audio_contact import contact_from_sound
            prior = contact_from_sound(t, sound)
            heard_share = float(np.mean(np.nan_to_num(prior) >= .5))
            # A microphone far from the page hears only a few taps (takes 25-28:
            # 1-10% of the pen path, against 56-79% with the mic clipped to the
            # pen). Its silence would then say the pen never wrote, and nearly
            # all ink would be filled in at once: use it only when it hears the writing.
            if heard_share < MIN_HEARD_SHARE:
                prior = None
        times, info, extra = trace(t, tip, ink, *brackets, sound=prior)
    except (ValueError, OSError, KeyError, IndexError, cv2.error) as exc:
        report['traced'] = dict(error=str(exc))
        return
    info['tip_source'] = source
    info['mic'] = prior is not None
    info['mic_heard_share'] = heard_share
    if seen is not None:
        # Ink the path never reached, or reached while the video still shows
        # blank paper, keeps the time the video saw it appear.
        lower = np.full(ink.shape, -np.inf)
        upper = np.full(ink.shape, np.inf)
        ys, xs = seen['xy'][:,1].astype(int), seen['xy'][:,0].astype(int)
        lower[ys, xs] = np.where(np.isfinite(seen['lower']), seen['lower'], -np.inf)
        upper[ys, xs] = np.where(np.isfinite(seen['upper']), seen['upper'], np.inf)
        # Written before the video saw blank paper, or long after it already
        # saw the ink (the hand passing over it on the way out), or reached only
        # while the pen was silent (moving over the page, take 24's "Yeah").
        wrong = ink & (~np.isfinite(times) | (times < lower - .5) | (times > upper + 1.) | extra['silent'])
        times = np.where(wrong, seen['reveal'], times)
        info['video_replaced_fraction'] = float(wrong.sum() / max(ink.sum(), 1))
    times, _ = fill_nearest(np.where(ink, times, np.inf), ink, 40.)
    late = ink & ~np.isfinite(times)
    info['untimed_fraction'] = float(late.sum() / max(ink.sum(), 1))
    if late.all():
        report['traced'] = dict(error='No ink could be timed')
        return
    times[late] = np.nanmax(np.where(np.isfinite(times), times, np.nan))
    # Built aside and swapped in: the replay screen may be showing the old one.
    out, new, old = output/'traced', output/'traced.new', output/'traced.old'
    for stale in (new, old):
        if stale.exists():
            shutil.rmtree(stale)
    shutil.copytree(output/'image', new)
    playback, duration = compress_pauses(times, ink)
    info['playback_s'] = duration
    np.savez_compressed(new/'video_timing.npz', reveal_times=playback, duration=duration,
                        measured_times=np.where(ink, times, np.inf))
    save_report(new/'video_timing.json', info)
    if out.exists():
        out.rename(old)
    new.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    report['traced'] = info
    if info['reached_fraction'] >= .3:
        report['preferred_mode'] = 'traced'


def observe(folder, output, report, use_led=True):
    """Observed mode: ink timing from registered video frames, refined by the LED."""
    from .replay.observed import observed_timing
    try:
        reveal, info, extra = observed_timing(folder, output, output/'observed', use_led=use_led)
    except (ValueError, OSError, cv2.error) as exc:
        report['observed'] = dict(error=str(exc))
        return None
    report['observed'] = info
    # Prefer it when the paper could be followed through most of the recording
    # and the IMU, an independent sensor, does not contradict its timing.
    check = info.get('imu_check') or {}
    imu_ok = check.get('ratio') is None or check['ratio'] >= .8
    if info['registered_fraction'] >= .6 and info['visible_fraction'] >= .9 and imu_ok:
        report['preferred_mode'] = 'observed'
    return dict(extra, reveal=reveal)
