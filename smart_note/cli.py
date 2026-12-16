"""Command-line entry points for capture, reconstruction, replay, and learning."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from .pipeline import build, load_engine, export_frames, save_image


def parser():
    root = argparse.ArgumentParser(description='Original handwriting reconstruction and replay')
    commands = root.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo', help='Generate clearly labeled synthetic handwriting and a replay')
    demo.add_argument('--out', type=Path, default=Path('data/demo'))
    image = commands.add_parser('build', help='Extract original ink and candidate stroke paths')
    image.add_argument('photo', type=Path)
    image.add_argument('--out', type=Path, required=True)
    image.add_argument('--crop', nargs=4, type=int, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    image.add_argument('--threshold', choices=['otsu', 'adaptive'], default='otsu')
    image.add_argument('--min-area', type=int, default=8)
    image.add_argument('--max-size', type=int, default=1200)
    replay = commands.add_parser('replay', help='Open a prepared replay with touch controls')
    replay.add_argument('folder', type=Path)
    replay.add_argument('--duration', type=float)
    replay.add_argument('--imu', type=Path, help='Optional motion-activity timing heuristic')
    ui = commands.add_parser('ui', help='Record, capture, build, and replay on desktop or PiTFT')
    ui.add_argument('--folder', type=Path)
    ui.add_argument('--data-root', type=Path, default=Path('data'))
    ui.add_argument('--camera', choices=['picamera2', 'opencv'], default='picamera2')
    ui.add_argument('--session-id', default='session_01')
    ui.add_argument('--address', type=lambda s: int(s, 0), choices=[0x6A, 0x6B], default=0x6A)
    for p in (ui, replay):
        p.add_argument('--size', nargs=2, type=int, default=[320, 240], metavar=('WIDTH', 'HEIGHT'))
        p.add_argument('--fullscreen', action='store_true')
    export = commands.add_parser('export', help='Export replay PNG frames without a display')
    export.add_argument('folder', type=Path)
    export.add_argument('--out', type=Path, required=True)
    export.add_argument('--duration', type=float)
    export.add_argument('--fps', type=int, default=15)
    export.add_argument('--imu', type=Path)
    order = commands.add_parser('order', help='Update stroke order/direction in a prepared replay')
    order.add_argument('folder', type=Path)
    order.add_argument('--ids', nargs='+', type=int, required=True)
    order.add_argument('--reverse', nargs='*', type=int, default=[])
    record = commands.add_parser('record', help='Record an ISM330DHCX session; Ctrl+C saves it')
    record.add_argument('--out', type=Path, required=True)
    record.add_argument('--hz', type=float, default=100.)
    record.add_argument('--seconds', type=float, default=0.)
    record.add_argument('--label', default='')
    record.add_argument('--session-id', required=True)
    record.add_argument('--address', type=lambda s: int(s, 0), choices=[0x6A, 0x6B], default=0x6A)
    photo = commands.add_parser('photo', help='Capture a still image')
    photo.add_argument('--out', type=Path, required=True)
    photo.add_argument('--backend', choices=['picamera2', 'opencv'], default='picamera2')
    photo.add_argument('--device', type=int, default=0)
    truth = commands.add_parser('ground-truth', help='Record absolute tablet/pointer coordinates with the IMU')
    truth.add_argument('--out', type=Path, required=True)
    truth.add_argument('--mm-per-pixel', type=float, required=True)
    truth.add_argument('--session-id', required=True)
    truth.add_argument('--label', default='')
    truth.add_argument('--address', type=lambda s: int(s, 0), choices=[0x6A, 0x6B], default=0x6A)
    train = commands.add_parser('train', help='Train an optional CNN using paired ground-truth sessions')
    train.add_argument('dataset', type=Path)
    train.add_argument('--out', type=Path, required=True)
    train.add_argument('--validation-sessions', nargs='+', required=True)
    train.add_argument('--epochs', type=int, default=50)
    train.add_argument('--hz', type=float, default=100.)
    prediction = commands.add_parser('predict', help='Predict a relative trajectory from IMU data')
    prediction.add_argument('imu', type=Path)
    prediction.add_argument('--model', type=Path, required=True)
    prediction.add_argument('--out', type=Path, required=True)
    align = commands.add_parser('align', help='Experimentally reorder image paths from calibrated predictions')
    align.add_argument('folder', type=Path)
    align.add_argument('--prediction', type=Path, required=True)
    align.add_argument('--affine', type=Path, required=True, help='JSON 2x3 matrix: predicted mm to processed image pixels')
    evaluate = commands.add_parser('evaluate', help='Compare a prediction to synchronized ground truth')
    evaluate.add_argument('prediction', type=Path)
    evaluate.add_argument('--truth', type=Path, required=True)
    evaluate.add_argument('--out', type=Path, required=True)
    video_demo = commands.add_parser('video-demo', help='Generate and process a synthetic no-learning video experiment')
    video_demo.add_argument('--out', type=Path, required=True)
    video_demo.add_argument('--markerless', action='store_true',
                            help='Use an ordinary pen (no marker) and time the replay from ink appearance')
    video = commands.add_parser('record-video', help='Record video, contact labels, final photo, and optional IMU')
    video.add_argument('--out', type=Path, required=True)
    video.add_argument('--backend', choices=['picamera2','opencv'], default='picamera2')
    video.add_argument('--device', type=int, default=0)
    video.add_argument('--camera-size', nargs=2, type=int, default=[640,480])
    video.add_argument('--display-size', nargs=2, type=int, default=[640,480])
    video.add_argument('--fps', type=float, default=30.)
    video.add_argument('--with-imu', action='store_true')
    video.add_argument('--session-id', default='video_round_01')
    video.add_argument('--address', type=lambda s:int(s,0), choices=[0x6A,0x6B], default=0x6A)
    tracking = commands.add_parser('track-video', help='Track a colored tip marker and compute image-plane motion')
    tracking.add_argument('video', type=Path)
    tracking.add_argument('--out', type=Path, required=True)
    times = tracking.add_mutually_exclusive_group(required=True)
    times.add_argument('--timestamps', type=Path)
    times.add_argument('--assume-fps', type=float)
    tracking.add_argument('--contacts', type=Path, help='Optional timestamp_ns,pen_down event CSV')
    for item in (video,tracking):
        item.add_argument('--hsv-lower', nargs=3, type=int, default=[35,80,60])
        item.add_argument('--hsv-upper', nargs=3, type=int, default=[85,255,255])
        item.add_argument('--min-marker-area', type=int, default=12)
        item.add_argument('--max-marker-area', type=int, default=2000)
        item.add_argument('--max-jump', type=float, default=60.)
    observed = commands.add_parser('video-replay', help='Attach observed video timing to a prepared photo replay')
    observed.add_argument('folder', type=Path)
    observed.add_argument('--tracking', type=Path, required=True)
    mapping = observed.add_mutually_exclusive_group(required=True)
    mapping.add_argument('--same-view', action='store_true')
    mapping.add_argument('--homography', type=Path, help='JSON 3x3 matrix from video to original photo')
    observed.add_argument('--radius', type=float, default=4.)
    observed.add_argument('--max-gap', type=float, default=.15)
    ink = commands.add_parser('ink-replay', help='Markerless: time a prepared photo replay from when ink appears in the video')
    ink.add_argument('folder', type=Path)
    ink.add_argument('--video', type=Path, required=True)
    ink_times = ink.add_mutually_exclusive_group(required=True)
    ink_times.add_argument('--timestamps', type=Path)
    ink_times.add_argument('--assume-fps', type=float)
    ink_mapping = ink.add_mutually_exclusive_group(required=True)
    ink_mapping.add_argument('--same-view', action='store_true')
    ink_mapping.add_argument('--homography', type=Path, help='JSON 3x3 matrix from video to original photo')
    ink.add_argument('--threshold', type=int, default=40, help='Gray levels darker than clean paper to count as ink')
    ink.add_argument('--match-tol', type=int, default=60, help='Maximum gray difference from the final photo')
    ink.add_argument('--persist', type=int, default=3, help='Frames ink must stay visible to be accepted')
    ink.add_argument('--baseline-frames', type=int, default=5, help='Clean-paper frames at the start of the video')
    ink.add_argument('--fill', type=float, default=0., help='Fill unobserved ink from neighbors within N pixels')
    calibration = commands.add_parser('calibrate-video', help='Fit homography from four matching paper corners')
    calibration.add_argument('--points', type=Path, required=True)
    calibration.add_argument('--out', type=Path, required=True)
    studio = commands.add_parser('studio', help='Capture ordinary handwriting, process and compare on screen')
    studio.add_argument('--out', type=Path, help='First recording directory, defaults to a unique folder in data')
    studio.add_argument('--backend', choices=['picamera2','opencv'], default='picamera2')
    studio.add_argument('--device', type=int, default=0)
    studio.add_argument('--with-imu', action='store_true')
    studio.add_argument('--green-led', action='store_true', help='Track a green pen LED for tip replay with --with-imu')
    studio.add_argument('--imu-filter', choices=['current','light','strong','lowpass_only'], default='current')
    studio.add_argument('--gyro-only', action='store_true', help='Disable accelerometer tilt correction')
    studio.add_argument('--address', type=lambda s:int(s,0), choices=[0x6A,0x6B], default=0x6A)
    studio.add_argument('--mic', default='auto', metavar='DEVICE',
                        help='Microphone that hears the pen on the paper: auto (first USB capture card; '
                             'default), off, or an ALSA device such as plughw:2,0')
    studio.add_argument('--fullscreen', action='store_true')
    studio.add_argument('--size', nargs=2, type=int, default=[320,240])
    studio.add_argument('--touch-device', default='auto', help='auto, sdl, or /dev/input/eventN')
    studio.add_argument('--touch-rotation', type=int, choices=[0,90,180,270], default=270)
    studio.add_argument('--no-gpio', action='store_true')
    studio.add_argument('--input-test', action='store_true', help='Check touch and GPIO without recording')
    studio.add_argument('--all-modes', action='store_true',
                        help='List every replay mode (Traced, Observed and the earlier methods too) and run '
                             'the background video pass. Default: Fused, Photo, Text and IMU only')
    def focus_mode(value):
        value = value.lower()
        if value in ('auto','continuous','off'):
            return value
        try:
            if 0 <= float(value) <= 32:
                return value
        except ValueError:
            pass
        raise argparse.ArgumentTypeError('use auto, continuous, off, or dioptres 0..32')
    for command in (studio, video):
        command.add_argument('--focus', default='auto', metavar='MODE', type=focus_mode,
                             help='auto (scan once, then hold; default), continuous, off, or a lens '
                                  'position in dioptres = 1 / distance in metres, e.g. 4 for 25 cm')
        command.add_argument('--exposure', choices=('lock','auto'), default='lock',
                             help='lock exposure and white balance when recording starts (default) or leave auto')
    tipcal = commands.add_parser('calibrate-tip',
        help='Fit the LED-to-tip offset again from a saved tipcal_* folder (Studio TIP button)')
    tipcal.add_argument('session', type=Path)
    tipcal.add_argument('--save', type=Path,
                        help='Where to store it (default: tip_calibration.json next to SESSION)')
    studio.add_argument('--open', type=Path, metavar='SESSION',
                        help='Show an already processed recording (e.g. data/writing_000009) without recording')
    imutip = commands.add_parser('imu-tip',
        help='Where the IMU sits relative to the pen tip, from the IMU alone: hold the tip on a point and circle the pen')
    imutip.add_argument('--seconds', type=float, default=6., help='Seconds of circling (default 6)')
    imutip.add_argument('--address', type=lambda s: int(s, 0), choices=[0x6A, 0x6B], default=0x6A)
    imutip.add_argument('--out', type=Path, help='Recording folder (default data/imutip_YYYYMMDD_HHMMSS)')
    imutip.add_argument('--refit', type=Path, metavar='FOLDER', help='Fit a saved imu-tip recording again')
    launcher = commands.add_parser('launcher',
        help='Wait on the PiTFT; holding a button starts a Studio recording, again after every exit')
    launcher.add_argument('--pin', type=int, choices=[17, 22, 23, 27], default=17,
                          help='BCM button to hold (default 17, Start in the Studio preview)')
    launcher.add_argument('--hold', type=float, default=2., help='Seconds to hold it (default 2)')
    launcher.add_argument('--fullscreen', action='store_true', help='Waiting screen full screen')
    launcher.add_argument('--size', nargs=2, type=int, default=[320, 240])
    launcher.add_argument('--no-screen', action='store_true', help='Draw no waiting screen, only watch the button')
    launcher.add_argument('studio_args', nargs=argparse.REMAINDER,
                          help='Studio options after --, default: --fullscreen --green-led --with-imu')
    process = commands.add_parser('process-session', help='Analyze and compare a saved fixed-camera session')
    for command in (studio,process):
        command.add_argument('--ocr', choices=('auto','on','off'),default='auto',
                             help='Read a handwritten line using RapidOCR when installed')
        # Studio builds Observed by default, in the background once the replay is
        # on screen: its video brackets keep Traced honest where the LED is hidden.
        command.add_argument('--observed', action=argparse.BooleanOptionalAction,
                             default=None if command is studio else False,
                             help='Build the Observed mode from the video (minutes on a Pi). Studio: in the '
                                  'background after the replay appears, by default only with --all-modes')
    led_mode = process.add_mutually_exclusive_group()
    led_mode.add_argument('--no-led',action='store_true',help='Ignore the LED log for an IMU-only comparison')
    led_mode.add_argument('--retrack-led',action='store_true',help='Detect the LED again from saved video')
    process.add_argument('session', type=Path)
    process.add_argument('--out', type=Path, required=True)
    video_pass = commands.add_parser('process-video',
        help='Add Observed (and Traced with video) to a processed take; Studio runs this in the background')
    video_pass.add_argument('session', type=Path)
    video_pass.add_argument('--out', type=Path, help='Processed results folder (default: SESSION/results)')
    observed_cmd = commands.add_parser('observed-replay',
        help='Add the Observed mode (registered video ink timing + LED) to a processed session')
    observed_cmd.add_argument('session', type=Path)
    observed_cmd.add_argument('--results', type=Path, help='Processed results folder (default: SESSION/results)')
    observed_cmd.add_argument('--no-led', action='store_true')
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == 'studio':
            from .studio import studio
            studio(args)
        elif args.command == 'imu-tip':
            from . import imu_tip
            if args.refit:
                result = imu_tip.calibrate_folder(args.refit)
                imu_tip.save(result, args.refit/imu_tip.FILE)
            else:
                from .capture.record_imu import ISM330Reader
                sensor = ISM330Reader(args.address)
                try:
                    result = imu_tip.record(args, sensor.read)
                finally:
                    sensor.close()
            print(json.dumps(result, indent=2))
            print(imu_tip.summary(result))
            return 0 if result['ok'] else 1
        elif args.command == 'launcher':
            from .launcher import launch
            return launch(args)
        elif args.command == 'calibrate-tip':
            from . import tip_calibration
            result = tip_calibration.calibrate_session(args.session)
            target = args.save or args.session.parent/tip_calibration.FILE
            tip_calibration.save(result, target)
            print(json.dumps(result, indent=2))
            print(tip_calibration.summary(result))
            print(f'Saved {target}')
        elif args.command == 'process-session':
            from .session import process
            print(json.dumps(process(args.session, args.out, ocr=args.ocr, retrack=args.retrack_led, use_led=not args.no_led,
                                     observed=args.observed), indent=2))
        elif args.command == 'process-video':
            import os
            os.nice(10)              # the replay screen and any new recording come first
            cv2.setNumThreads(1)
            from .session import add_observed
            report = add_observed(args.session, args.out or args.session/'results')
            print(json.dumps({k: report.get(k) for k in ('observed', 'traced', 'preferred_mode')}, indent=2))
        elif args.command == 'observed-replay':
            from .replay.observed import observed_timing
            results = args.results or args.session/'results'
            _, info, _ = observed_timing(args.session, results, results/'observed', use_led=not args.no_led)
            report = json.loads((results/'quality.json').read_text())
            report['observed'] = info
            (results/'quality.json').write_text(json.dumps(report, indent=2, allow_nan=False))
            print(json.dumps(info, indent=2))
        elif args.command == 'demo':
            args.out.mkdir(parents=True, exist_ok=False)
            image = np.full((240, 320, 3), 255, np.uint8)
            points = np.array([[72, 34], [70, 65], [75, 105], [73, 162], [80, 182], [117, 180], [170, 184], [230, 179]], np.int32)
            cv2.polylines(image, [points], False, (55, 35, 22), 9, cv2.LINE_AA)
            save_image(args.out / 'synthetic_L.png', image)
            build(args.out / 'synthetic_L.png', args.out / 'replay')
            print(f'Synthetic demo saved: {args.out / "replay"}')
        elif args.command == 'video-demo':
            from .tracking.demo import make_demo, make_ink_demo
            print(json.dumps((make_ink_demo if args.markerless else make_demo)(args.out), indent=2))
        elif args.command == 'ink-replay':
            from .replay.ink_timing import attach_ink_timing
            matrix=json.loads(args.homography.read_text(encoding='utf-8')) if args.homography else None
            print(json.dumps(attach_ink_timing(args.folder,args.video,args.timestamps,args.assume_fps,
                                               args.same_view,matrix,args.threshold,args.match_tol,
                                               args.persist,args.baseline_frames,args.fill),indent=2))
        elif args.command in ('track-video', 'record-video'):
            from .tracking.color_tip import ColorTipTracker
            tracker = ColorTipTracker(args.hsv_lower,args.hsv_upper,args.min_marker_area,
                                      args.max_marker_area,args.max_jump)
            if args.command == 'track-video':
                from .tracking.video import track_video
                report=track_video(args.video,args.out,args.timestamps,args.contacts,args.assume_fps,tracker)
            else:
                from .capture.record_video import record_video
                report=record_video(args.out,args.backend,args.device,tuple(args.camera_size),args.fps,
                                    args.with_imu,args.address,args.session_id,tuple(args.display_size),tracker,
                                    focus=args.focus,exposure=args.exposure)
            print(json.dumps(report,indent=2))
        elif args.command == 'video-replay':
            from .replay.video_timing import attach_video_timing
            matrix=json.loads(args.homography.read_text(encoding='utf-8')) if args.homography else None
            print(json.dumps(attach_video_timing(args.folder,args.tracking,args.same_view,matrix,
                                                args.radius,args.max_gap),indent=2))
        elif args.command == 'calibrate-video':
            from .replay.video_timing import calibrate
            data=json.loads(args.points.read_text(encoding='utf-8'))
            matrix=calibrate(data['video_points'],data['photo_points'])
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open('x',encoding='utf-8') as stream:
                json.dump(matrix.tolist(),stream,indent=2)
            print(f'Saved video-to-photo homography: {args.out}')
        elif args.command == 'build':
            data = build(args.photo, args.out, args.crop, args.threshold, args.min_area, args.max_size)
            print(f"Saved {len(data['strokes'])} candidate paths to {args.out}")
        elif args.command in ('ui', 'replay'):
            if min(args.size) < 240:
                raise ValueError('UI dimensions must each be at least 240 pixels')
            from .replay.pitft_ui import run
            if args.command == 'replay':
                run(args.folder, size=tuple(args.size), fullscreen=args.fullscreen, duration=args.duration, imu=args.imu)
            else:
                run(args.folder, args.data_root, tuple(args.size), args.fullscreen,
                    args.camera, args.address, args.session_id)
        elif args.command == 'export':
            print(f'Exported {export_frames(args.folder, args.out, args.duration, args.fps, args.imu)} frames')
        elif args.command == 'order':
            if (args.folder / 'video_timing.npz').exists():
                raise ValueError('This replay uses measured video timing; edit a separate image-only replay')
            from .vision.extract_strokes import reorder
            path = args.folder / 'strokes.json'
            data = json.loads(path.read_text(encoding='utf-8'))
            reorder(data['strokes'], args.ids, args.reverse)
            data.update(order=args.ids, reverse=args.reverse, method='manual_order')
            path.write_text(json.dumps(data, indent=2), encoding='utf-8')
            print('Saved manual stroke order')
        elif args.command == 'record':
            from .capture.record_imu import ISM330Reader, record_session
            if args.out.exists():
                raise FileExistsError(f'Session already exists: {args.out}')
            sensor = ISM330Reader(args.address)
            try:
                meta = record_session(sensor.read, args.out, args.hz, args.seconds,
                                      label=args.label, session_id=args.session_id)
                print(json.dumps(meta, indent=2))
                return 1 if meta['status'] == 'sensor_error' else 0
            finally:
                sensor.close()
        elif args.command == 'photo':
            from .capture.capture_photo import capture_photo
            print(capture_photo(args.out, args.backend, args.device))
        elif args.command == 'ground-truth':
            from .capture.ground_truth import collect
            print(collect(args.out, args.mm_per_pixel, args.session_id, args.label, args.address))
        elif args.command == 'train':
            from .models.trajectory import train
            print(train(args.dataset, args.out, args.validation_sessions, args.epochs, args.hz))
        elif args.command == 'predict':
            from .models.trajectory import predict
            print(predict(args.model, args.imu, args.out))
        elif args.command == 'align':
            if (args.folder / 'video_timing.npz').exists():
                raise ValueError('This replay uses measured video timing; edit a separate image-only replay')
            from .models.align_to_image import align_strokes
            from .models.dataset import read_table
            path = args.folder / 'strokes.json'
            data = json.loads(path.read_text(encoding='utf-8'))
            prediction = read_table(args.prediction, ['timestamp_ns', 'x_mm', 'y_mm', 'pen_probability'])
            affine = json.loads(args.affine.read_text(encoding='utf-8'))
            strokes, report = align_strokes(data['strokes'], prediction[:, 1:3], prediction[:, 3], affine)
            backup = path.with_name('strokes.before_alignment.json')
            if backup.exists():
                raise FileExistsError('Alignment backup exists; restore or rename it before realigning')
            backup.write_text(path.read_text(encoding='utf-8'), encoding='utf-8')
            data.update(strokes=strokes, order=[s['id'] for s in strokes], reverse=[],
                        method='image_imu_experimental', alignment=report)
            path.write_text(json.dumps(data, indent=2), encoding='utf-8')
            print(json.dumps(report, indent=2))
        elif args.command == 'evaluate':
            from .models.evaluate import evaluate
            print(json.dumps(evaluate(args.prediction, args.truth, args.out), indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
