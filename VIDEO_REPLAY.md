# Video-Guided Handwriting Replay (No Model Training)

This is the preferred route when a camera can record the writing process. A colored marker near the tip provides observed image positions. Explicit contact labels separate drawing from travel. The final photo supplies the original ink colors and shape. Playback follows observed time instead of guessed graph order.

No neural model, training dataset, or PyTorch installation is needed for this workflow. IMU logging is optional; it does not replace missing visual observations.

## Try the included example

A complete synthetic example is available at `data/video_demo` in this workspace:

```bash
python -m smart_note replay data/video_demo/replay
```

To create a fresh example:

```bash
python -m smart_note video-demo --out data/video_demo_02
python -m smart_note replay data/video_demo_02/replay
```

The synthetic L includes a half-second pause before its horizontal segment, then pen-up travel. It exercises the full video decoding, color detection, motion calculation, photo extraction, and measured replay pipeline. Its perfect ink coverage is software-test evidence, not a real tracking accuracy measurement.

## 1. Prepare the camera and marker

- Fix the camera above the paper, with the tip visible and the whole test character in view.
- Keep the paper and camera fixed throughout recording and the final photo.
- Start with one large L, dark ink, plain paper, and steady lighting.
- Use one small green marker close to the visible writing tip. Keep other green objects out of view.
- The detected marker center is only a tip proxy. A marker high on the pen moves relative to the tip when the pen tilts. A paper-plane homography cannot correct this 3D offset. Use a near-tip marker and stable pen orientation for the first experiment, then measure its error.
- Avoid holding the marker where your hand covers it. Lost detections remain missing; the software does not invent an IMU-based replacement trajectory.

Default OpenCV HSV bounds are `[35,80,60]` through `[85,255,255]`. Hue uses OpenCV's 0..179 range. Adjust with `--hsv-lower H S V` and `--hsv-upper H S V`. Marker area limits and maximum inter-frame jump are configurable with `--min-marker-area`, `--max-marker-area`, and `--max-jump`.

## 2. Record the writing process

On Raspberry Pi:

```bash
python -m smart_note record-video --out data/video_L_01 \
  --backend picamera2 --camera-size 640 480 --display-size 320 240
```

For a desktop USB camera:

```bash
python -m smart_note record-video --out data/video_L_01 \
  --backend opencv --device 0
```

The capture window shows the camera image, a circle around a detected marker, tracking status, contact state, and frame count.

| Control | Action |
| --- | --- |
| Space or left touch button | Toggle contact DOWN / UP |
| U | Mark contact UNKNOWN |
| P or Photo button | Save an unannotated photo from the same camera stream, while contact is UP |
| Esc, Q, close window, or Stop | Stop recording and save |

Initial contact is UNKNOWN. For the first experiment, have a teammate mark DOWN when the pen touches the paper and UP when it lifts. These are manual labels with human reaction latency, not measured pressure. A foot-operated key mapped to Space is another possible input. You can correct labels later with a contact-event CSV.

After writing, mark UP, remove the pen and hand from the view, and save a clean photo with P. Then stop. The photo retains exactly the video stream's geometry; it is not a higher-resolution still-mode capture. Do not move the camera or paper to take it.

Multiple contact transitions between two frames create a segment break even if the final state returns to DOWN. This prevents the replay from drawing across an explicitly marked pen-up interval.

The session contains:

```text
video_L_01/
  video.avi              Original MJPEG video, without tracking graphics
  frames.csv             Frame index, real timestamp, contact, segment break
  handwriting_000.png    First clean photo saved with P
  metadata.json          Status, geometry, clock, latest photo name
  imu/                   Optional synchronized sensor session
```

Use the actual photo filename recorded in `metadata.json` if you saved more than one. Completed frames and timestamps are preserved when a camera read fails; the metadata records the error. Capture uses new output directories and refuses to overwrite prior experiments.

## 3. Track the recorded marker

```bash
python -m smart_note track-video data/video_L_01/video.avi \
  --timestamps data/video_L_01/frames.csv --out data/video_L_01/tracking
```

If you used nondefault color/area/jump settings for capture, pass the same settings to `track-video`. Capture preview settings do not automatically alter a later CLI invocation.

Outputs:

- `trajectory.csv`: timestamped positions, tracked/lost state, contact, segment breaks, velocity components, speed, and direction.
- `tracking_overlay.png`: green points for DOWN, blue for UP, orange for UNKNOWN. Dots are not connected across gaps.
- `metadata.json`: dimensions, timestamp/contact source, tracked fraction, known-contact fraction, and settings.

Velocity is calculated from consecutive observed positions and timestamp differences, with exponential smoothing of velocity only. The raw position and timing are retained. Missing observations and gaps above 0.15 seconds reset velocity estimation. Blank velocity fields mean unavailable, not zero.

**Units:** position is video pixels; speed is video pixels/second; direction is degrees clockwise from image +X (right), with +Y pointing down. This direction is movement direction, not pen tilt. Converting to mm/second requires paper-plane calibration and differentiation in calibrated coordinates; the default CSV does not claim physical units.

If importing other footage without a timestamp sidecar, you must explicitly assume a constant frame rate:

```bash
python -m smart_note track-video external.avi --assume-fps 30 \
  --contacts contacts.csv --out data/external_tracking
```

Do not use this assumption for variable-frame-rate video or dropped frames if real timing matters. No camera-derived pen contact is assumed. Without contact labels, all frames remain UNKNOWN and measured ink replay refuses to proceed.

## 4. Build and attach measured timing

```bash
python -m smart_note build data/video_L_01/handwriting_000.png \
  --out data/video_L_01/replay
python -m smart_note video-replay data/video_L_01/replay \
  --tracking data/video_L_01/tracking --same-view --radius 4
python -m smart_note replay data/video_L_01/replay
```

`--same-view` is your explicit confirmation that the original photo and video have identical geometry. Matching dimensions are checked, but the program cannot detect every paper/camera movement. Optional build cropping/resizing is accounted for using the stored crop transform.

The radius is in processed replay-image pixels. It is the allowed neighborhood around the observed tip proxy for revealing ink. Start small, inspect coverage, and fix marker alignment rather than increasing it until incorrect tracking looks complete. Adjacent disconnected ink components are not revealed by the same sampled disk.

The attachment creates:

| File | Meaning |
| --- | --- |
| `video_timing.npz` | Per-pixel first-observed reveal time; infinity means unobserved |
| `video_timing.json` | Duration, mapping, gap/radius settings, and ink coverage |
| `video_coverage.png` | Green observed ink; red ink without observed timing |

Only consecutive tracked DOWN samples within `--max-gap` (default 0.15 seconds) are connected. Lost, UNKNOWN, UP, explicit segment breaks, and out-of-view samples break the path. Missing ink stays hidden even at completion. A high final coverage score does not prove correct timing, contact, or crossing order.

Playback/export detect the attached timing automatically. `--duration` and image-graph order do not change measured timing; the speed button still scales playback. `--imu` activity warping and manual graph reordering are rejected on measured replays to avoid silently replacing the observations. Keep a separate image-only replay folder for comparisons.

Export works as before:

```bash
python -m smart_note export data/video_L_01/replay \
  --out data/video_L_01/replay_frames --fps 15
```

## Markerless option: ordinary pen, timed from ink appearance

If you do not want to modify the pen, skip the marker and the tracker entirely. The final photo already says where every ink pixel is; the video says when each one first appeared. `ink-replay` watches every ink pixel of the final photo and records the moment it turned dark and stayed dark. Stroke order, writing speed, and pauses come from real observations, and pen-down is implied by new ink appearing, so no UP/DOWN labels are needed.

Try it on a synthetic recording with a plain pen and a hand (no marker anywhere):

```bash
python -m smart_note video-demo --markerless --out data/video_ink_demo_02
python -m smart_note replay data/video_ink_demo_02/replay
```

A ready-made copy is at `data/video_ink_demo`.

With a real recording (same capture format as above; contact labels are ignored):

```bash
python -m smart_note build data/video_L_01/handwriting_000.png --out data/video_L_01/replay_ink
python -m smart_note ink-replay data/video_L_01/replay_ink \
  --video data/video_L_01/video.avi --timestamps data/video_L_01/frames.csv --same-view
python -m smart_note replay data/video_L_01/replay_ink
```

`--homography homography.json` replaces `--same-view` when the photo and video views differ (see below).

How each ink pixel is timed:

- **Clean-paper baseline:** the median of the first `--baseline-frames` frames (default 5). Start recording with blank paper and the hand out of view.
- **Ink-like:** darker than the baseline by `--threshold` gray levels (default 40) and within `--match-tol` (default 60) of the final photo. A hand is darker than paper but not as dark as ink, so it is rejected.
- **Paper-like:** back within half the threshold of the baseline. Returning to paper cancels anything seen so far, so a hand or pen passing over blank paper is discarded.
- **Reveal time:** the first ink-like sighting since the pixel last looked like paper, accepted once ink has been seen in `--persist` frames (default 3).

| Output | Meaning |
|---|---|
| `video_timing.npz` | Same format as the marker route; the replay engine uses it unchanged |
| `video_timing.json` | Coverage, settings, and `writing_intervals_s` (periods when new ink kept appearing) |
| `video_coverage.png` | Green observed ink; orange filled ink; red ink never observed |
| `ink_timing_order.png` | Ink colored by reveal time, blue (early) to red (late) |

Known limitations and tips:

- **Hand occlusion:** ink covered by the hand before it was ever visible is timed when it is first uncovered. A camera placed opposite the writing hand (in front of, or above and slightly ahead of, the pen) keeps fresh ink visible. `--fill N` gives never-observed ink the time of the nearest observed ink in the same stroke, within N pixels.
- **Resting pen tip:** a dark pen shaft resting on a spot where ink appears later can mark a few pixels early. Writing-interval summaries ignore specks under 3 pixels.
- **Lighting:** shadows from the hand darken paper but usually fail the final-photo match. Raise `--threshold` if shadows still register; lower it for light pencil.
- **Camera movement:** any paper or camera shift breaks the per-pixel comparison. Keep both fixed until the final photo is taken.

## Contact corrections and external contact sensors

An optional event CSV overrides frame-sidecar contact states:

```csv
timestamp_ns,pen_down
0,0
500000000,1
1600000000,0
1900000000,1
2600000000,0
```

Use 1 for DOWN, 0 for UP, and -1 for UNKNOWN. Each state holds until the next event; time before the first event is UNKNOWN. Timestamps must be relative to the same origin as the frame sidecar. Include the final UP event so the last DOWN state does not accidentally extend to the end of the recording.

```bash
python -m smart_note track-video data/video_L_01/video.avi \
  --timestamps data/video_L_01/frames.csv --contacts contacts.csv \
  --out data/video_L_01/tracking_corrected
```

Events between frames still create segment breaks. Pressure/contact hardware can export this schema, but no automatic pressure-sensor driver or automatic visual contact detector is included. Start with manual labels to validate the rest of the pipeline.

## Different photo/video viewpoints

Use four corresponding visible paper-plane points in matching perimeter order, for example top-left, top-right, bottom-right, bottom-left. Save `points.json`:

```json
{
  "video_points": [[20,20],[620,20],[620,460],[20,460]],
  "photo_points": [[40,40],[1240,40],[1240,920],[40,920]]
}
```

These values illustrate the format; replace them with measurements from your actual images.

```bash
python -m smart_note calibrate-video --points points.json --out homography.json
python -m smart_note video-replay data/video_L_01/replay \
  --tracking data/video_L_01/tracking --homography homography.json
```

The mapping is from video coordinates to the original, uncropped photo. The replay then applies its own crop and resize. Four non-collinear correspondences are required. This is a paper-plane projective transform, not a lens distortion calibration or a 3D pen-tip estimator. Avoid wide-angle distortion for the first test.

## Optional simultaneous IMU

```bash
python -m smart_note record-video --out data/video_imu_L_01 \
  --with-imu --session-id round_01 --backend picamera2 --display-size 320 240
```

The sensor and camera use the same `monotonic_origin_ns`. IMU data is under `imu/imu.csv`, with the existing SI units and event metadata. Video timestamps represent host receipt after camera reads; IMU timestamps represent host read start. Different device latencies remain and must be measured for precision fusion.

The live UI reports sensor failure while allowing video capture to continue, and the final metadata reports IMU status. The current non-learning replay uses camera positions. It does not double-integrate acceleration, estimate reliable absolute pen heading, or fill occluded tip positions from IMU. The recordings make later comparison and fusion experiments possible without requiring model training.

## First acceptance test

1. Run the synthetic example and inspect the pause in the L.
2. Record a real L, with explicit DOWN/UP and a clean final photo.
3. Inspect the marker trajectory before judging replay.
4. Check tracking fraction, known contact fraction, and red regions in the coverage image.
5. Compare replay with the recorded video, including the actual start, pause, and end.
6. Repeat with two separated strokes and a deliberate pen-up move. No connecting ink should appear.
7. Deliberately obscure the marker. The affected trajectory must be missing, not silently guessed.

Physical camera visibility, marker placement, manual label accuracy, Pi processing rate, and PiTFT touch mapping still require real-device testing.

## Implementation reference

Picamera2 uses `RGB888` for arrays whose byte order is BGR, as required by OpenCV; the capture code follows the [official Picamera2 manual](https://pip-assets.raspberrypi.com/categories/652-raspberry-pi-camera-module-2/documents/RP-008156-DS-7-picamera2-manual.pdf). pygame supplies the display, so this project uses headless OpenCV and does not require `cv2.imshow`.
