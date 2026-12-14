# First Hardware Testing Session

For the integrated workflow run `python main.py studio --with-imu --out data/trial_01`
from the Pi desktop. First run `python main.py studio --input-test --fullscreen` and check the
four corners, all lower button positions and BCM keys 17, 22, 23 and 27.
Then launch Studio. Wait in preview and verify that no recording directory
exists. Rest the pen on a table and press CAL (GPIO 22). Expect CAL OK after
about 2.4 seconds. Pick up the pen, press Start and hold the writing grip steady
outside the camera view until Write now appears. Test
Finish after clearing your hand. Repeat with GPIO 17 and 22, then try GPIO
23 during a separate recording to confirm cancellation. Write an L with
a deliberate pause, clear the frame and tap Finish. Compare Mode settings,
check `data/trial_01/results/quality.json`, and repeat with two separate strokes.
Verify `processing.bias_source` is `table`, inspect `results/imu_filtered.csv`
and check actual rates and gaps before increasing camera load. On a separate
take, move the pen during Hold still and verify that playback skips Fused. Try New and Exit.
Repeat with `--green-led`. Check for a magenta ring around the LED, cover it
briefly and confirm that the ring disappears. Check `led.csv` for a gap.
Write an L with a pause and a cross. Compare the visible direction, pause and
junction continuity with the original recording before deciding to delete it.
With good tracking, check for `fusion.method=led_gyro_tip` and compare
`fusion.lift_candidates_s` with the recording. Confirm no new pixels appear
during these intervals. Repeat with `process-session --no-led`. Fused should
retain the same final ink with IMU pacing and Image order. Inspect
`fusion.pauses_s` in this fallback. Timing can differ between the runs.
For a camera-only trial omit `--with-imu`. Expect Image, Photo, Video when
timing is available, and OCR when the model returns text.

For the separate camera-based workflow without model training, start with [VIDEO_REPLAY.md](VIDEO_REPLAY.md). This document retains the independent image-only and sensor acceptance checks. No model training is needed for either image-only or observed-video replay.

## 1. Software baseline, no hardware

From this project directory, activate your environment and run:

```bash
python -m smart_note demo --out data/first_test_demo
python -m smart_note replay data/first_test_demo/replay
```

Expected: a synthetic curved L appears progressively. Play, Pause, Replay, and Speed work. Space, R, and Esc work on desktop. An existing output directory is refused; choose a new name for a repeat.

## 2. Your real handwritten L

1. Write a large dark L on plain paper with no ruled lines or nearby printed text.
2. Keep the camera parallel to the page and avoid shadows.
3. Save the image as `handwriting.jpg` in this project directory.
4. Run the following commands.

```bash
python -m smart_note build handwriting.jpg --out data/real_L_01
python -m smart_note replay data/real_L_01 --duration 4
```

Inspect `source.png`, `ink_mask.png`, `skeleton.png`, and `stroke_order.png` before judging replay. The final frame must contain the selected original ink, including its irregular shape and colors. It should not be a computer font or uniformly redrawn line. If the starting direction is wrong, reverse its path ID with the `order` command.

Repeat for C and S. Then try A and H and inspect every branch. More candidate segments at crossings are expected.

If extraction fails:

| Symptom | First action |
| --- | --- |
| Paper edges replay as ink | Crop tightly with `--crop X Y WIDTH HEIGHT` |
| Shadow appears as ink | Improve lighting; try `--threshold adaptive` |
| Faint ink disappears | Improve contrast; compare Otsu and adaptive masks |
| Dot disappears | Lower `--min-area`, for example to 2 |
| Processing is slow | Crop first or use `--max-size 600` |
| Bad path order | Inspect IDs and use `order`; do not blame the replay renderer |
| Display fails | Test in a working desktop session before debugging the PiTFT driver |

## 3. Sensor checks

Verify wiring and sensor model using the existing team's hardware procedure. Run one short stationary recording:

```bash
python -m smart_note record --out data/stationary_01 --session-id round_01 --label stationary --seconds 5
```

Check:

- `metadata.json` says `completed`, not `sensor_error`.
- `imu.csv` has increasing nanosecond timestamps and six finite readings per row.
- Acceleration magnitude is approximately gravity while stationary, allowing for sensor noise and calibration error. Individual axes depend on orientation.
- Gyro readings are near the device's measured stationary bias.
- `observed_hz` is reasonably close to the requested polling rate; these are host polls, not guaranteed independent FIFO samples.
- START and DONE events use the same origin as the CSV.

Then record tilt-only, a straight line, L, A, and pen-up travel as separate samples. Keep the sensor fixed to the pen with unchanged orientation. Do not interpret stillness as pen-up.

## 4. Camera and full interface

```bash
python -m smart_note photo --out data/camera_check.jpg
python -m smart_note ui --size 320 240 --fullscreen --session-id round_02
```

Test Record, Stop, Capture, Build, Play, Pause, Replay, and each speed. Confirm the saved session folder contains sensor data and the photo. Try an ordinary window first if fullscreen touch mapping is incorrect. Errors are printed in full to the terminal; the small screen shows a short status.

## 5. IMU activity timing comparison

```bash
python -m smart_note replay data/real_L_01 --imu data/sample_001/imu.csv
```

Use a recording from the same writing action. Compare it with the image-only replay. This only adjusts pace using activity; success does not prove recovered speed, pen contact, or order.

## 6. Later: supervised learning

Follow [DATASET.md](DATASET.md). Collect paired ground truth before running `train`. Keep entire recording rounds out of training for validation. Evaluate both an overlay and numeric metrics. Do not report good final photo coverage as evidence that the IMU trajectory or stroke order is correct.

## Record your results

For each trial, retain the input photo, IMU CSV, events, metadata, processed image artifacts, order changes, and a short observation. Record camera position, pen/sensor mounting, lighting, and software command. Keep failures; they help distinguish capture, extraction, ordering, and timing problems.
