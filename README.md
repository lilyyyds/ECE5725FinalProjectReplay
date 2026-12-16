# ECE5725 Final Project: Original Handwriting Replay

Replays handwriting the way it was written. A fixed Raspberry Pi camera films
the page; a green LED and an ISM330DHCX IMU ride on the pen, and a USB
microphone clipped to the pen hears it on the paper. The replay reveals the
original ink pixels of the final photo in the order and at the pace they were
written. Studio records, processes and replays a take on a 320x240 PiTFT.

## How it works

Each sensor answers one question; Fused, the main replay, combines the camera
and the IMU.

![Each sensor answers one question; Fused combines the camera and the IMU](docs/images/sensors.svg)

Fused needs only the camera and the IMU. The video and the microphone feed the
dashed modes, listed with `--all-modes`: Observed times ink from the video, and
Traced adds the pen sound and Observed's time bounds. Every measurement is
brought onto the final photo, and the replay reveals each ink pixel at the
time the pen tip reached it:

![Take 36 (ABC): the final photo, the LED moved onto the tip, the gyro filling in between frames, and the Fused timing](docs/images/pipeline_take36.png)

1. **One clock.** Every sample is stamped in seconds after Start; the camera
   lags the IMU by 10-40 ms and the microphone by about 50 ms, less than a stroke.
2. **Camera pixels are photo pixels.** The camera is fixed, so an LED position
   in a frame is a position on the final photo; Observed also registers each
   frame to absorb small paper shifts.
3. **LED to tip.** The LED sits a few centimetres up the pen (40-90 px). One
   fixed offset is fitted so that the most LED samples land on the ink.
4. **IMU between frames.** A linear map from gyro rates to the LED's pixel
   velocity (lag searched within 150 ms) gives a tip position every 10 ms
   instead of every 42 ms.
5. **Timing (Fused).** The tip track is fitted onto the ink with one affine
   transform. A tip sample counts as on the paper when it is close to the ink,
   is not a fast crossing and no IMU lift candidate says otherwise; each ink
   pixel takes the time of the nearest such sample, and ink no sample reached
   takes the nearest drawing time.
6. **Map matching (Traced, with `--all-modes`).** Traced instead thins the ink
   to a 1 px centreline and matches the tip path onto it with a hidden Markov
   model, one state per centreline pixel plus "air": the pen moves only along
   the line, lifting and landing cost extra, pen sound favours the paper, and
   the video forbids ink before it appeared. Viterbi picks the most likely
   path, so the order and the pen lifts come out of the decoding.

![Traced on take 36: the tip samples, each sample matched to a centreline pixel or to the air, and the decoded states over time](docs/images/traced_take36.png)

In Traced, the tip samples (1) are 10-20 px off the ink and include moves in
the air. Viterbi assigns each sample either a centreline pixel or the air (2);
a sample cannot jump to a neighbouring stroke, because the pen may only move
along the ink, at most 34 px between two samples, and leaving it costs a pen
lift. The state over time (3) gives the order, A, B, C, and the pen lifts
between them. See [Traced](#traced-with---all-modes) for the details and the
known failures.

## Quick start on the Pi

Use the Pi's existing PiTFT and display setup; this project does not change
boot overlays, display drivers or touch calibration. Enable I2C once. The IMU
is an ISM330DHCX at address 0x6A (`--address 0x6b` for the other one).

```bash
sudo apt install python3-venv python3-picamera2 python3-evdev python3-rpi.gpio
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-imu.txt
python -m pip install -r requirements-ocr.txt      # optional, for OCR
python main.py studio --fullscreen --input-test    # touch and buttons only
```

| Command | What it does |
|---|---|
| `python main.py studio --fullscreen --green-led --with-imu` | Record a take, process it and replay it |
| `python main.py studio --fullscreen --green-led --with-imu --all-modes` | The same, with Traced, Observed and every other mode in the menu |
| `python main.py studio --fullscreen --open data/writing_000029` | Replay a take processed before |
| `python main.py launcher --fullscreen` | Wait screen: hold button 17 for 2 s to start Studio, again after every exit |
| `python main.py process-session data/writing_000029 --out data/writing_000029/results_new` | Process a saved take again into a new folder |
| `python -m smart_note process-video data/writing_000029` | Add Observed (and Traced with the video) to a processed take |
| `python main.py imu-tip` | Where the IMU sits relative to the tip, from the IMU alone (hold the tip, circle the pen) |

## Studio

### Recording a take

1. The preview fills the screen. Position the paper. With the IMU, rest the
   pen on the table and press CAL (C or GPIO 22) for the gyro bias (about
   2.4 s; New reuses it until Studio exits; skipping CAL estimates the bias
   during the hold). TIP (GPIO 27, with `--green-led`) measures the LED-to-tip
   offset, see [Green LED and the tip](#green-led-and-the-tip).
2. Hold the pen still in your writing grip outside the view, press Start and
   wait one second for `Write now`. Write, take hand and pen out of view, press
   Finish, and keep camera and paper still until processing starts.
3. The replay (Fused by default) plays as soon as processing ends (seconds).
   With `--all-modes` (or `--observed`), Observed, the video pass, then runs
   in a background process at low priority (minutes on a Pi) and redoes Traced
   with the video bounds; until then the mode list shows
   `Observed - processing video m:ss`. A take recorded while it runs is
   starved (takes 32 to 36: 12-20 fps instead of 24, about 1 s of IMU lost),
   so when you leave the replay while it runs Studio asks first: Keep (17)
   lets it finish, Stop + delete (22) stops it and deletes only what it wrote.
   `studio --open` restarts a pass that did not finish.
4. In the replay: Play, Replay, the speed control (0.25x to 4x), New (next
   recording), OCR and Exit. The top bar names the mode and lights the
   sensors it used: `CAM`, `LED`, `IMU`, `MIC`.

Cancel in the preview creates no folder; cancelling during capture keeps the
raw files without a replay. When processing fails (`No new ink detected`, `Page
alignment failed`, ...) or is stopped with 23, Studio shows why and goes back
to the preview for another take, so CAL does not have to be done again. Takes go to `data/writing_000001`, `_000002`, ...
(`data/latest.txt` holds the latest), each with its raw files and `results/`.

Camera (Picamera2): Studio requests 640x480 at 30 fps (the Pi delivers about
24) and runs one autofocus scan when the preview opens, then holds the lens.
On blank paper the scan can stop far from the page, so a result outside
1.5-6 dioptres is replaced by the last good scan (`data/camera_focus.json`) or
2.6 dioptres (about 38 cm). Exposure and white balance are locked when Start is
pressed, page in view and hands out: auto exposure shifts the paper brightness
by more than the ink contrast when the hand comes in. The values are saved
under `camera_settings` in `metadata.json`.

| Option | Meaning |
|---|---|
| `--focus auto` | One autofocus scan, then hold (default) |
| `--focus 4` | Fixed lens position in dioptres = 1 / distance in metres (4 = 25 cm) |
| `--focus continuous` / `off` | Keep refocusing / driver default |
| `--exposure auto` | Leave auto exposure and white balance on |
| `--mic auto` / `off` / `plughw:2,0` | Pen microphone (default: first USB capture card) |
| `--backend opencv` | USB camera instead of the Pi camera |

### Buttons and the mode list

| BCM pin | Preview | Recording | Replay | Replay, list open |
| --- | --- | --- | --- | --- |
| 17 | Start | Ignored | Exit | Exit |
| 22 | CAL | Finish | Replay from the start | Choose |
| 23 | Exit | Cancel and exit | Open the list | Move down |
| 27 | Overlay (TIP with `--green-led`) | Overlay | Open the list | Move up |

Buttons are active-low with pull-ups (`--no-gpio` turns them off). On the
touch screen, tap the mode button to open the list as large tiles; tap the
preview to hide the labels. Keyboard: Space or Enter for Start and Finish, H
for the overlay, Esc to cancel, number keys pick a mode. Touch comes from
`PIGAME_TS`, `/dev/input/touchscreen` or a recognised touchscreen, else SDL;
`--touch-rotation 90`, `0` or `180` and `--touch-device` adjust it.

The menu lists these by default:

| Mode | What it replays | Sensors |
|---|---|---|
| **Fused** (default) | Each ink pixel gets the time the LED + IMU tip was nearest | Camera, LED, IMU |
| Photo / Text | The final photo / the OCR text | Camera |
| IMU only | The pen path from the IMU alone: the first attempt, for comparison | IMU, mic |

`--all-modes` lists every mode and runs the background video pass: Traced
(the pen path matched onto the ink, stroke order and pace; camera, LED, IMU,
mic and video), Observed (when each ink pixel first appears in the video,
paced by the IMU) and the earlier methods Video (ink appears where the LED
passed), Image (order guessed from the photo) and Estimated (LED + IMU line
estimate). Traced is computed on every take either way. A take without Fused
lists its preferred replay instead. Switching mode keeps the same point of the
replay.

### Hold to record

`python main.py launcher --fullscreen` shows a waiting screen; holding button
17 for 2 s starts `studio --fullscreen --green-led --with-imu`, and when
Studio exits the screen comes back. The button must be let go between two
starts. The launcher releases the pin and the display before Studio starts.
`--pin` and `--hold` change the button and the time; Studio options go after
`--`. Space or Enter stand in for the button on a computer; Esc, Q or Ctrl+C
end it.

## Processing

`process()` in `smart_note/session.py` runs these steps after every take and
writes `results/quality.json` with what each step found.

### The page and the new ink

Studio saves `page_before.png` (the first frames, hands out) and
`page_after.png` (after Finish, once six frames in a row show the camera
still). Each is the median of a burst aligned to its last frame with blurred
frames dropped, so 1-2 px strokes do not break into dashes.

Existing writing may stay on the page. The two pages are aligned on patches of
the old writing (template matching, then shift, rotation and scale with
RANSAC, ignoring the outer 5%); see `page_comparison` in `quality.json` and
`results/aligned_before.png`. New ink is what got darker and is darker than
its surroundings, minus the old ink; dark areas that are not paper (a sleeve,
the desk, the stand) and a 15 px band around them are ignored, and faint edges
are grown from strong cores. Check `results/new_ink_difference.png` and
`results/image/ink_mask.png`, which every mode uses. `Page alignment failed`
or `No new ink detected` stop the take instead of replaying the whole page.

### Green LED and the tip

With `--green-led` each frame is searched for the LED during recording: a
compact green halo with a white, overexposed core near its centre, the one
nearest the last position (`led.csv`: tracked, lost or ambiguous). Avoid other
green objects. `--retrack-led` on `process-session` detects it again from the
video.

The LED sits a few centimetres up the pen, 40-90 px from the tip in the image.
One fixed offset that puts the most LED samples on the ink is used. TIP in
the preview measures the offset directly (make a dot, keep the tip on it and
rock the pen, take it away; saved in `data/tip_calibration.json`, raw data in
`data/tipcal_*`, refit with `python main.py calibrate-tip`). In every take so
far the offset fitted to the ink won: 56-71% of the LED samples on the ink
against 0-46%.

### IMU relative to the tip

`python main.py imu-tip` measures where the IMU sits relative to the pen
tip from the IMU alone, with no camera or LED. Put the tip on one point and
keep it there; hold still for 1 s (the gyro bias), then circle the top of the
pen around the tip for 6 s while the terminal counts down. The IMU then moves
on a sphere around the tip, and the accelerometer reads
`dw x r + w x (w x r) + g`: the gyro rate `w` and its change `dw` times the
tip-to-IMU vector `r`, plus gravity. Gravity is carried with the gyro within
half-second windows, so `r` and one gravity vector per window come out of
one least-squares fit.

The fit is repeated on each half of the circling; the halves must agree
within 25% and the circling signal must exceed what the fit leaves
unexplained, otherwise the result says why it is not reliable. A good result
is saved in the recording folder and as `data/imu_tip.json`;
`--refit FOLDER` fits a recording again. On simulated circling, slow or fast,
it recovers the distance within 0.1 cm. On the six earlier pivot recordings
(the tip on a dot, using only the stretch the LED showed on the dot) it gives
2.2-2.6 cm along the IMU's -x axis, five passing both checks. No replay uses
it yet.

### Fused: LED + gyro tip (main replay)

Fused fits a linear map from the gyro rates to the LED's pixel velocity on
that take (time shift searched within 150 ms), integrates it between LED fixes
so the tip has a position every 10 ms instead of every 42 ms, and aligns the
whole track to the ink near the LED path with an affine fit. It uses the LED
from the first to the last sample within 100 px of the ink, bridges LED gaps of
up to 2 s with the gyro, and falls back to IMU activity timing when the fit is
weak (`fusion.tip_fallback_reason`). The alignment uses the same ink it then
times, so it shows fit, not accuracy.

`results/fused/tip.csv`: source 0 is a camera fix, 1 a gyro sample, 2 a
bridged LED dropout, 3 a break; contact 1 drawing, 0 off ink, -1 unknown.

### Traced (with `--all-modes`)

Stroke order cannot be guessed from a letter's shape (a T cross bar first,
stem first, or in one stroke), so Traced takes it only from the measurement.
The tip path from Fused (or the LED alone when Fused failed) has the right
motion but sits 10-20 px off the ink, the size of the parts of a letter, so
nearest-sample timing swaps neighbouring strokes. Traced matches the path onto
the ink centreline like a GPS track onto roads: a hidden Markov model with one
state per centreline pixel plus "air", decoded with Viterbi.

- The pen moves only along the ink, continuously, in the direction the tip
  moved; leaving the ink or landing elsewhere costs extra.
- A slow drift between tip and ink (LED yaw, paper pushed by the hand) is
  removed first; moving faster than writing counts as pen up.
- With Observed, the video forbids ink that is still blank, and ink the path
  reached only long after the video showed it takes the video's time.

Checked against the video on takes 017 and 019-022: word order, letters left
to right, cursive joins as one stroke, and a word inserted at the start of a
line at the end replays last. On takes 32-37 Traced without the video and
Fused agree with the video's ink order about equally well (rank correlation
0.82-0.99 and 0.83-0.98); Traced adds the microphone, strokes and lifts, and
the video bounds.

Known failure, take 36 (`ABC`): the A's left leg replays upward although it
was written downward. It was written while the hand hid the LED, before the
writing window opened; the only pass the camera saw is the pen going back up
in the air, which the microphone heard faintly (up to 18 dB). Take 38's A
replays upward for another reason: the LED saw the pen go up the leg quietly
first and then write down it loudly, and Traced keeps the first pass.

### Microphone

Studio records the pen microphone with `arecord` alongside the video
(`audio.wav`, 16 kHz, start time good to about 20 ms). Writing is 30-48 dB over
the room in 2.5-8 kHz, one burst per stroke; holding the pen still is silent;
slow writing can go quiet for up to 0.74 s inside a word. The loudness is the
median over the band of each frequency's rise above its own quiet level, so a
narrow tone (a 3 kHz line on the Pi) does not count as writing.

Traced uses it two ways: hearing the pen marks writing, and silence marks pen
up only when longer than 0.9 s, or before the first and after the last sound.
Where the pen passed the same ink more than once, a heard pass counts double
and a mostly silent one fills in only ink no heard pass reached; ink reached
only while silent takes the video's time. The microphone is used only when it
hears at least a quarter of the pen path: clipped to the pen it heard 56-80%,
on the desk 1-10%. Do not talk while recording (s and sh fall in the band).

### Observed (video)

Observed times each ink pixel by when it appears in the video. Per frame it
removes exposure changes and hand shadows, skips pixels hidden by the hand,
pen or board (darker than both pages or skin-saturated, grown by 5 px; dark
areas narrower than 7 px are fresh ink), and follows the paper, which the hand
pushes by 20-40 px. Each pixel gets a bracket [last seen blank, first seen
inked]; the LED picks the moment inside long brackets, and the IMU paces ink
the camera saw appear at once. `observed.imu_check.ratio` below 0.8 means the
IMU disagrees with the timing. Paper tracking needs some writing or a few small
crosses on the page (`observed.registered_fraction`).

### IMU processing and IMU only

Raw samples are in `imu/imu.csv`. Processing resamples on a uniform clock
(gaps up to 1.2 s), subtracts the gyro bias, tracks tilt with a complementary
filter, removes gravity, low-passes at 4 Hz and high-passes the velocity at
0.15 Hz (`--imu-filter light` 0.075 Hz, `strong` 0.30 Hz, `lowpass_only`
none; `--gyro-only` drops the tilt correction). Results are in
`results/imu_filtered.csv` and `motion.csv`.

IMU only draws the pen path from the IMU alone, integrated from the first ink
(0.1 s before, 0.3 s after) with velocity 0 there, on the best-fit plane. Tap
it (or F) to switch the high-pass filter; it is thick where the microphone
heard the pen. No letter of the recorded words can be read with any filter:
against the LED track the path is off by 15-33% of its size, and with no
high-pass it drifts 1.2 m (takes 29 and 36). An earlier `B`, a 4 cm letter
written in 2 s from rest to rest, comes out readable. Gravity is not the
cause: the pen is never still between the hold and the first ink (0.9-2.2 s),
yet the complementary filter keeps the tilt within 0.3-1.0 degrees (0.5-7.4
with the gyro alone). The error grows with the square of the time, and the
words take 3.2-10.5 s with 154-340 degrees of pen rotation. This is why the
project uses the camera for position and the IMU for motion between frames.

A standalone IMU recording can be opened the same way: a take folder with
`results/imu_filtered.csv` and a `quality.json` that states `writing_window_s`
(no camera, so `sync` is 0) lists only IMU only. The earlier `B` is packed so,
as take 001 on the Pi.

### OCR

With RapidOCR installed (`requirements-ocr.txt`), Studio reads the new ink
(`--ocr off` skips it): boxes grouped into rows, left to right. Tap OCR or
press F2 to correct it with a keyboard; corrections go to
`results/ocr_corrected.txt` and the original output stays in `ocr.txt` and
`ocr.json`.

## Tests and limitations

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The PyTorch smoke test is skipped without PyTorch (`requirements-ml.txt`).
See [docs/VERIFICATION.md](docs/VERIFICATION.md).

- A single LED cannot measure pressure. Pen down comes from the microphone and
  the ink; a hand sliding on the paper also makes faint sound.
- A stroke written while the hand hides the LED, before the writing window
  opens, has no measured position (take 36's A).
- The page edge can enter the new-ink mask (takes 31 and 34) as ink Traced can
  never reach.
- Overwriting dark ink with equally dark ink may leave no detectable change.

## Other commands

The project started from a single photo; those tools are still there.

| Command | Purpose |
|---|---|
| `demo`, `build`, `order`, `replay`, `export` | Synthetic demo; photo to candidate strokes; edit their order; replay; export PNG frames |
| `ui`, `record`, `photo` | Older PiTFT app; standalone IMU recording; still photo |
| `ground-truth`, `train`, `predict`, `align`, `evaluate` | Optional CNN trajectory experiments, see [DATASET.md](DATASET.md) |
| `video-demo`, `record-video`, `track-video`, `video-replay`, `ink-replay`, `calibrate-video` | Earlier video workflows, see [VIDEO_REPLAY.md](VIDEO_REPLAY.md) |
| `observed-replay`, `process-video`, `calibrate-tip` | Add Observed to a take; run the video pass; refit the tip calibration |
| `python3 -m smart_note.replay.paper RESULTS --out Replay.html` | Offline HTML player of a processed take |
| `python -m smart_note.replay.led_experiment` | The three-take LED + gyro pilot study (`data/led_study`) |

Run `python main.py COMMAND --help` for the options. [TESTING.md](TESTING.md)
covers the first hardware session.

## Project structure

```text
main.py                 entry point (smart_note/cli.py)
smart_note/
  cli.py studio.py launcher.py controls.py retention.py
  session.py            processing: every step after a take
  pipeline.py           build and load one replay folder
  imu_processing.py audio_contact.py tip_calibration.py ocr.py
  capture/              camera, IMU, microphone, photos
  tracking/             green LED detection
  vision/               page alignment, new ink, strokes
  replay/               Traced (trace.py), Fused (tip_fusion.py), Observed,
                        IMU only, the replay engine and the PiTFT player
  models/               optional IMU trajectory models
tests/                  pytest suite
docs/images/            figures in this README
```
