# ECE5725 Final Project: Original Handwriting Replay

Reconstruct candidate paths from a handwriting photo, then progressively reveal the photo's original ink pixels. This project is separate from `ECE5725FinalProject`; it does not modify that application or require OCR.

## Raspberry Pi Studio

Activate the project environment from a working graphical session on the Pi.
Use an ordinary dark pen, a fixed camera and plain paper. No marker or model is required.

```bash
python main.py studio --with-imu --fullscreen
```

Omit `--with-imu` for camera-only use. Studio requests 640x480 at 30 FPS,
a 320x240 display and optional 100 Hz IMU polling. Use `--backend opencv`
for a USB camera. The original `ui` and `record-video` commands remain available.

Camera focus and exposure (Picamera2 only). The page is 20-40 cm from the
lens, closer than the driver's default focus, and auto exposure shifts paper
brightness by more than the ink contrast while the hand moves. By default
Studio therefore runs one autofocus scan when the preview opens and keeps the
lens there, and locks exposure and white balance when Start is pressed (page in
view, hands out). The values used are saved under `camera_settings` in each
recording's `metadata.json`.

| Option | Meaning |
|---|---|
| `--focus auto` | One autofocus scan, then hold (default) |
| `--focus 4` | Fixed lens position in dioptres = 1 / distance in metres (4 = 25 cm) |
| `--focus continuous` | Keep refocusing (may hunt when the hand enters) |
| `--focus off` | Driver default, the previous behaviour |
| `--exposure auto` | Leave auto exposure and white balance on, the previous behaviour |

Cameras without a focus motor skip focusing. If a control is rejected, Studio
prints a warning and keeps recording.

1. Studio opens a full-screen camera preview with overlaid controls. Position the
   paper. With the IMU enabled, rest the pen on a stationary table, tap CAL
   (C or GPIO 22) and wait about 2.4 seconds for CAL OK. CAL samples in memory.
   New reuses this bias until Studio exits. A failed retry keeps the prior bias.
   Pick up the pen before Start. Hold it still in your writing grip outside the
   camera view. Tap Start with your other hand and wait one second for Write now.
   Start begins file recording. Skipping CAL estimates gyro bias during the hold.
2. Write, remove your hand and pen, then tap Finish. Keep the camera and paper
   still until processing starts. Two additional frames confirm the last visible ink.
   The video pass (Observed) then runs in the background, and a take recorded
   during it is starved: takes 32 to 36 were, and their camera fell to 12-20 fps
   (24 otherwise) and the IMU lost about 1 s of samples (none on takes 29 to 31,
   recorded with the Pi idle). So when you leave the replay while it still runs,
   Studio asks first: Keep (17) lets it finish, and before New Studio waits for
   it (`New now` starts anyway); Stop + delete (22) stops it and deletes
   `results/observed/`, `observed.log` and `observed_status.json`. The replay
   already shown and the raw video stay, so `process-video` can run it later.
3. Playback starts automatically. Tap the mode button (it shows the current mode)
   to open a list and tap the mode you want. Observed (video + LED) and Fused
   (LED + IMU) come first, then Photo and Text, then the comparison modes Image,
   Video and Estimated. A star marks the recommended mode. Switching keeps the same
   point of the replay. Keys 1-7 pick a mode directly.
   The top row names the mode and one measure of it. The tags on its right list
   the sensors: `CAM` camera, `LED` green LED, `IMU`, `MIC` pen microphone; the
   ones the mode uses are lit, the others grey. Photo and Image show the actual
   capture rates. Text that would reach the tags loses its last `|` parts. Play,
   Replay and the speed control affect playback. New starts another recording. Exit closes the application.
   Cancel exits Studio. Preview cancellation creates no recording folder.
   Cancelling during capture retains raw files without creating a replay.

To show a recording that was already processed, without recording again:

```bash
python main.py studio --fullscreen --open data/writing_000009
```

`--open` accepts the recording folder or its `results` folder. The player and
mode list are the same as after a live take; New continues into an ordinary
recording. List processed recordings with `ls data/*/results/quality.json`.

### Adding to an existing page

Existing letters can stay on the page. Keep hands and pen out of view at
Start until Write now, and again before pressing Finish. Keep the camera,
lighting and paper fixed. Studio saves the median of five starting frames
as `page_before.png`. After Finish it waits (label `Hold still...`) until six
frames in a row show the camera still, at most 45 frames, and saves their
median as `page_after.png`. Pressing Finish shakes the camera for a few
frames, and a focused 1-2 px stroke breaks into dashes if shaken frames are
combined, so each burst is aligned to its last frame and blurred frames are
dropped before the median. The final color photo remains available in Photo
mode.

Only changes on the paper count as ink: dark areas (a sleeve, the desk, the
camera stand) and a 15 px band around them are ignored, because a small
shift of their edge looks like a new stroke.

Focus: Studio runs one autofocus scan at start. On blank paper the scan can
fail or stop far from the page (take 018 stopped at 8.8 dioptres, 11 cm),
so a result outside 1.5-6 dioptres is not used. The lens is then set to the
last good scan, saved in `data/camera_focus.json`, or to 2.6 dioptres
(about 38 cm). Put some writing in view at start for the first scan.

One failed I2C read used to stall for the kernel's 1 s timeout. The IMU
reader now sets the adapter timeout to 50 ms (`I2C_TIMEOUT` ioctl on
`/dev/i2c-1`, no root needed), and processing accepts IMU gaps of up to
1.2 s.

Fused with LED and gyro accepts LED gaps of up to 2 s (moving to the next
line, the hand hiding the LED) and IMU gaps of up to 0.3 s; the gyro bridges
them. Before, one gap over 0.25 s (LED) or 0.05 s (IMU) dropped the LED or
the whole IMU replay.

At startup, look for `Studio | Registered ink v3` in the terminal.
Studio matches patches of old writing to align the starting page with the
final photo before comparing brightness. It ignores the outer 5% when matching landmarks and estimates shifts, rotation
and scale changes (up to 15% enlargement with distributed matches), then excludes existing dark strokes and a one-pixel margin.
Check `results/aligned_before.png` and `page_comparison` in `results/quality.json`.
Faint edges are recovered around connected stroke cores with local contrast.
If the original writing cannot be matched reliably, Studio may report
`Page alignment failed`. Keep the page still and take another recording.
Large shifts, shadows, occlusion and refocusing can still affect the result.
Inspect `results/new_ink_difference.png` for the darkening signal (bright means
newly darkened), and `results/image/ink_mask.png` for accepted ink. All replay
modes use that mask. Image estimates stroke order from the added shapes.
Video shows observed ink. Fused estimates timing for the complete mask. Overwriting dark ink
with equally dark ink may leave no detectable change. If no new ink is found,
Studio stops instead of replaying the whole page. Older sessions use the
first five video frames and final photo for comparison.

### Green LED and calibration checks

Run `python main.py studio --fullscreen --with-imu --green-led` to try a
bright green LED on the pen. Move it over the page before pressing Start.
Check that the magenta ring follows the light and the display says LED tracked.
Avoid other green objects. A hidden or overexposed LED may lose tracking.
Only the display copy carries the ring. Studio saves timestamped marker
positions and tracking status in `led.csv`. See `led_coverage` and the estimated interval counts in `results/quality.json`. Coverage includes pauses and clear paper.
The tracker prioritizes a white LED core surrounded by a bright green halo.
The full-recording coverage includes time outside the frame. When an Estimated
replay is available, compare `estimated.led_detected` with `estimated.led_frames`
for its inferred writing interval. This interval depends partly on LED tracking,
so its detection count is not an independent measure of accuracy.
To retry an older log, pass `--retrack-led` to `process-session`. The new
`led.csv` goes in the output folder, leaving the original recording intact.
With a guided IMU hold and a usable green LED, Fused is preferred.
After the hold, briefly steady the tip at the start before writing. Keep the
camera and paper fixed. Clear the view before Finish. No manual offset entry
is needed. Studio calibrates on each completed take. Changing tilt during
the take can still shift the inferred tip.

For `fusion.method=led_gyro_tip`, the camera positions anchor a gyro velocity
map fitted on that recording. A time shift is fitted over +/-150 ms. A 2D
affine transform aligns the path with the unordered final ink skeleton.
Distance from ink, rapid crossings and IMU lift candidates gate contact.
Only adjacent contact samples can timestamp ink. Unmatched ink inherits the
nearest drawing time. `supported_mask` flags proximity within 8 px at 640 px
width. This measures fit to the calibration image, not stroke accuracy.
A single LED cannot verify pressure, retracing or airborne travel over ink.
Weak fits retain the IMU fallback. See `fusion.tip_fallback_reason`.

The tap window starts and ends with the pen coming into view and leaving it.
Fused uses the LED from the first to the last sample within 100 px (at 640 px
width) of the ink, since the LED sits 60-75 px from the tip, and judges LED
coverage only there. The alignment sees only ink within that distance of the
LED path, so a page edge or shadow left in the new-ink mask does not set its
scale. Before this, Fused fell back on every take from 29 to 36 (LED seen in
42-71% of the tap window, 92-100% while writing). Now it succeeds on 28, 29,
33 and 36, and Traced takes its LED + gyro tip there:

| Take | Traced ink reached, before -> after | Ink order vs the video, before -> after |
| --- | --- | --- |
| 28 | 0.63 -> 0.86 | 0.99 -> 1.00 |
| 29 | 0.72 -> 0.68 | 0.98 -> 0.97 |
| 33 `A` | 0.49 -> 0.57 | -0.23 -> 0.11 |
| 36 `B` | 0.77 -> 0.79 | 0.73 -> 0.89 |

Order is the rank correlation of each ink pixel's Traced time with the time
Observed saw it appear. Checked frame by frame: the B of take 36 now goes stem,
top bump, bottom bump as in the video. The A of take 33 has the left leg before
the crossbar as in the video, but puts the right leg first (the pen came in over
it). On 32 the LED moves 171 x 135 px for a 63 x 85 px letter (the pen top
swings more than the tip), and on 30 and 35 the alignment still fails; those
keep the LED-only Traced.

In `results/fused/tip.csv`, source 0 is a camera hit, 1 a gyro sample,
2 a bridged LED dropout and 3 a break. Contact 1 means inferred drawing,
0 means off-ink and -1 means unknown. Tip speed is in pixels per second.
Heading runs clockwise from right with downward positive y and is omitted
at speeds up to 75 px/s. `fusion.lift_candidates_s` lists interior off-ink
intervals. The transform and median tip minus LED offset are in quality.json.

CAL discards the first 0.4 seconds and collects two seconds of readings.
It uses a five-sample median, a 95th percentile stability check and a separate
raw vibration check. The screen shows the failure category and the terminal
prints the full error. For a missing board module, install
`python -m pip install -r requirements-imu.txt` in the active Pi environment.
For I2C errors check the bus, wiring and address. For gyro or acceleration
errors keep the pen on a steady surface away from button vibrations.

### Tip calibration (pivot)

The LED sits a few centimetres up the pen, so in the image it is 40-90 px
away from the tip. A pivot calibration measures that offset directly, the way
surgical navigation measures a tool tip: hold the tip still and rock the pen.

It is a button in the preview, like CAL, and it is not timed. Start Studio
as usual with `--with-imu --green-led`; the preview then shows
Start | CAL | TIP | Cancel (GPIO 27 is TIP; touch the view to hide the labels).

1. Press TIP once. (If the pen is in view the label says
   `TIP | Pen out of view first` until it is gone.)
2. When the label says `TIP 0s | Dot, rock, take pen away`: press the tip
   down to make one small dot, keep the tip on it and rock the pen forward,
   back, left and right (15-30 degrees) for a few seconds.
3. Take the pen away. After about half a second of a still view without the
   LED, the page is photographed and the label shows
   `TIP OK | tip dx,dy px from LED` or `TIP failed | reason`. Pressing TIP
   again also finishes at once.
4. Press Start and write as usual.

The dot is searched only where the LED was, after dividing out smooth
lighting, and only small compact marks count. Exposure changes, arm shadows
and a hand elsewhere in the view therefore do not stop it.

The new dot is the true tip position. Each LED sample while the pen pivots
gives one offset (tip - LED); the IMU is read during the same time for the
tilt. The fit keeps a tilt term only if it predicts held-out samples at least
20 % better than a constant offset. Rocking flexes the IMU cable, so failed
I2C reads are skipped and the sensor is reopened; if the IMU stays
unreadable the label ends in `(no IMU)` and only the constant offset is fitted
(the dot and the LED are enough for it). Recordings also skip up to 3 failed
IMU reads in a row and count them as `read_errors` in `imu/metadata.json`.
The result is saved as
`data/tip_calibration.json` (raw data in `data/tipcal_YYYYMMDD_HHMMSS`), and
every later take gets a copy in its own folder. Do it once; redo it after
moving the camera or the LED.

To fit a take again, or on another computer:
`python main.py calibrate-tip data/tipcal_YYYYMMDD_HHMMSS`.

Where it is used: Observed votes for the LED-to-tip offset from ink that
appears near the LED. With a calibration, votes far from the calibrated
offset count less (Gaussian weight, sigma 40 px) and the calibrated offset is
used when there are too few votes. The search itself is not narrowed, because
the offset really changes within a take: as the hand moves across the page
the pen turns about the vertical, which the accelerometer cannot see.
Fused aligns the whole LED path to the ink with an affine fit, which already
absorbs a constant offset, so Fused does not use the calibration.

Measured so far, with the session's own median offset as the calibration:
Observed results on takes 004, 009 and 013 are unchanged, and a calibration
25 px off is still pulled back to the right offset. On 013 the accelerometer
tilt did not explain the offset changes during writing (tilt varied only
about 10 degrees). The benefit is expected where ink evidence is weak; a real
calibration take is still needed to confirm it.

### Traced mode (pen path matched onto the ink) - default

Stroke order cannot be guessed from the shape of a letter: people write a T
cross bar first, stem first, or in one stroke with a small loop. Traced takes
the order only from what was measured.

The tip path (LED + gyro from Fused at 125 Hz, or the LED alone when Fused
failed) has the right motion but sits 10-20 px off the ink, about the size
of the parts of a letter. Giving each ink pixel the time of the nearest tip
sample therefore swaps neighbouring strokes (the loop of a g before its
bowl). Traced instead matches the path onto the ink centreline like a
navigation app matches a GPS track onto roads (a hidden Markov model,
decoded with Viterbi):

- the pen may only move along the ink, continuously, in the direction the
  tip moved; leaving the ink or landing elsewhere costs extra;
- a slow drift between tip and ink (LED yaw, paper pushed by the hand) is
  removed first;
- moving faster than writing (bringing the pen in, going to the next word)
  counts as pen up;
- with Observed, the video forbids writing ink that is still blank paper,
  and ink the path reached only long after the video already showed it
  (the hand leaving) takes the video time.

Checked on takes 017, 019-022 against the video: word order, letters written
left to right, cursive joins drawn as one stroke, and a word inserted at the
start of a line at the end (022, "suppose") replays last. Small leftovers
remain where the LED was hidden.

Studio shows the replay as soon as Traced is ready (without the video),
then builds Observed in a background process at low priority. Until it is
done, the mode list shows `Observed - processing video m:ss` and that entry
cannot be chosen; when it finishes, Observed appears and Traced is redone
with the video brackets (the next Replay or choice of Traced plays the new
timing). While it runs, the raw video cannot be deleted; the screen after the
replay can stop it (see step 2 of the Studio workflow). A stop that arrives
while Traced is being rewritten at the end waits for that to finish. On a Mac take 021
took 11 s to the replay and 29 s more for the video pass; expect a few
times longer on a Pi. `--no-observed` skips the video pass; it can be run
by hand with `python -m smart_note process-video SESSION`, and opening a
take with `studio --open` restarts a video pass that did not finish.

Known failure, take 36 (`ABC`): the A's left leg replays upward although it was
written downward. Its first stroke (2.75-2.90 s: a gyro burst of 1.8 rad/s and
loud pen sound) came while the LED was lost (2.50-2.88 s): starting at the top
of a letter, the hand hides it, and a quick stroke blurs at 24 fps. The writing
window opens at 3.17 s with the tip already at the foot of the leg. The only
motion over that leg the camera saw is the return to the apex in the air
(3.20-3.35 s), and the mic flagged it as heard (a faint 7-13, the hand on the
paper), while a pause shorter than 0.9 s is no evidence of a lift anyway. So
Traced fits the leg to the upward move. Take 38's A shows the same pattern.
The mic also hears the Start tap (0.08 s into every take), so "silent before the
pen is first heard" never applies.

### Microphone (pen on paper)

A USB microphone on the desk hears the pen on the paper. Studio records it
with `arecord` while it records the video (`--mic auto`, the default, takes
the first USB capture card; `--mic plughw:2,0` picks one; `--mic off`). The
file is `audio.wav` (16 kHz); its start on the session clock is taken from
its end (stop time minus its length), good to about 20 ms.

Two test recordings (writing, holding the pen still, writing in the air,
tapping) showed:

- writing is 30-48 dB over the room noise in 2.5-8 kHz, one burst per stroke;
  holding the pen still is silent; taps are bursts shorter than 0.13 s;
- slow writing is not always audible: the pen went quiet for up to 0.74 s
  inside a word.

So Traced uses the sound in two ways only: hearing the pen marks it as
writing (even when it moves fast, as in quick cursive), and silence counts
as pen up only where it is too long for writing (over 0.9 s) or before the
pen is first heard and after it is last heard - bringing the pen in and
taking it away, which otherwise can be mistaken for writing. Shorter
silences say nothing.

The loudness is the median over the band's frequencies of each frequency's
rise above its own quiet level, not the band's total energy. On the Pi
(take 24) the microphone also picked up a narrow line near 3 kHz that
switched on and off between strokes; by total energy it made 77% of the
take "sound", including the move from one line to the next across "my".
Paper scratch raises the whole band, a line raises one frequency, so the
median ignores it (44% sounding, the move silent at 1-5 dB, writing 34-57 dB).

Each ink pixel is timed from the pen path that wrote it, not simply the
first pass over it: the path is cut into runs on the ink, a pixel takes its
time from the run that covers the most ink (runs where the pen was heard
count double; runs within 20% count as equal and the earlier wins).
Moving the pen to the next word or line can pass over ink written later (the
tops of "my", the h of "Yeah" and part of the m in "me" in take 24); such
passes are short and mostly silent. Runs heard less than 35% of the time are
therefore used only for ink no heard run reaches, and only where their time
lies within 1 s of the nearest heard ink (the light e of "Yeah" passes, the h
grazed 4 s early does not); other missed ink takes the time of its heard
neighbours along the line. Ink no heard run came near is marked, and when the
video has been processed Traced takes the video's time for it instead.
The microphone is used only when it hears the pen along at least a
quarter of the pen path. Clipped to the pen it heard 56-60% (takes 24, 29);
lying farther away it heard only a few taps (1-10%, takes 25-28), and its
silence then told Traced the pen never wrote, so nearly all ink appeared at
once. The mode list shows `+ mic` only when it was used.
Speech falls into the same band (s, sh): do not talk
while recording. `quality.json` reports the audio under `audio`, and the
Traced line in the mode list shows `+ mic` when the pen was heard.

### Observed mode (video ink timing + LED)

Observed is the measured replay: it times each ink pixel by when it appears in
the video, instead of guessing order from the final image. Per frame it
removes auto exposure and hand shadows, skips pixels hidden by the hand, the
pen or the sensor board, and follows the paper, which the hand often pushes by
20-40 px and which then springs back. Each ink pixel gets a bracket
[last seen blank, first seen inked]. The LED, shifted by an LED-to-tip offset
fitted from those brackets, picks the writing moment inside long brackets.
Long idle gaps are shortened for playback; measured times stay in
`observed_times` inside `results/observed/video_timing.npz`.

The IMU has two jobs in this mode. First, it paces ink the camera saw appear
all at once (when the board moved off it) or never saw being written: that
ink is spread over the preceding interval, more where the pen moved harder.
Second, it checks the result independently: `observed.imu_check.ratio`
compares IMU activity around the measured ink times with the average over the
writing. Above 1 the camera and the IMU agree on when writing happened; below
0.8 Observed is not recommended and Fused stays the default. In the sample
recordings the pacing moves times by tens of milliseconds, while the check
separated a well-tracked take (1.10) from a badly tracked one (0.59).

Observed is off by default because it takes minutes per take on a Pi.
Turn it on for a Studio session with `--observed`:

```bash
python main.py studio --fullscreen --green-led --with-imu --ocr on --observed
```

Without the flag Studio runs exactly as before (Image, Video, Fused,
Estimated, Photo and Text). To add it later to an already processed recording
whose video was kept:

```bash
python -m smart_note observed-replay data/writing_000009
```

What counts as hidden: pixels darker than both reference images, or more
saturated than the bare page (skin), grown by 5 px. Fresh ink reads darker
than the dry ink of the reference (take 23: 78 against 102), so dark areas
narrower than 7 px are ink, not an occluder; hands, the pen and the board
are wider. A resting hand also squeezes the paper by 2-3 px locally, so ink
may sit up to 2 px off its mask. The saturation reference is a low
percentile over the take, not the median: in take 23 the hand rested on the
right of the page for most of the take, and the median there was skin, which
let the hand pass as page and put the k of "know" at 40 s instead of 26 s.
Running the video pass again replaces the old `results/observed` folder.

Speed: frames before the hand comes into view and after it has left (until
Finish) are skipped, apart from the last six frames that show the clean page
(take 28: 289 of 377 frames scored). Paper registration stops once the
correlation gains less than 1e-3 per step; the tighter 1e-4 took 2-3x longer
and moved the estimate by about 0.5 px, the same as running more iterations.
Together the video pass takes 13.9 s instead of 34 s for take 28 on a Mac; on
the Pi it took 12 minutes before.

LED-to-tip offset: the offset fitted to the ink on this take (the shift that
puts the LED path on the ink) is compared with the tip calibration, and the
one that puts more LED samples on the ink is used. In every take so far the
fitted offset won (56-71% on the ink against 0-46%); with the calibration,
take 29 was timed a second early from the hand landing on the page.

Check `observed.registered_fraction` in `quality.json`. Paper tracking works
best when the page already holds some older writing. On a blank page, tape the
paper down or draw a few small dark crosses near its corners so the frames
have something to align on. Ink that stays under the hand until it leaves,
with no LED pass over it, is placed just before it was uncovered.

### PiTFT input

For the course Raspberry Pi OS setup with a system-site-packages virtual environment,
install the input modules once if missing.

```bash
sudo apt install python3-evdev python3-rpi.gpio
python main.py studio --fullscreen --input-test
```

The input test does not open the camera or IMU. A yellow ring should appear at
the touched position and each button should display its BCM number. Exit with
Esc, Q or Ctrl+C. The terminal reports the selected touch source and GPIO errors.
Run the following command to start the integrated workflow.

```bash
python main.py studio --fullscreen --with-imu
```

| BCM pin | Preview | Recording | Comparison playback |
| --- | --- | --- | --- |
| 17 | Start | Ignored | Play or pause (pick, with the list open) |
| 22 | CAL with IMU | Finish | Replay (pick, with the list open) |
| 23 | Exit | Cancel and exit | Exit (close, with the list open) |
| 27 | Toggle overlay | Toggle overlay | Open mode list, then next item |

Buttons use active-low inputs with pull-ups. Use `--no-gpio` to disable them.
During preview or recording, tap the image above the buttons to hide them.
Tap again to show them. Space or Enter activates Start or Finish, H toggles
the overlay, and Esc cancels. The preview fills the screen, cropping the sides
or top and bottom only for mismatched aspect ratios. Saved footage retains
the original camera framing without controls.

Studio tries PIGAME_TS or /dev/input/touchscreen, then recognized Linux
touchscreen names, then SDL. Direct evdev defaults to a 270-degree
coordinate transform matching the earlier course project's rotated and
mirrored layout. Test `--touch-rotation 90`, `0`, or `180` if needed.
Use `--touch-device /dev/input/eventN` for a specific touchscreen or
`--touch-device sdl` for desktop-managed pointer events. The rotation setting
only applies to direct evdev. Check permissions on the input device and
GPIO if startup reports access errors. These options apply to Studio including
its comparison player. The separate legacy record-video command keeps its
original immediate recording and manual annotation behavior.


### Hold to record

For a demo without a keyboard, start the launcher once from the project folder,
in the same terminal setup that shows Studio on the PiTFT:

```bash
python main.py launcher --fullscreen
```

The PiTFT then says to hold button 17 (Start in the Studio preview). Holding it
for 2 s starts `studio --fullscreen --green-led --with-imu`; when Studio exits,
the launcher shows the same screen again. The button must be let go between two
starts, so the press that leaves Studio does not start it again. The launcher
releases the GPIO pin and the display before Studio starts. `--pin` and `--hold`
change the button and the time; Studio options go after `--`, for example
`python main.py launcher --fullscreen -- --fullscreen --with-imu`. On a computer
without the buttons, hold Space or Enter on the waiting screen. Esc or Q on the
waiting screen, or Ctrl+C in the terminal, ends the launcher; `--no-screen`
watches the button without drawing anything.

Replay mode list (after processing or with `--open`). By default it lists
Traced (the main replay), Observed, Fused, Photo, Text (OCR) and IMU only; the
earlier methods (Video, Image, Estimated) are listed only with `--all-modes`.
A take with none of Traced, Observed and Fused lists its preferred replay in
their place. The side keys, top to bottom 27, 23, 22, 17,
work as up, down, OK and exit:

| Key | List closed | List open |
|---|---|---|
| 27 | open the list | move up |
| 23 | open the list | move down |
| 22 | replay from the start | choose the highlighted mode |
| 17 | exit | exit |

On the touch screen the list is drawn as large tiles in two columns.

### Session numbering and OCR

Studio creates `data/writing_000001`, `data/writing_000002` and so on.
The next number follows the highest existing numeric folder. Older random
identifiers stay unchanged. `data/latest.txt` holds the latest numbered take
that saved a final photo. Camera metadata includes a UTC start time.
The recording, logs, IMU, marker data and results share the same directory.

Tap **OCR** below the replay or press **F2** to open the multiline editor.
Playback pauses while the editor is open. Use a keyboard connected to the Pi
to type, and tap the field or use the arrow keys to place the cursor.
Enter inserts a line break. Long lines wrap on screen without adding extra
newlines to the saved text. Use the on-screen arrows to move between rows.
**Save**, Ctrl+Enter or GPIO 17 saves the correction. **Cancel**, Escape or GPIO 23
discards the draft. The replay then returns to the same position.
If recognition is unavailable, the field accepts a manual transcript.
Studio stores edits in `results/ocr_corrected.txt` and preserves the original
model output and handwriting. Replay uses the correction when reopened.

The standalone HTML replay has its own **OCR** button. Edits saved in the
browser stay local to that browser and page. Use **Download .txt** to keep
a portable copy, especially if local storage is blocked.

Install the optional local OCR engine in the Pi environment once.

```bash
python -m pip install -r requirements-ocr.txt
python main.py studio --fullscreen --with-imu --green-led --ocr on
```

By default, Studio and process-session use RapidOCR if installed. Pass
`--ocr off` to skip it. RapidOCR detects text boxes on a full-size page containing
only the new ink. Studio groups nearby boxes into rows and sorts each row
from left to right, following the original Pi app. A single detected box
uses the complete ink crop for recognition. Low-confidence results can
also be retried with faint stroke edges. See `results/ocr_input.png`,
`results/ocr.txt` and `results/ocr.json`. Model scores do not measure
transcription accuracy. Failure leaves the replay available. In Fused mode a confident single-line result can suggest where to check
for a repeated stem or a connected letter. The mask still comes from the photo.

Estimated appears for a wide line with a sustained left-to-right LED pass,
a possible pen tap, usable IMU activity and delayed camera observations.
It uses the order proposed by Image and sets its pace using 65% normalized
LED travel and 35% cumulative IMU activity. Sustained stillness gates both contributions. The weights are heuristic.
The start and end are estimates. Inspect Video to compare measured visibility. `video_coverage` divides confirmed pixels by all extracted ink,
including faint edges. It cannot measure how much of the real word was found.

For a named first run use
`--out data/trial_01`. Reprocess an existing fixed-view recording with a saved
final photo in a fresh output directory using the following command.

```bash
python main.py process-session data/trial_01 --out data/comparison_01
python main.py replay data/comparison_01/video
```

Studio saves comparisons under `results/`. Reprocess with `--no-led` to
ignore the saved marker log, or `--retrack-led` to detect it again.
Existing saved results are unchanged until a new output directory is built.

- Image follows centerline order. The total duration comes from the IMU
  writing interval when available, otherwise from path length at 240 pixels/s
  with a 350 ms minimum. Adjacent graph segments have no fixed pause.
- Video preserves observed per-pixel times in `reveal_times` and estimated
  cross-section timing in `stroke_times`. Unconfirmed ink remains hidden.
- Fused uses LED and gyro tip timing when available. Its fallback maps the entire image path onto integrated IMU activity. The window
  uses candidate impacts and sustained motion, with an activity-only fallback.
  Activity is smoothed over about 80 ms. Dips shorter than 120 ms are bridged.
  Longer quiet intervals stop the pen. The LED and video visibility timestamps
  have no effect on the result. Missing video is supported when both page
  references and the final photo are saved alongside frame and IMU logs.
- Estimated uses the LED pass within the motion interval when the line and
  visibility checks pass. Both Fused and Estimated mark all reconstructed
  pixels in `estimated_mask` in `video_timing.npz`. Their timing is inferred.
  Estimated and the IMU fallback retain Image's proposed order.
- Photo displays the final camera image. OCR shows the recognized line.

The PiTFT skips initial idle time. File timestamps use the recording clock
except for Image, which starts at zero. `fusion.without_video_time` counts
ink with no matching video time. `fusion.pauses_s` lists inferred rests.
Sensor validation or insufficient movement can disable Fused and Estimated.
Consult `fusion.reason` for details.

On normal capture completion, `quality.json` reports target and actual rates,
95th percentile and maximum gaps, approximate missed sampling slots, and
when available, the first IMU timestamp minus the first video timestamp and
their overlap. Missing slots are estimates from timestamp gaps. Host arrival
times cannot measure exposure latency or prove actual dropped frames.
The capture report describes input readiness. The results report adds ink
coverage and fusion outcomes.

### Studio IMU processing

Studio keeps raw samples in `imu/imu.csv` and records the calibration in
`imu/metadata.json`. A failed hold or any IMU gap above 50 ms disables fusion
for that take. Video replay remains available. Check `fusion.reason` in
`results/quality.json` and retry with a steady grip.

Offline processing resamples on a uniform clock, subtracts gyro bias, tracks
tilt with a complementary filter and removes gravity. A forward-backward
second-order Butterworth filter smooths acceleration at 4 Hz. After integration,
a 0.15 Hz high-pass filter limits velocity drift. Use `--imu-filter light`
(0.075 Hz), `strong` (0.30 Hz), or `lowpass_only` (no high-pass) to compare.
Use `--gyro-only` to disable accelerometer tilt correction.

`results/imu_filtered.csv` contains linear acceleration, corrected gyro,
estimated velocity, relative displacement and activity on original timestamps.
The Z axis for translation points up. Horizontal axes have no page calibration.
Impact and lift candidates use -1 for unknown, 1 for contact and 0 for lifted.
They are diagnostics. Fused uses filtered acceleration changes, gyro and
activity-gated horizontal speed to refine timing. Video supplies ink locations.
Older recordings without a guided hold keep their original activity calculation.

With usable sensor rows, `motion.csv` contains acceleration change magnitude,
gyro magnitude, angular travel over the last 100 ms, dimensionless activity,
quiet/moving/unknown labels, and rotation candidates. The experimental thresholds
are tuned for approximately 100 Hz. The moving label does not establish contact.
Angular travel integrates gyro magnitude and does not give absolute heading.
Integrated motion can drift and does not establish the physical tip path.

### IMU only (first attempt)

The last entry in the mode list, `IMU only`, draws the relative displacement
from `imu_filtered.csv`: the pen path from the IMU alone, with nothing from the
camera. It covers the writing only (Traced's first to last timed ink, else the
Fused span; 0.1 s before, 0.3 s after) and integrates only there, from velocity
0 at the first ink, so the hand moving into the view adds no drift. The tilt
that removes gravity is still tracked from the hold before Start.

- Filter: tap the drawing (or press F, as the legend says) to switch the velocity high-pass between
  the one the take was processed with (0.15 Hz by default), 0.075 Hz, 0.30 Hz
  and none, each recomputed from the stored low-passed acceleration.
- Auto plane: the best-fit plane of the path, seen from above (`table`) when it
  lies within 35 degrees of horizontal, otherwise `upright` with gravity up. The
  legend gives the plane, its angle and the grid step (1 cm, coarser when the
  path drifted metres).
- Pen sound: when the microphone heard the pen along at least a quarter of the
  writing (as for Traced), the path is thick where the pen was heard on the
  paper and thin where it was silent. Otherwise the legend says why it is unused.

Colour runs purple to yellow with time, the green dot is the start and the red
cross the end. Heading is unknown, so the picture can be turned compared with
the page.

It is there to compare, not to replay: on takes 23, 24, 28 and 29 no letter can
be read with any of the filters. A lower cutoff keeps more drift (no high-pass:
1.2 m on take 29 and take 36, integrated from the first ink), a higher one
removes real strokes, which are slow too. This
is why the project uses the camera for position and the IMU for timing and
motion between frames.

Takes 31 to 36 are single letters (A, B, A, C, E, B) and are no better. The
filter is not the cause. The earlier IMU viewer's own code on these takes gives
paths 14 to 350 cm across, and the Studio pipeline on that viewer's `B` recording
draws the B (3.9 x 4.6 cm). The recordings differ:

| | Earlier `B` | Takes 31 to 36 |
| --- | --- | --- |
| Moving, still to still | 2.2 s | 3.5 to 8.2 s |
| Pen rotation in that time | 88 degrees | 220 to 350 degrees |
| Gravity direction error at the end | 4 degrees | 4 to 32 degrees |
| IMU gaps over 50 ms | none | about 1 s in 32, 33, 35 and 36 (inside the writing on 36) |

Double integration error grows with the square of the time, and a tilt error
of a few degrees leaves about 0.5 to 1 m/s^2 of gravity in the acceleration. On
31 and 34 the pen moved during the hold, so the Pi wrote no `imu_filtered.csv`
and IMU only is not listed. Fitted to the LED track of the same board with the
best scale and rotation, the IMU paths of 32, 33, 35 and 36 are off by 17-27% of
the letter size.

Takes 31 to 38 (words and letter rows, recorded with the Pi idle: 24 fps, no
IMU gaps) were no better. Integrating from the first ink instead of from the
hold changed the error against the LED track from 16-33% to 15-33% of its size,
better on three takes and worse on two; the LED track itself reads `World`,
`ABC` and `ABCDEF`. When the first stroke is hidden from the LED (take 36, see
Traced), Traced's first ink comes after it, and IMU only starts there too.

## Other video replay workflows

The camera can now record the writing process and track a green tip marker using classical OpenCV. Speed and movement direction are calculated from timestamped positions. Contact is explicitly labeled; lost/unknown intervals are preserved. The final photo is replayed with the observed timing.

Read [VIDEO_REPLAY.md](VIDEO_REPLAY.md) for recording, contact controls, calibration, and the complete no-learning workflow. A prepared example is available with `python -m smart_note replay data/video_demo/replay`. To keep an ordinary pen with no marker, use the markerless `ink-replay` command, which times each ink pixel by when it first appears in the video (example: `python -m smart_note replay data/video_ink_demo/replay`).

## Start here

Use Python 3.10 or newer for a new environment. The core code also supports Python 3.9.

```bash
cd ECE5725FinalProjectReplay
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m smart_note demo --out data/my_demo
python -m smart_note replay data/my_demo/replay
```

A prepared synthetic example is already in `data/demo/replay` in this workspace. It is a software example, not evidence from a real handwriting experiment.

The dependency file uses headless OpenCV because pygame provides the window. Avoid installing multiple OpenCV wheel variants in the same environment.

Read [TESTING.md](TESTING.md) for the first hardware session and [DATASET.md](DATASET.md) for collection and model training.

## Implemented features

- Otsu or adaptive ink extraction, component filtering, optional crop and downscaling.
- Topology-preserving skeleton thinning and graph traversal for endpoints, junctions, loops, and dots.
- Editable candidate path order and direction; annotated `stroke_order.png` for inspection.
- Original-color ink reveal, play/pause/restart, speed control, and PNG frame export.
- Optional IMU activity-based replay timing, explicitly a heuristic.
- ISM330DHCX recording with SI units, monotonic timestamps, START/DONE events, and fault-preserved output.
- Raspberry Pi Picamera2 or OpenCV USB camera capture.
- A 320x240 pygame interface for Record / Stop / Capture / Build / Play / Replay / Speed.
- Absolute-pointer/tablet ground-truth collection synchronized to the IMU host clock.
- Optional supervised 1D CNN displacement and pen-state training, inference, session-held-out validation, and trajectory evaluation.
- Experimental affine-calibrated image/IMU path ordering with a backup of the previous paths.

## Build from your own handwriting

Write one large `L`, `C`, or `S` in dark ink on plain white paper. Photograph the paper straight on and crop tightly around the character.

```bash
python -m smart_note build handwriting.jpg --out data/my_L
python -m smart_note replay data/my_L --duration 4
```

For a cluttered photo, specify the crop in original image coordinates:

```bash
python -m smart_note build handwriting.jpg --out data/my_L_cropped \
  --crop 100 80 600 500 --threshold adaptive --min-area 8
```

The crop is `X Y WIDTH HEIGHT`. The default maximum output dimension is 1200 pixels. Use `--max-size` to change it. Paths use processed-image pixels; `crop_xywh` and `scale_xy` in `strokes.json` record the transform back to the photo.

Each output directory contains:

| File | Meaning |
| --- | --- |
| `source.png` | Cropped/resized photo used by replay |
| `ink_mask.png` | Selected ink pixels, white on black |
| `skeleton.png` | One-pixel candidate centerlines |
| `strokes.json` | Paths, order, direction overrides, and processing metadata |
| `stroke_order.png` | Path IDs, red starts, and green initial-direction arrows |

Outputs are created in new directories. Existing experiment directories are rejected rather than overwritten. The `order` and `align` commands intentionally edit the selected `strokes.json`.

## Adjust stroke order

Inspect `stroke_order.png`. If IDs are 0, 1, and 2:

```bash
python -m smart_note order data/my_L --ids 2 0 1 --reverse 0
```

Supply every existing ID exactly once. `--reverse` refers to IDs, not positions in the order. Omitting it clears previous direction overrides. The annotated preview shows the original extraction order; the JSON and replay use the edited order. You can also edit the `order` and `reverse` arrays directly. Keep coordinates inside the original ink mask.

A graph edge is not necessarily one physical pen stroke. Intersections may split one stroke into several paths. Closed-loop starts and directions are ambiguous. Manual ordering is the reliable baseline for the first demonstration.

## Replay and export

```bash
python -m smart_note replay data/my_L --duration 5 --size 640 480
python -m smart_note export data/my_L --out data/my_L_frames --duration 5 --fps 15
```

`--duration` is total drawing time; a 0.15-second gap is added between candidate paths. Space toggles playback, R restarts, and Esc or Q closes the window. The speed button cycles through 0.25x, 0.5x, 1x, 2x, and 4x.

Optional motion timing:

```bash
python -m smart_note replay data/my_L --imu data/sample_001/imu.csv
```

This maps image progress onto the recording's activity profile, preserving low-motion intervals approximately. The recording duration replaces `--duration`. It does not infer contact, actual velocity, or true stroke order. Rotation and pen-up motion also contribute to activity. Raw IMU data is never double-integrated into an asserted physical trajectory.

## Raspberry Pi setup

Use the Pi's existing working PiTFT/display configuration. This project does not change boot overlays, display drivers, or touch calibration.

For Picamera2, use the Raspberry Pi OS package and a virtual environment that can access system packages:

```bash
sudo apt update
sudo apt install python3-venv python3-picamera2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-imu.txt
```

Enable I2C using the Pi's configuration utility if it is not already enabled. This implementation expects ISM330DHCX, identity register `0x6b`, at address `0x6a` by default. Use `--address 0x6b` only if that is your module's bus address. The device identity value and I2C address are different concepts. Accelerometer range is 4 g, gyro range 500 degrees/second, and device ODR 104 Hz. Returned values are m/s^2 and rad/s; polling defaults to 100 Hz.

```bash
python -m smart_note ui --fullscreen --size 320 240 --session-id round_01
```

Tap Record, write the character, tap Stop, then Capture, Build, and Play. Capture waits for exposure to settle; Build performs image extraction in a worker so the interface remains responsive. The UI processes the full photo; use the CLI crop option for precise selection. Camera capture does not run while recording. Use the CLI for learning and experimental fusion.

On desktop, use `--camera opencv` for a USB camera. For replay only, no sensor or camera packages are needed. pygame requires a working SDL display backend; modern Pi OS configurations should run from an active desktop/KMS display. Do not assume legacy framebuffer environment variables alone configure an unconfigured PiTFT.

Standalone capture:

```bash
python -m smart_note record --out data/sample_001 --session-id round_01 --label L --seconds 8
python -m smart_note photo --out data/sample_001/handwriting.jpg
python -m smart_note build data/sample_001/handwriting.jpg --out data/sample_001/replay
```

Omit `--seconds` to stop with Ctrl+C. Data uses one monotonic host origin. Samples timestamp the start of sequential sensor reads, not a hardware FIFO timestamp. Raw acceleration retains gravity. See `metadata.json` for observed sampling rate and status.

## Project structure

```text
smart_note/
  cli.py                    Command-line dispatch
  pipeline.py               Image artifacts, reload, and export
  capture/
    record_imu.py           ISM330DHCX and fault-preserving CSV recorder
    capture_photo.py        Picamera2 and USB camera still capture
    ground_truth.py         Calibrated pointer/tablet plus synchronized IMU
  vision/
    extract_ink.py          Thresholding and NumPy skeleton thinning
    extract_strokes.py      Skeleton graph paths and manual ordering
  replay/
    replay_engine.py        Original pixel ownership and reveal times
    pitft_ui.py             Desktop/Pi touchscreen interface
  models/
    dataset.py              CSV validation and synchronized resampling
    trajectory.py           Optional CNN training and prediction
    align_to_image.py       Experimental calibrated candidate ordering
    evaluate.py             Trajectory metrics and overlay
```

## Verification and limitations

Run software checks with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The PyTorch smoke test is skipped when PyTorch is absent. Install `requirements-ml.txt` on the training computer to enable it. See [docs/VERIFICATION.md](docs/VERIFICATION.md) for the checks actually run in this workspace.

The software is implemented, but hardware performance and scientific reconstruction quality require your experiments. No trained model or measured accuracy is supplied. CNN training needs paired trajectories, matching sensor mounting and coordinate calibration. Affine calibration is supplied explicitly; alignment is a nearest-path baseline, not DTW or globally optimized fusion.

Replay assigns each ink pixel to its nearest centerline point. This preserves the processed photo's final ink and avoids a broad circular reveal brush. At overlapping strokes, the photo cannot identify which ink belongs to which pass, so crossing order can still be wrong. Final ink coverage does not validate stroke order or timing. Thresholding can lose faint ink or include paper texture; inspect the mask first. Crop/resizing changes the original photo resolution. The image-only route orders strokes line by line (top to bottom, then left to right) when a blank band separates the lines; lines that touch, for example a descender reaching the next line, are treated as one line. Leave a little space between lines. Estimated assumes one left-to-right pass and is skipped on multi-line pages. The video route adds explicit projective mapping and colored tip-proxy tracking; it does not automatically detect physical contact, solve hand occlusion, or estimate the true 3D tip from a distant marker.

## Offline LED motion study

See `data/led_study/LED-Motion.html` for the three-take experiment.
Run the analysis on the existing processed takes with the following command.

```bash
python -m smart_note.replay.led_experiment --root data/replay_comparison --out data/new_led_study
```

The command produces per-word CSV, JSON and NumPy files. The interactive
page is a snapshot of the original experiment. The code uses the three
manually selected time windows in `led_experiment.py` and expects the
`full/` subfolder of each word, including retracked LED and filtered IMU.
It does not alter Studio defaults.

Each trial estimates a clock offset and a regularized linear map from the
other two recordings. Three gyro channels (rad/s) map to camera-plane
velocity (px/s). Integrating that velocity between LED detections and
distributing endpoint error over elapsed time keeps observed LED positions
fixed. The system marks gaps longer than 150 ms as breaks. The 24 Hz
comparison averages sensor channels in bins before fitting a separate map.
No model is fit to the tested word for the withheld-frame metrics.
The method and manually selected windows were explored on these same
three recordings, so this is a pilot study.

`validation.csv` compares gyro-only velocities with camera velocities.
`path.csv` contains the interpolated marker and page-plane estimates.
The positive x axis points right and positive y points down. Angles are
clockwise from positive x. The direction test skips reference speeds at or
below 75 px/s. The speed and position errors are mean absolute speed
difference and mean Euclidean distance. Heading error is the median unsigned
angle between velocity vectors. The test withholds each eligible frame
individually, preserving both neighbors.

A separate affine fit aligns the trajectory with unordered ink skeleton
pixels. The nearest passage supplies each ink pixel's time without reading
the Image stroke order. `path.npz` includes those estimates and distances.
The eight-pixel support threshold only measures spatial agreement with
the same ink used for registration. A single light cannot establish pen
contact. Repeated passes may share ink, and the display shows it once.

### White-paper replay and closed turns

Fused checks enclosed ink regions for a matching turn in the LED and gyro
path. It compares both directions and possible starting points by distance
along the curve. A matching turn can recover a short false lift (up to
100 ms). A tracking break or a longer lift blocks that correction.
`fusion.closed_turns` records the inferred times and direction. In tip.csv,
`raw_distance_px` is the distance to the skeleton before loop correction.
Spatial agreement after fitting cannot validate the true contact sequence.

Export one or more processed session directories with a complete fused
timeline. The HTML player runs offline. Press Play to start on blank paper,
or use a slow-motion button to review a detected turn.

```bash
python3 -m smart_note.replay.paper data/writing_000003/results --out Replay.html
```

### Pen passes and ink weight

With `fusion.playback=centerline_passes`, nearby LED observations provide
time and direction cues for joined centerlines. The player schedules one pass
at a time, assigning the width of each stroke to its centerline. Short
branches, crossings, bowl exits and descender returns use geometric
heuristics. The resulting order and local speed are estimates. Closed turns
store playback times separately from the measured tracking window.

The paper player and Studio use local contrast to soften faint camera edges.
The Ink weight control changes display opacity without modifying the
recording, OCR input or stored ink mask. A camera image alone cannot
establish the physical width of the pen nib.


### Connected handwriting and return passes

Studio uses the normal `--with-imu --green-led --ocr on` options.
A brief apparent lift may be reclassified as drawing if a continuous
LED track reverses near one ink component and the mapped gyro agrees.
See `fusion.contact_bridges`, `drawing_intervals_s` and `lift_candidates_s`.
These describe inferred motion, not measured pressure.

An ASCII word scored at least 0.82 can propose lowercase p, l and final y
regions. Stem geometry and a sensed vertical reversal must also match.
The character locations are approximate. See `fusion.joined_passes` for
the accepted regions and timing. Other characters keep ordinary fusion.
An unavailable or uncertain transcript leaves the sensor workflow usable.

In fused/video_timing.npz, optional return_times and first_share store the
second reveal time and initial fraction of the ink for each pixel. A return
adds the remaining density. This is a two-pass estimate, not a pressure
measurement. Both passes stay within the captured ink mask. No missing
portion of a closed letter is supplied by a font. A flattened or open
loop in the source may remain flattened or open in the final frame.
