# Verification Record

## Executed in this workspace

- `python3 -m pytest -q`: 22 passed, 1 skipped.
- Synthetic L creation through the CLI, then 11 exported frames at 5 FPS over 2 seconds.
- Visual inspection of a 0%, 25%, 50%, 75%, 100% contact sheet.
- pygame replay loop under SDL's dummy video/audio drivers, including an automatically posted quit event.
- A 320x240 software-rendered UI capture at `data/demo/ui_preview.png`.
- CLI help for all subcommands.
- Python compilation with cache redirected to `/tmp/ece5725-replay-pycache` because the host's default cache location is outside writable roots.
- Scan of all project Python, Markdown, JSON, TOML, and text files for CJK characters: none found.

The tests cover original ink preservation, monotonic reveal, completion, disconnected components, loops, branches, dots, manual order validation, crop transforms, output overwrite refusal, pause/restart/speed, activity timing, sensor faults, shared time origins, strict CSV timestamps, pen-up labels, session split separation, evaluation metrics, exported frames, and the basic UI loop.

An independent reviewer found three concrete defects. Each was reproduced by a new failing test and fixed: tiny-component thinning loss, cross-component reveal leakage, and floating-point endpoint loss. The complete suite was rerun after the fixes.

The host already has GUI OpenCV and pygame wheels that emit duplicate SDL class warnings on macOS when loaded in one process. The software-rendered UI check completed, but native desktop display stability in that existing environment is not established. The project dependencies use `opencv-python-headless` with pygame to avoid loading an unnecessary second GUI backend in a fresh environment; the host's global packages were not changed.

## Not executed

- Physical ISM330DHCX communication, noise calibration, and sustained sampling performance.
- Picamera2 or USB camera capture.
- Physical PiTFT display/touch configuration and coordinate calibration.
- Physical absolute-tablet capture and end-to-end latency measurement.
- The PyTorch training/inference smoke test, because PyTorch is not installed here. It is included as `tests/test_ml_optional.py` and runs after installing the optional ML dependencies.
- Training on real paired handwriting data or scientific accuracy comparison.

No hardware performance, model accuracy, or recovery of true physical stroke order is asserted. Use TESTING.md for the first physical test session.

## Video-guided workflow verification

After the no-learning video extension: `python3 -m pytest -q` reports **35 passed, 1 skipped**. Python compilation also passed with the writable cache prefix.

Additional checks cover color marker detection, ambiguity and jump rejection, velocity reset at tracking gaps, real sidecar timing, manual contact import, between-frame contact transitions, video/frame-count mismatch, calibration degeneracy, crop/resize projection, measured pause timing, missing ink preservation, existing replay compatibility, and a simulated live-camera fault with saved partial output. The live loop was exercised with synthetic camera frames under SDL dummy drivers; no physical camera was opened.

The synthetic video demo contains a pause and pen-up travel. All 714 selected ink pixels receive observed timing in this controlled example. A timestamped contact sheet at `data/video_demo/replay_preview.png` was inspected. This is not a real handwriting accuracy result.

Independent review found a live-capture contact-state loss when DOWN/UP transitions occurred between frames. The regression failed before the fix and passed after per-frame segment breaks were persisted and propagated into measured replay. No additional important findings were reported.

Physical marker-to-tip accuracy, occlusion rates, paper calibration, actual frame/exposure latency, contact labeling latency, and synchronized IMU performance remain unverified. The original optional PyTorch skip does not affect any video workflow command.
