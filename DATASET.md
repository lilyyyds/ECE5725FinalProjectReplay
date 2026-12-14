# Synchronized Dataset and Optional Learning

## Sample layout

```text
dataset/
  L_round1_001/
    imu.csv
    trajectory.csv
    metadata.json
    events.json
    handwriting.jpg
    calibration.json
```

The photo is optional for training but required for image reconstruction. The built-in tablet collector saves `tablet_ink.png` as a visualization; it is not a photograph of physical ink.

`imu.csv`:

```csv
timestamp_ns,ax,ay,az,gx,gy,gz
0,0.12,0.04,9.72,0.01,0.03,0.00
10000000,0.18,0.07,9.69,0.02,0.04,0.01
```

Acceleration is m/s^2, rotation is rad/s. Existing recorder CSVs with `t_seconds,ax_m_s2,ay_m_s2,az_m_s2,gx_rad_s,gy_rad_s,gz_rad_s` are also accepted. Do not use baseline-subtracted delta columns as raw IMU measurements.

`trajectory.csv`:

```csv
timestamp_ns,x_mm,y_mm,pen_down
0,10,20,1
10000000,10.2,20.1,1
```

`metadata.json` must contain a nonempty recording-round identifier:

```json
{"session_id": "round_01", "label": "L"}
```

Timestamps must be finite, strictly increasing, and use the same origin across IMU and trajectory files. Device clocks from separate computers need explicit synchronization before import; the loader cannot infer their offset. Coordinates must use a calibrated common physical scale, axis direction, and sensor orientation. Use `pen_down` 0 or 1. Pen-up coordinates still describe actual tip travel.

The loader clips to temporal overlap, linearly interpolates IMU and XY to the model rate, and uses previous-state sampling for pen contact. It does not repair missing spans, track camera occlusion, or infer synchronization. Inspect gaps before training.

## Built-in tablet/pointer collector

Connect an absolute-mapped drawing tablet to the same host that reads the pen-mounted IMU. Use a Pi desktop/monitor large enough for the 800x600 capture window. The pen button must map to the primary pointer button. Calibrate physical tablet millimeters to canvas pixels and ensure isotropic mapping. The numeric value below is only an example; replace it with your measurement.

```bash
python -m smart_note ground-truth --out dataset/L_round1_001 \
  --session-id round_01 --label L --mm-per-pixel 0.1
```

Draw below the header, then press Esc to stop and save. IMU and pointer samples share one host monotonic origin. Coordinates are polled near 100 Hz; OS/tablet latency remains. Contact uses the pointer button, not raw pressure. A mouse can demonstrate this interface but is not valid pen trajectory ground truth. Relative-pointer acceleration is unsuitable for calibrated physical trajectories.

For a device with a native timestamped pen-coordinate API, export to the same CSV schema and document the clock transform and calibration. The separate [video workflow](VIDEO_REPLAY.md) now records colored marker trajectories in image pixels. Those observations are tip proxies, not automatically calibrated physical ground truth; do not feed them into supervised training as millimeter labels without physical calibration and validation.

## Train and predict

Install optional dependencies on a training computer:

```bash
python -m pip install -r requirements-ml.txt
python -m smart_note train dataset --out models/trajectory.pt \
  --validation-sessions round_03 --epochs 50 --hz 100
python -m smart_note predict dataset/L_round3_001/imu.csv \
  --model models/trajectory.pt --out data/prediction.csv
```

Provide at least one training round and a different validation round. All samples from `round_03` are excluded from training. Normalization is computed from training data only. The best validation-loss checkpoint is saved, with training/validation paths and preprocessing parameters; epoch losses go to `trajectory.history.json`.

The network has two temporal convolution layers and a three-channel output: XY displacement and pen-contact logit. Training combines Huber displacement loss with binary contact loss. The first displacement is excluded from regression loss. Predicted displacements are accumulated from a zero origin; they are not absolute page coordinates. The model uses future context and is intended for offline reconstruction.

This is a small baseline, not a pretrained handwriting model. Start with L, C, S, A, and H across repeated independent rounds. Validate on a genuinely held-out round before making claims. For unbiased final results, retain another test round that is not used for model selection.

## Evaluation

```bash
python -m smart_note evaluate data/prediction.csv \
  --truth dataset/L_round3_001/trajectory.csv --out data/evaluation_01
```

Outputs are `metrics.json` and `trajectory_overlay.png`. Metrics include translation-aligned XY RMSE, mean distance, endpoint drift, and contact accuracy. The overlay includes pen-up travel. No scaling or rotation fitting hides shape error. Stroke-order and onset/offset timing accuracy require separately annotated stroke identities/events and are not automatically scored here.

## Experimental fusion

Provide a JSON 2x3 affine matrix mapping predicted relative millimeters into the processed replay image's pixel coordinates. Account for crop, resize, axis direction, and the predicted zero origin. Three non-collinear known correspondences can define an affine transform; obtain them from calibration, not guessed matching to a held-out trajectory. Identity below is only a format example, not a usable calibration for arbitrary photos.

```json
[[1, 0, 0], [0, 1, 0]]
```

```bash
python -m smart_note align data/my_L --prediction data/prediction.csv --affine calibration_affine.json
python -m smart_note replay data/my_L
```

The matcher finds nearby predicted pen-down samples for each candidate image path and sorts paths by median matched sample index. It reverses paths according to endpoint time order. It saves `strokes.before_alignment.json` before changing `strokes.json`, and refuses a second alignment while that backup exists. Restore the backup to undo the operation.

This is a constrained baseline; it does not implement DTW, global order optimization, or automatic camera-to-tablet calibration. Large mean pixel residuals indicate poor calibration or predictions. Ambiguous crossings and non-monotonic matches require manual review. Learned alignment changes order/direction; use `--imu` separately for the activity-timing heuristic.
