# Video-Guided Replay Implementation Plan

**Goal:** Implement the accepted non-learning camera route: detect a colored tip marker, retain timestamped positions/contact labels, compute motion, and reveal original ink in observed time order.
**Architecture:** Color segmentation tracks a single marker. Capture stores video plus real per-frame timestamps and explicit contact annotations, optionally alongside the existing IMU recorder. Offline tracking exports lost observations instead of interpolating through occlusions. A calibrated video-to-photo mapping projects observations onto the processed ink, producing a measured-time reveal map consumed by the existing playback UI.
**Tech stack:** Existing NumPy, headless OpenCV, pygame. No new mandatory dependencies.

## Constraints and choices

- All file content and UI text remain English; chat explanations may be Chinese.
- No neural model is required. Existing optional learning commands remain available.
- Default HSV range targets green; user-adjustable thresholds and area limits.
- A colored marker represents a tip proxy, not automatically the physical point of contact. Fixed-offset calibration is not assumed.
- Contact is explicit manual annotation or imported timestamped states. Unknown is -1; no contact inference from movement or final-photo proximity.
- Identity mapping requires explicit same-view confirmation and matching image dimensions. Otherwise require a calibrated homography.
- Lost/unknown/pen-up intervals and large sampling gaps never generate connecting lines.
- Unobserved ink stays hidden; report coverage rather than inventing timing to force full reconstruction.
- Live host timestamps are frame-receipt times, not exposure timestamps. A sidecar is authoritative; imported fixed-FPS video requires an explicit assumption when no sidecar exists.

## Tasks

- [x] Tracking and motion: HSV marker selection, ambiguity/jump rejection, strict observations and timestamp parsing, direction/velocity calculation.
- [x] Video analysis: process recorded files, sidecar/contact integration, trajectory CSV, diagnostic overlay and quality report.
- [x] Measured replay: projection/crop/resize mapping, gap-safe path reveal, persisted time map, playback/export integration.
- [x] Live capture: Picamera2/OpenCV, manual contact controls, original video and clean-photo save, shared optional IMU clock.
- [x] CLI, synthetic video demo, English usage/testing guide.
- [x] Regression suite and independent review; document untested hardware.

## Verification focus

Reject duplicate timestamps and invalid calibration. Keep gaps and pen-up travel out of ink replay. Verify speed units and no estimates across missing observations. Reject ambiguous competing markers. Preserve original colors and old image-only behavior. Refuse overwriting recordings. Retain incomplete sessions and readable error status after device failure.

## Completion record

Implemented capture, offline tracking, contact-event import, calibrated measured replay, motion CSV, CLI commands, a synthetic video, and English documentation. Independent review identified a live contact-transition loss between frames; a failing regression reproduced it, and per-frame segment breaks now survive capture, tracking, and replay. All 35 software tests pass; the one optional ML test remains skipped because PyTorch is absent. Physical hardware validation remains deferred.

Ruling: contact remains manual/imported instead of guessed from marker motion; this preserves the distinction between visible position and actual paper contact. Ruling: output speed is explicitly pixels/second and direction is image-plane motion angle, not physical pen tilt. Ruling: missing visual intervals remain unobserved; the IMU is logged synchronously but is not used to invent trajectories.
