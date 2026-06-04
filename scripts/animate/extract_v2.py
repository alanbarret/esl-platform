#!/usr/bin/env python3
"""
Extract 3D landmarks using MediaPipe's Tasks API (HandLandmarker + PoseLandmarker)
with three accuracy-improving stages:

  1. ROI auto-crop  - first pass scans a stride of frames to find an upper-body
                      ROI that covers head + shoulders + hand range across the
                      whole clip. Second pass runs MediaPipe on a tight crop
                      that's RESIZED to the original frame size, so hands and
                      fingers get many more pixels (the biggest win on lower-
                      resolution source videos).

  2. Higher model complexity - the pose model is already 'full'. The hand
                      detector runs with bumped confidence thresholds and
                      a tight tracking gate so hands aren't dropped frame-to-
                      frame as easily.

  3. One-Euro filter - applied to every landmark XYZ before saving. Removes
                      per-frame jitter without lagging real motion.

Output JSON format (identical to before, retarget_digihuman.py-compatible):
{
  "fps": float,
  "frames": [
    {
      "pose":     [[x,y,z,visibility], ... 33],   # pose_world_landmarks (meters)
      "pose_img": [[x,y,z,visibility], ... 33],   # pose image-normalized (0..1)
      "lh":       [[x,y,z], ... 21] or None,      # left hand world  (METERS)
      "rh":       [[x,y,z], ... 21] or None,      # right hand world (METERS)
      "lh_img":   [[x,y,z], ... 21] or None,      # left hand image-relative
      "rh_img":   [[x,y,z], ... 21] or None,      # right hand image-relative
    }, ...
  ],
  "world_landmarks": true,
  "has_hands": true,
  "roi": [x0, y0, x1, y1]      # crop window used (image coords)
}
"""
import sys
import argparse
import json
import math
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions,
    PoseLandmarker, PoseLandmarkerOptions,
    RunningMode,
)


MODELS_DIR = '/root/.openclaw/workspace/esl-platform/data/mediapipe_models'


# ---------------------------------------------------------------------------
# One-Euro filter
# ---------------------------------------------------------------------------
# Reference: https://gery.casiez.net/1euro/
# Removes jitter while preserving fast motion. Per-scalar; we filter each
# landmark coordinate independently. Tuning: smaller `min_cutoff` is smoother
# but laggier; bigger `beta` makes it react faster to actual motion.


class _OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self._x_prev is None:
            self._x_prev = x
            self._t_prev = t
            return x
        dt = max(1e-6, t - self._t_prev)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class LandmarkFilter:
    """One-Euro filter per coordinate of a [N, C] landmark sequence.

    Reset state lazily when a frame's count of dimensions changes (e.g.
    when hand goes from None to detected and back).
    """
    def __init__(self, min_cutoff=1.0, beta=0.05):
        self._filters = {}   # (key, dim) -> _OneEuro
        self.min_cutoff = min_cutoff
        self.beta = beta

    def reset(self, key=None):
        if key is None:
            self._filters.clear()
        else:
            for k in list(self._filters.keys()):
                if k[0] == key:
                    del self._filters[k]

    def filter_landmark(self, key, landmarks, t):
        """landmarks: list of lists (each inner has 3 or 4 values)."""
        if not landmarks: return landmarks
        out = []
        for i, lm in enumerate(landmarks):
            new_lm = list(lm)
            for c in range(min(3, len(lm))):  # only filter x,y,z, not visibility
                fkey = (key, i, c)
                f = self._filters.get(fkey)
                if f is None:
                    f = _OneEuro(self.min_cutoff, self.beta)
                    self._filters[fkey] = f
                new_lm[c] = f(lm[c], t)
            out.append(new_lm)
        return out


# ---------------------------------------------------------------------------
# Landmark helpers
# ---------------------------------------------------------------------------

# Pose landmark indices (BlazePose 33-point)
LM_NOSE = 0
LM_L_SHOULDER = 11; LM_R_SHOULDER = 12
LM_L_ELBOW = 13;    LM_R_ELBOW = 14
LM_L_WRIST = 15;    LM_R_WRIST = 16
LM_L_HIP = 23;      LM_R_HIP = 24


def _create_landmarkers():
    """Build PoseLandmarker + HandLandmarker."""
    pose_opts = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=f'{MODELS_DIR}/pose_landmarker_full.task'),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=f'{MODELS_DIR}/hand_landmarker.task'),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return (PoseLandmarker.create_from_options(pose_opts),
            HandLandmarker.create_from_options(hand_opts))


def _first_pass_roi(video_path, max_samples=24):
    """Scan a stride of frames once to determine an upper-body ROI.

    Returns (x0, y0, x1, y1) in pixel coords. Pads the bbox so MediaPipe
    has room around the body. If no pose is detected, returns the full frame.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if n_total <= 0:
        cap.release()
        return None
    stride = max(1, n_total // max_samples)

    pose_lm, _ = _create_landmarkers()

    # Bounds tracked across sampled frames (image-normalized coords 0..1).
    xs_min, ys_min, xs_max, ys_max = [], [], [], []
    try:
        for i in range(0, n_total, stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            if not ok: break
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(i * 1000 / fps)
            res = pose_lm.detect_for_video(mp_image, ts_ms)
            if not res.pose_landmarks or not res.pose_landmarks[0]:
                continue
            pl = res.pose_landmarks[0]
            # Only consider the upper body: nose, shoulders, elbows, wrists, hips.
            ix = [LM_NOSE, LM_L_SHOULDER, LM_R_SHOULDER, LM_L_ELBOW, LM_R_ELBOW,
                  LM_L_WRIST, LM_R_WRIST, LM_L_HIP, LM_R_HIP]
            xs = [pl[j].x for j in ix]
            ys = [pl[j].y for j in ix]
            xs_min.append(min(xs)); xs_max.append(max(xs))
            ys_min.append(min(ys)); ys_max.append(max(ys))
    finally:
        pose_lm.close()
        cap.release()

    if not xs_min:
        return (0, 0, w0, h0)

    # Union of all samples.
    nx0 = min(xs_min); nx1 = max(xs_max)
    ny0 = min(ys_min); ny1 = max(ys_max)

    # Pad by ~20% on each side for hand motion outside the recorded extremes,
    # and clamp to [0, 1].
    pad_x = 0.20 * (nx1 - nx0 + 1e-6)
    pad_y = 0.25 * (ny1 - ny0 + 1e-6)
    nx0 = max(0.0, nx0 - pad_x); nx1 = min(1.0, nx1 + pad_x)
    ny0 = max(0.0, ny0 - pad_y); ny1 = min(1.0, ny1 + pad_y)

    # Convert to pixel coords, even values, minimum size sanity.
    x0 = int(nx0 * w0); x1 = int(nx1 * w0)
    y0 = int(ny0 * h0); y1 = int(ny1 * h0)
    # Force minimum crop area: 50% of frame in each dim.
    if (x1 - x0) < w0 * 0.5:
        cx = (x0 + x1) // 2
        half = int(w0 * 0.25)
        x0 = max(0, cx - half); x1 = min(w0, cx + half)
    if (y1 - y0) < h0 * 0.5:
        cy = (y0 + y1) // 2
        half = int(h0 * 0.25)
        y0 = max(0, cy - half); y1 = min(h0, cy + half)
    # Even dimensions for clean resampling.
    if (x1 - x0) % 2: x1 -= 1
    if (y1 - y0) % 2: y1 -= 1
    return (x0, y0, x1, y1)


def _assign_side(pose_img, hand_landmarks, idx, handedness):
    """Assign the detected hand to subject-left/right by image-space proximity
    to the pose's L_WRIST/R_WRIST landmarks.

    MediaPipe HandLandmarker's `handedness` label assumes selfie/mirrored
    view, so it's unreliable for non-mirrored videos. We use position-based
    assignment as the primary heuristic.
    """
    if pose_img is None or hand_landmarks is None or idx >= len(hand_landmarks):
        label = handedness[idx][0].category_name
        return 'L' if label == 'Left' else 'R'
    hwrist = hand_landmarks[idx][0]
    l_pose = pose_img[LM_L_WRIST]
    r_pose = pose_img[LM_R_WRIST]
    dl = (l_pose[0] - hwrist.x) ** 2 + (l_pose[1] - hwrist.y) ** 2
    dr = (r_pose[0] - hwrist.x) ** 2 + (r_pose[1] - hwrist.y) ** 2
    return 'L' if dl < dr else 'R'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video')
    ap.add_argument('output_json')
    ap.add_argument('--max-frames', type=int, default=None)
    ap.add_argument('--no-crop',  action='store_true',
                    help='Disable ROI auto-crop (process the whole frame).')
    ap.add_argument('--no-filter', action='store_true',
                    help='Disable the One-Euro temporal filter on landmarks.')
    ap.add_argument('--roi-samples', type=int, default=24,
                    help='Number of frames to sample for ROI discovery (default 24).')
    args = ap.parse_args()

    # ----- Stage 1: discover the upper-body ROI -----
    cap_meta = cv2.VideoCapture(args.video)
    if not cap_meta.isOpened():
        print(f"Could not open video: {args.video}")
        sys.exit(1)
    fps = cap_meta.get(cv2.CAP_PROP_FPS) or 25.0
    n_total = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT))
    w0 = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_meta.release()
    print(f"Video: {args.video} | {fps:.1f}fps | {n_total} frames | {w0}x{h0}")

    if args.no_crop:
        roi = (0, 0, w0, h0)
        print("ROI crop disabled (using full frame)")
    else:
        t0 = time.time()
        roi = _first_pass_roi(args.video, max_samples=args.roi_samples) or (0, 0, w0, h0)
        print(f"ROI: {roi}  (discovered in {time.time()-t0:.1f}s)")
    x0, y0, x1, y1 = roi
    cw, ch = x1 - x0, y1 - y0
    if cw <= 0 or ch <= 0:
        roi = (0, 0, w0, h0); x0, y0, x1, y1 = roi; cw, ch = w0, h0

    # We resize the crop back to (w0, h0) so MediaPipe sees a higher-density
    # image of the upper body. Image-relative landmarks come out in [0..1]
    # within the CROP; we have to map back to the original frame.

    # ----- Stage 2: per-frame extraction on cropped+resized frames -----
    cap = cv2.VideoCapture(args.video)
    pose_lm, hand_lm = _create_landmarkers()
    lm_filter = LandmarkFilter(min_cutoff=1.0, beta=0.05) if not args.no_filter else None

    frames = []
    try:
        i = 0
        while True:
            ok, img = cap.read()
            if not ok: break
            if args.max_frames and i >= args.max_frames: break

            # Crop + upscale to the original image size for high-res inference.
            crop = img[y0:y1, x0:x1]
            if crop.shape[1] != w0 or crop.shape[0] != h0:
                crop = cv2.resize(crop, (w0, h0), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(i * 1000 / fps)

            pose_res = pose_lm.detect_for_video(mp_image, ts_ms)
            hand_res = hand_lm.detect_for_video(mp_image, ts_ms)

            f = {'pose': None, 'pose_img': None,
                 'lh': None, 'rh': None,
                 'lh_img': None, 'rh_img': None}

            # ---- pose_world is INVARIANT to image cropping (in metric meters).
            if pose_res.pose_world_landmarks and pose_res.pose_world_landmarks[0]:
                pwl = pose_res.pose_world_landmarks[0]
                f['pose'] = [[lm.x, lm.y, lm.z,
                              lm.visibility if lm.visibility else 1.0] for lm in pwl]
            # ---- pose_img is in CROP-NORMALIZED [0..1]; map back to ORIGINAL frame.
            if pose_res.pose_landmarks and pose_res.pose_landmarks[0]:
                pl = pose_res.pose_landmarks[0]
                f['pose_img'] = [_to_orig_norm(lm.x, lm.y, lm.z, lm.visibility,
                                                x0, y0, cw, ch, w0, h0) for lm in pl]

            # ---- Hand assignment by image-space proximity to pose wrists.
            n_hands = max(
                len(hand_res.hand_world_landmarks) if hand_res.hand_world_landmarks else 0,
                len(hand_res.hand_landmarks) if hand_res.hand_landmarks else 0,
            )
            sides = []
            for idx in range(n_hands):
                sides.append(_assign_side(f['pose_img'], hand_res.hand_landmarks,
                                          idx, hand_res.handedness))

            # hand_world: hand-LOCAL metric coords (invariant to crop).
            if hand_res.hand_world_landmarks:
                for idx, hlm in enumerate(hand_res.hand_world_landmarks):
                    key = 'lh' if sides[idx] == 'L' else 'rh'
                    f[key] = [[p.x, p.y, p.z] for p in hlm]
            # hand_landmarks: crop-normalized image coords -> map back.
            if hand_res.hand_landmarks:
                for idx, hlm in enumerate(hand_res.hand_landmarks):
                    key = 'lh_img' if sides[idx] == 'L' else 'rh_img'
                    f[key] = [[_remap_x(p.x, x0, cw, w0),
                               _remap_y(p.y, y0, ch, h0),
                               p.z] for p in hlm]

            # ---- Stage 3: One-Euro filter (temporal smoothing).
            if lm_filter is not None:
                t_sec = i / fps
                for k in ('pose', 'pose_img', 'lh', 'rh', 'lh_img', 'rh_img'):
                    if f[k] is not None:
                        f[k] = lm_filter.filter_landmark(k, f[k], t_sec)

            frames.append(f)
            i += 1
            if i % 30 == 0:
                print(f"  ...{i} frames")
    finally:
        pose_lm.close()
        hand_lm.close()
        cap.release()

    out = {
        'fps': fps,
        'frames': frames,
        'world_landmarks': True,
        'has_hands': True,
        'metric_world_hands': True,
        'roi': list(roi),
    }
    with open(args.output_json, 'w') as f:
        json.dump(out, f)
    print(f"Wrote {args.output_json} ({len(frames)} frames)")
    print(f"  Pose detected:     {sum(1 for f in frames if f['pose'])}/{len(frames)}")
    print(f"  Pose image:        {sum(1 for f in frames if f['pose_img'])}/{len(frames)}")
    print(f"  Left hand world:   {sum(1 for f in frames if f['lh'])}/{len(frames)}")
    print(f"  Right hand world:  {sum(1 for f in frames if f['rh'])}/{len(frames)}")


def _remap_x(nx, x0, cw, w0):
    """Map a crop-normalized x in [0..1] back to the original image's x in [0..1]."""
    return (x0 + nx * cw) / w0


def _remap_y(ny, y0, ch, h0):
    return (y0 + ny * ch) / h0


def _to_orig_norm(nx, ny, nz, vis, x0, y0, cw, ch, w0, h0):
    """Remap a pose landmark from crop-normalized to original-image-normalized."""
    return [_remap_x(nx, x0, cw, w0),
            _remap_y(ny, y0, ch, h0),
            nz,
            vis if vis else 1.0]


if __name__ == '__main__':
    main()
