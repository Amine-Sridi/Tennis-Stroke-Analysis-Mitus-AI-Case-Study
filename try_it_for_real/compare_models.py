"""Compare 4 pose models on the two Mixkit clips: MediaPipe (baseline), YOLO11x-pose, RTMPose-x, ViTPose+-huge.

Run (from the project folder):  python try_it_for_real/compare_models.py
Step 1 runs each model once and caches its output in try_it_for_real/poses/ (delete a file to re-run that model).
Step 2 prints the comparison and draws try_it_for_real/plots/compare_<clip>.png.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

OUT = "try_it_for_real/"
CLIPS = {"serve": "data/mixkit-man-doing-a-tennis-serving-23025-hd-ready.mp4",
         "groundstroke": "data/mixkit-tennis-player-hitting-the-ball-during-a-game-47278-hd-ready.mp4"}
# The arm we care about. Order everywhere: left shoulder, right shoulder, right elbow, right wrist.
COCO = [5, 6, 8, 10]
BLAZEPOSE = [11, 12, 14, 16]
# Frames checked by eye: contact, and the hardest frames (blur in the swing, body cut off at the frame edge).
CONTACT = {"serve": 207, "groundstroke": 201}
# Metrics only on the stroke itself, where the hitting arm is in view (picked by eye). Outside it the arm is
# often out of frame: every model is guessing, so their disagreement says nothing.
ACTION = {"serve": (60, 216), "groundstroke": (180, 231)}
SHOW = {"serve": [97, 186, 192, 198, 207, 212], "groundstroke": [96, 128, 160, 195, 201, 213]}


def frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, bgr = cap.read()
        if not ok:
            return
        yield bgr


def largest(boxes):
    """Index of the biggest box (x1, y1, x2, y2): the player, not someone in the background."""
    return int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))


def run_mediapipe(path):
    import mediapipe as mp
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="models/pose_landmarker_heavy.task"),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS)
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lm:
        for i, bgr in enumerate(frames(path)):
            h, w = bgr.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            if not res.pose_landmarks:
                yield None
                continue
            p = res.pose_landmarks[0]
            yield [(p[k].x * w, p[k].y * h, p[k].visibility) for k in BLAZEPOSE]


def run_yolo(path):
    from ultralytics import YOLO
    model = YOLO("models/yolo11x-pose.pt")
    for bgr in frames(path):
        r = model(bgr, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            yield None
            continue
        j = largest(r.boxes.xyxy.cpu().numpy())
        xy, c = r.keypoints.xy[j].cpu().numpy(), r.keypoints.conf[j].cpu().numpy()
        yield [(*xy[k], c[k]) for k in COCO]


def run_rtmpose(path):
    from rtmlib import Body
    body = Body(mode="performance", backend="onnxruntime", device="cpu")  # YOLOX-x detector + RTMPose-x
    for bgr in frames(path):
        kp, sc = body(bgr)
        if len(kp) == 0:
            yield None
            continue
        # rtmlib returns no boxes: take the person whose keypoints spread widest
        spread = [np.ptp(k[:, 0]) * np.ptp(k[:, 1]) for k in kp]
        j = int(np.argmax(spread))
        yield [(*kp[j][k], sc[j][k]) for k in COCO]


def run_vitpose(path):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det_proc = AutoProcessor.from_pretrained("PekingU/rtdetr_r50vd_coco_o365")
    det = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd_coco_o365").to(dev).eval()
    proc = AutoProcessor.from_pretrained("usyd-community/vitpose-plus-huge")
    model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-huge").to(dev).eval()
    coco_head = torch.tensor([0], device=dev)  # ViTPose+ has one head per dataset; 0 = COCO
    for bgr in frames(path):
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            out = det(**det_proc(images=img, return_tensors="pt").to(dev))
            r = det_proc.post_process_object_detection(
                out, target_sizes=torch.tensor([(img.height, img.width)]), threshold=0.3)[0]
            boxes = r["boxes"][r["labels"] == 0].cpu().numpy()
            if len(boxes) == 0:
                yield None
                continue
            b = boxes[largest(boxes)]
            b = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]]])  # to (x, y, w, h)
            out = model(**proc(img, boxes=[b], return_tensors="pt").to(dev), dataset_index=coco_head)
            p = proc.post_process_pose_estimation(out, boxes=[b])[0][0]
        xy, c = p["keypoints"].cpu().numpy(), p["scores"].cpu().numpy()
        yield [(*xy[k], c[k]) for k in COCO]


MODELS = {"MediaPipe heavy": run_mediapipe, "YOLO11x-pose": run_yolo,
          "RTMPose-x": run_rtmpose, "ViTPose+-huge": run_vitpose}
COLORS = {"MediaPipe heavy": (0, 0, 255), "YOLO11x-pose": (255, 128, 0),
          "RTMPose-x": (0, 200, 0), "ViTPose+-huge": (255, 0, 255)}


def cache_name(clip, name):
    return f"{OUT}poses/{clip}_{name.replace(' ', '_')}.npy"


def run_all():
    os.makedirs(OUT + "poses", exist_ok=True)
    timing_file = OUT + "poses/timing.json"
    timing = json.load(open(timing_file)) if os.path.exists(timing_file) else {}
    for clip, path in CLIPS.items():
        for name, fn in MODELS.items():
            f = cache_name(clip, name)
            if os.path.exists(f):
                continue
            t0, rows = time.perf_counter(), []
            for r in fn(path):
                rows.append(np.full((4, 3), np.nan) if r is None else np.array(r, dtype=float))
            timing[f"{clip}/{name}"] = (time.perf_counter() - t0) / len(rows) * 1000
            np.save(f, np.stack(rows))
            json.dump(timing, open(timing_file, "w"), indent=1)
            print(f"{clip:12s} {name:16s} {timing[f'{clip}/{name}']:6.0f} ms/frame", file=sys.stderr)
    return timing


def elbow_angle(p):
    """2D angle at the elbow, (N,4,3) -> (N,)."""
    v1, v2 = p[:, 1, :2] - p[:, 2, :2], p[:, 3, :2] - p[:, 2, :2]
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def glitches(p, px):
    """Share of frames where the elbow or wrist sits more than px away from the median of its
    5-frame neighbourhood: real motion is smooth from one frame to the next, a jump-and-back is a model error."""
    bad = np.zeros(len(p) - 4, bool)
    for j in (2, 3):
        xy = p[:, j, :2]
        win = np.stack([xy[s:len(xy) - 4 + s] for s in range(5)])  # frames i-2 .. i+2
        with np.errstate(invalid="ignore"):
            bad |= np.linalg.norm(xy[2:-2] - np.nanmedian(win, axis=0), axis=1) > px
    return bad.mean()


def load(clip, name):
    p = np.load(cache_name(clip, name))
    # Ultralytics puts points it is < 50% sure of at (0, 0): that means "missing", not a position
    p[(p[..., 0] == 0) & (p[..., 1] == 0)] = np.nan
    return p


def pair_px(a, b):
    """Median distance (px) between two models' elbow + wrist, on frames where both have them.
    No ground truth here: models that agree closely are more likely right than one that disagrees with all."""
    d = np.linalg.norm(a[:, 2:4, :2] - b[:, 2:4, :2], axis=-1)
    return float(np.median(d[~np.isnan(d)]))


def compare(timing):
    rows = []
    for clip in CLIPS:
        poses = {n: load(clip, n) for n in MODELS}
        a, b = ACTION[clip]
        win = {n: p[a:b] for n, p in poses.items()}
        for name, p in win.items():
            found = ~np.isnan(p[:, :, 0]).any(1)
            ang = elbow_angle(poses[name])
            rows.append({
                "clip": clip, "model": name,
                "found_%": round(100 * found.mean(), 1),
                "glitch_%": round(100 * glitches(p, px=40), 1),
                "px_from_others": {o: round(pair_px(p, q), 1) for o, q in win.items() if o != name},
                "contact_elbow_deg": round(float(ang[CONTACT[clip]]), 0),
                "ms_per_frame": round(timing[f"{clip}/{name}"]),
            })
        draw(clip, poses)
    short = {n: n.split()[0].split("-")[0][:8] for n in MODELS}
    print(f"Stroke frames only {ACTION}. 'px to X' = median elbow+wrist distance to model X.")
    print(f"{'clip':13s}{'model':17s}{'found %':>8s}{'glitch %':>9s}"
          + "".join(f"{'px to ' + short[n]:>15s}" for n in MODELS) + f"{'elbow@contact':>14s}{'ms/frame':>9s}")
    for r in rows:
        print(f"{r['clip']:13s}{r['model']:17s}{r['found_%']:8.1f}{r['glitch_%']:9.1f}"
              + "".join(f"{r['px_from_others'].get(n, 0):15.1f}" for n in MODELS)
              + f"{r['contact_elbow_deg']:14.0f}{r['ms_per_frame']:9d}")
    json.dump(rows, open(OUT + "compare_metrics.json", "w"), indent=1)


def draw(clip, poses):
    """One row per model, one column per hard frame: shoulder line in yellow, arm in the model's colour."""
    want = SHOW[clip]
    imgs = {i: f for i, f in enumerate(frames(CLIPS[clip])) if i in want}
    grid = []
    for name, p in poses.items():
        row = []
        for i in want:
            img = imgs[i].copy()
            q = p[i]
            if not np.isnan(q[:, 0]).any():
                pts = [tuple(map(int, xy)) for xy in q[:, :2]]
                cv2.line(img, pts[0], pts[1], (0, 255, 255), 4)
                cv2.line(img, pts[1], pts[2], COLORS[name], 6)
                cv2.line(img, pts[2], pts[3], COLORS[name], 6)
                for pt in pts:
                    cv2.circle(img, pt, 9, (255, 255, 255), -1)
            else:
                cv2.putText(img, "NO PERSON", (400, 360), 0, 3, (0, 0, 255), 6)
            img = cv2.resize(img, (480, 270))
            cv2.putText(img, f"{name}  f{i}", (6, 24), 0, .7, (0, 0, 0), 4)
            cv2.putText(img, f"{name}  f{i}", (6, 24), 0, .7, (255, 255, 255), 2)
            row.append(img)
        grid.append(np.hstack(row))
    os.makedirs(OUT + "plots", exist_ok=True)
    cv2.imwrite(f"{OUT}plots/compare_{clip}.png", np.vstack(grid))


if __name__ == "__main__":
    compare(run_all())
