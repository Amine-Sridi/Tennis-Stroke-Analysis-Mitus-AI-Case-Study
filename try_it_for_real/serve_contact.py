"""Try it for real: MediaPipe Pose on the Mixkit serve clip, screenshot at contact with angles.

Run (from the project folder):
    python try_it_for_real/serve_contact.py 207
The number is the contact frame, picked by eye (ball on the strings, see plots/contact_strip.png).
Without it the script guesses "wrist at its highest", which fails on this clip: it picks frame 97
(the preparation), because the camera tilts and the arm blurs during the swing.
Needs models/pose_landmarker_heavy.task:
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
Out: try_it_for_real/plots/serve_contact.png, try_it_for_real/plots/contact_strip.png, try_it_for_real/landmarks.csv
"""
import csv
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

VIDEO = "data/mixkit-man-doing-a-tennis-serving-23025-hd-ready.mp4"
MODEL = "models/pose_landmarker_heavy.task"
OUT = "try_it_for_real/"
L_SH, R_SH, R_EL, R_WR = 11, 12, 14, 16  # MediaPipe pose indices; player is right-handed
MIN_VIS = 0.5


def angle(a, b, c):
    v1, v2 = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1))))


def arm_vs_shoulder_line(l_sh, r_sh, el):
    """Degrees the upper arm points above (+) or below (-) the extended shoulder line, in the image.
    0 = elbow level with the shoulder line (about 90 deg abduction if the camera were square-on)."""
    line, arm = r_sh - l_sh, el - r_sh
    ang = angle(r_sh + line, r_sh, el)
    # image y points down: elbow above the line means the cross product is negative
    return ang if line[0] * arm[1] - line[1] * arm[0] < 0 else -ang


def main():
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, rows, world = [], [], {}
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(bgr)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            if res.pose_landmarks:
                p = res.pose_landmarks[0]
                h, w = bgr.shape[:2]
                rows.append([i] + [v for k in (L_SH, R_SH, R_EL, R_WR)
                                   for v in (p[k].x * w, p[k].y * h, p[k].visibility)])
                q = res.pose_world_landmarks[0]  # MediaPipe's own 3D guess, metres, from one camera
                world[i] = [np.array([q[k].x, q[k].y, q[k].z]) for k in (R_SH, R_EL, R_WR)]
            i += 1
    if not rows:
        sys.exit("no pose found in the video")

    with open(OUT + "landmarks.csv", "w", newline="") as f:
        csv.writer(f).writerows([["frame"] + [f"{n}_{c}" for n in ("l_sh", "r_sh", "r_el", "r_wr") for c in "xyv"]] + rows)

    a = np.array(rows)
    good = (a[:, [3, 6, 9, 12]] > MIN_VIS).all(1)  # all four points visible
    # shortcut: auto contact = hitting wrist highest in the image (no ball tracking). Breaks when the camera
    # tilts or the swing blurs, as here; upgrade to ball + racket detection if this runs unattended.
    cand = np.flatnonzero(good)
    auto = int(a[cand[np.argmin(a[cand, 11])], 0])
    f = int(sys.argv[1]) if len(sys.argv) > 1 else auto
    print(f"auto contact guess: frame {auto}; using frame {f}")
    k = int(np.flatnonzero(a[:, 0] == f)[0])
    if not good[k]:
        print(f"warning: a joint has visibility < {MIN_VIS} on frame {f}: angles are less reliable")
    l_sh, r_sh, r_el, r_wr = (a[k, j:j + 2] for j in (1, 4, 7, 10))
    elbow = angle(r_sh, r_el, r_wr)
    arm = arm_vs_shoulder_line(l_sh, r_sh, r_el)
    elbow3d = angle(*world[f])
    print(f"{len(frames)} frames, pose on {len(rows)}, all 4 points visible on {good.sum()}")
    print(f"contact ~ frame {f}: elbow {elbow:.0f} deg, upper arm {arm:+.0f} deg vs shoulder line; MediaPipe 3D elbow {elbow3d:.0f} deg")

    img = frames[f].copy()
    pts = [tuple(map(int, p)) for p in (l_sh, r_sh, r_el, r_wr)]
    cv2.line(img, pts[0], pts[1], (0, 255, 255), 3)
    cv2.line(img, pts[1], pts[2], (0, 0, 255), 4)
    cv2.line(img, pts[2], pts[3], (0, 0, 255), 4)
    for p in pts:
        cv2.circle(img, p, 8, (255, 255, 255), -1)
    text = [f"Frame {f}: ball contact (picked by eye)" if f != auto else f"Frame {f}: auto guess (wrist highest)",
            f"Elbow angle (shoulder-elbow-wrist): {elbow:.0f} deg",
            f"Upper arm vs shoulder line: {arm:+.0f} deg ({'above' if arm > 0 else 'below'})",
            f"Same elbow, MediaPipe 3D estimate: {elbow3d:.0f} deg",
            "Camera behind and below: treat these as rough"]
    cv2.rectangle(img, (10, 10), (900, 30 + 38 * len(text)), (0, 0, 0), -1)
    for j, s in enumerate(text):
        cv2.putText(img, s, (20, 45 + 38 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    os.makedirs(OUT + "plots", exist_ok=True)
    cv2.imwrite(OUT + "plots/serve_contact.png", img)

    # frames around contact, to check the pick by eye
    strip = [cv2.putText(cv2.resize(frames[j], (384, 216)), str(j), (8, 28), 0, 0.9, (0, 0, 255), 2)
             for j in range(max(f - 6, 0), min(f + 7, len(frames)), 2)]
    cv2.imwrite(OUT + "plots/contact_strip.png", np.hstack(strip))


if __name__ == "__main__":
    main()
