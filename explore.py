"""Exploration: the plots I looked at BEFORE writing analyze.py. The rules there come from these.

Run:  python explore.py
Out:  plots/overview.png (full 30 s), plots/zoom.png (each stroke, every joint)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

d = pd.read_csv("data/club_zero_tennis_keypoints.csv")
t = d.time_s
os.makedirs("plots", exist_ok=True)

# 1. Overview: where are the strokes, and what tells them apart?
speed = np.hypot(np.gradient(d.r_wrist_x), np.gradient(d.r_wrist_y)) * 60  # px per frame -> px per s
fig, ax = plt.subplots(4, 1, figsize=(18, 11), sharex=True)
ax[0].plot(t, speed)
ax[0].set_title("Wrist speed (px/s): the tallest peaks are NOT the serves")
ax[1].plot(t, d.r_shoulder_y - d.r_wrist_y, label="wrist height above shoulder (px)")
ax[1].plot(t, d.r_wrist_x - d.r_shoulder_x, label="wrist forward of shoulder (px)")
ax[1].set_title("Wrist relative to shoulder: 2 strokes go far overhead (serves), 6 sweep forward (groundstrokes)")
ax[2].plot(t, d.r_shoulder_y - d.r_elbow_y, color="C2", label="elbow height above shoulder (px)")
ax[2].axhline(0, color="k", lw=.8, ls="--")
ax[2].set_title("Elbow vs shoulder line (dashed): serve 1 goes above it, serve 2 stays below")
ax[3].plot(t, d.r_shoulder_x - d.l_shoulder_x, color="C4", label="right minus left shoulder x (px)")
ax[3].set_title("Shoulder width seen by the camera: flat = no visible trunk rotation (one camera can't see it)")
for a in ax:
    a.grid(alpha=.3)
    a.set_xticks(np.arange(0, 31, 1))
    if a.get_legend_handles_labels()[0]:
        a.legend(loc="upper right", fontsize=8)
ax[3].set_xlabel("time (s)")
fig.tight_layout()
fig.savefig("plots/overview.png", dpi=80)

# 2. Zoom on each stroke. Start times read off overview.png by eye.
starts = [2.6, 6.2, 9.2, 12.5, 15.8, 19.2, 22.4, 26.0]
joints = ["r_elbow", "r_wrist", "l_shoulder", "r_hip", "r_knee"]
fig, ax = plt.subplots(len(starts), 2, figsize=(16, 26))
for i, s in enumerate(starts):
    w = d[(t >= s) & (t < s + 1.3)]
    for j in joints:
        ax[i, 0].plot(w.time_s, w[f"{j}_x"] - w.r_shoulder_x, label=j)
        ax[i, 1].plot(w.time_s, w.r_shoulder_y - w[f"{j}_y"], label=j)
    ax[i, 0].axhline(0, color="k", lw=.6)
    ax[i, 1].axhline(0, color="k", lw=.6)
    ax[i, 0].set_title(f"{s} s: forward of right shoulder (px)")
    ax[i, 1].set_title(f"{s} s: height above right shoulder (px)")
    ax[i, 0].grid(alpha=.3)
    ax[i, 1].grid(alpha=.3)
ax[0, 0].legend(fontsize=8)
fig.suptitle("Each stroke, every joint, relative to the right shoulder.\n"
             "Look at r_elbow on the left: it dips to about -55 at 9.4 s and 19.4 s, about -38 on the other groundstrokes.",
             fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig("plots/zoom.png", dpi=60)
print("wrote plots/overview.png, plots/zoom.png")
