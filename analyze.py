"""Club Zero, case 2 (tennis): find strokes, label them, flag the risky one.

Run:  python analyze.py
Out:  results.json, plots/strokes.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = "data/club_zero_tennis_keypoints.csv"
FPS = 60
ACTIVE_PX = 25        # wrist this far from its rest spot (relative to shoulder) = arm is swinging
MIN_FRAMES = 15       # 0.25 s: shorter bursts are keypoint jitter, not strokes
SERVE_WRIST_PX = -50  # wrist this far ABOVE the shoulder (image y points down) = overhead = serve
BACKHAND_ELBOW_PX = -47  # elbow further back than this (past the left shoulder, ~-28) = arm across body


def angle(a, b, c):
    """Angle at b (degrees) between b->a and b->c, row-wise on (N,2) arrays."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def xy(d, name):
    return d[[f"{name}_x", f"{name}_y"]].to_numpy()


def analyse(d):
    sh, el, wr, hip = xy(d, "r_shoulder"), xy(d, "r_elbow"), xy(d, "r_wrist"), xy(d, "r_hip")
    rel_w = wr - sh                     # wrist relative to shoulder: removes the player moving around
    rel_e = el - sh
    d["elbow_deg"] = angle(sh, el, wr)  # 180 = straight arm
    d["shoulder_deg"] = angle(hip, sh, el)  # 0 = arm down the side, 90 = level, 180 = straight up

    # 1. Find strokes: frames where the wrist leaves its rest spot.
    rest = np.median(rel_w, axis=0)
    active = np.linalg.norm(rel_w - rest, axis=1) > ACTIVE_PX
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    segments = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_FRAMES]

    strokes = []
    for a, b in segments:
        seg = slice(a, b)
        wy, ex = rel_w[seg, 1], rel_e[seg, 0]
        # 2. Label it.
        if wy.min() < SERVE_WRIST_PX:
            kind = "serve"
            contact = a + int(np.argmin(wy))         # serve contact = wrist at its highest
        else:
            kind = "backhand" if ex.min() < BACKHAND_ELBOW_PX else "forehand"
            fwd = np.flatnonzero(wr[seg, 0] >= hip[seg, 0])
            contact = a + int(fwd[0])                 # groundstroke contact ~ wrist passes the front hip
        strokes.append({
            "start_s": round(a / FPS, 2), "end_s": round(b / FPS, 2),
            "time_s": round(contact / FPS, 2), "type": kind,
            "elbow_deg": round(float(d.elbow_deg[contact]), 1),
            "shoulder_deg": round(float(d.shoulder_deg[contact]), 1),
            "elbow_above_shoulder_px": round(float(-rel_e[contact, 1]), 1),
            "_frame": contact,
        })

    # 3. Risk: the serve where the elbow is lowest relative to the shoulder at contact
    # ("dropped elbow"). The injury log says the pain comes when serving.
    serves = [s for s in strokes if s["type"] == "serve"]
    risky = []
    if serves:
        worst = min(serves, key=lambda s: s["elbow_above_shoulder_px"])
        if worst["elbow_above_shoulder_px"] < 0:
            risky.append({
                "time_s": worst["time_s"], "joint": "elbow",
                "why": (f"dropped elbow at contact: elbow {-worst['elbow_above_shoulder_px']:.0f} px "
                        f"below the shoulder line, upper arm at {worst['shoulder_deg']:.0f} deg from the "
                        "trunk (under 90). The serve has to be finished by the forearm, which loads the "
                        "inside of the elbow. The other serve in the clip reaches above the shoulder."),
            })
    return strokes, risky


def plot(d, strokes, risky, out="plots/strokes.png"):
    t = d.time_s
    fig, ax = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    # image y points down, so shoulder_y - y = height above the shoulder
    ax[0].plot(t, d.r_shoulder_y - d.r_wrist_y, lw=1, label="wrist height above shoulder (px)")
    ax[0].plot(t, d.r_wrist_x - d.r_shoulder_x, lw=1, label="wrist forward of shoulder (px)")
    ax[1].plot(t, d.r_shoulder_y - d.r_elbow_y, lw=1, color="C2", label="elbow height above shoulder (px)")
    ax[1].axhline(0, color="k", lw=.8, ls="--")
    colors = {"serve": "C3", "forehand": "C0", "backhand": "C1"}
    for s in strokes:
        for a in ax:
            a.axvspan(s["start_s"], s["end_s"], color=colors[s["type"]], alpha=.15)
            a.axvline(s["time_s"], color=colors[s["type"]], lw=.8)
        ax[0].text(s["time_s"], ax[0].get_ylim()[1], s["type"], ha="center", va="bottom", fontsize=9)
    for r in risky:
        ax[1].annotate("RISK: dropped elbow", (r["time_s"], -17), xytext=(r["time_s"] + .6, 25),
                       arrowprops=dict(arrowstyle="->", color="r"), color="r")
    for a in ax:
        a.legend(loc="upper right", fontsize=8)
        a.grid(alpha=.3)
    ax[1].set_xlabel("time (s)")
    fig.suptitle("Club Zero, I.H. (U18): 8 strokes in 30 s, side camera, 60 fps")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110)


def check(strokes, risky):
    """Self-check against what we read off the plots by hand (see DECISION_LOG.md)."""
    types = [s["type"] for s in strokes]
    assert len(strokes) == 8, types
    assert types.count("serve") == 2 and types.count("backhand") == 2, types
    assert len(risky) == 1 and 16.0 < risky[0]["time_s"] < 16.6, risky


if __name__ == "__main__":
    d = pd.read_csv(CSV)
    assert d.notna().all().all(), "missing keypoints: add gap handling before trusting the output"
    strokes, risky = analyse(d)
    check(strokes, risky)
    for s in strokes:
        print(f"{s['time_s']:6.2f}s  {s['type']:9s} elbow {s['elbow_deg']:5.1f} deg  "
              f"shoulder {s['shoulder_deg']:5.1f} deg  elbow above shoulder {s['elbow_above_shoulder_px']:6.1f} px")
    print("risky:", risky)

    plot(d, strokes, risky)
    with open("data/output_formats.json") as f:
        fmt = json.load(f)["case_2_tennis"]
    result = {
        "case_2_tennis": {
            "data": fmt["data"], "fps": FPS,
            "strokes": [{"time_s": s["time_s"], "type": s["type"]} for s in strokes],
            "risky": risky,
        }
    }
    with open("results.json", "w") as f:
        json.dump(result, f, indent=2)
    print("wrote results.json, plots/strokes.png", file=sys.stderr)
