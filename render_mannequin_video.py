"""Full-body mannequin video from the keypoint CSV, to see how the dropped-elbow serve looks from the side.

SOLID parts follow the CSV points (shoulders, right elbow, right wrist, right hip, right knee).
FADED parts are NOT in the data (head, left arm, left leg, lower right leg, racket, ball): drawn so the
figure reads as a person, nothing more. Never measure anything on them.

Run:  python render_mannequin_video.py        (2x slow motion)
      python render_mannequin_video.py 4      (4x slow motion)
Out:  plots/mannequin_video.mp4
"""
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

from analyze import CSV, FPS, analyse

SLOW = float(sys.argv[1]) if len(sys.argv) > 1 else 2
OUT_FPS = FPS / SLOW
X0, Y0, SCALE = 300, -170, 0.9            # world crop: the serve racket goes above the top of the camera image
W, H = 630, 792                            # even sizes, needed for H.264
AA = cv2.LINE_AA
# BGR colours
SKIN, SHIRT, SHORTS, SHOE = (150, 180, 225), (250, 250, 250), (90, 60, 40), (60, 60, 60)
OUTLINE, RACKET, BALL = (60, 50, 40), (40, 40, 200), (60, 230, 230)
GOOD, BAD, GUIDE = (60, 160, 60), (40, 40, 220), (150, 150, 150)


def P(row, name):
    return np.array([row[f"{name}_x"], row[f"{name}_y"]], float)


def px(v):
    return tuple(int(round(c)) for c in ((v[0] - X0) * SCALE, (v[1] - Y0) * SCALE))


def limb(img, a, b, width, color):
    """A body segment: dark outline, then colour on top. OpenCV thick lines have round ends."""
    cv2.line(img, px(a), px(b), OUTLINE, int(width * SCALE) + 4, AA)
    cv2.line(img, px(a), px(b), color, int(width * SCALE), AA)


def arc(img, center, a, b, radius, color, label):
    """Draw the angle at `center` between the directions to a and b, with its value."""
    t1 = np.degrees(np.arctan2(*(a - center)[::-1]))
    t2 = np.degrees(np.arctan2(*(b - center)[::-1]))
    if t2 - t1 > 180:
        t2 -= 360
    if t1 - t2 > 180:
        t1 -= 360
    cv2.ellipse(img, px(center), (radius, radius), 0, t1, t2, color, 3, AA)
    mid = np.radians((t1 + t2) / 2)
    pos = center + (radius / SCALE + 28) * np.array([np.cos(mid), np.sin(mid)])
    x, y = px(pos)
    cv2.putText(img, label, (x - 25, y + 6), 0, 0.6, (255, 255, 255), 5, AA)
    cv2.putText(img, label, (x - 25, y + 6), 0, 0.6, color, 2, AA)


def background():
    img = np.zeros((H, W, 3), np.uint8)
    ground = px((0, 668))[1]
    for y in range(H):  # sky gradient, then court
        img[y] = (235 - y // 12, 225 - y // 14, 210 - y // 16) if y < ground else (120, 110, 60)
    cv2.line(img, (0, ground), (W, ground), (245, 245, 245), 3, AA)  # court line
    return img


BG = background()


def render(row, stroke, contact=False, risky=False, text=True):
    sh, lsh, el, wr, hip, knee = (P(row, n) for n in
                                  ["r_shoulder", "l_shoulder", "r_elbow", "r_wrist", "r_hip", "r_knee"])
    side = lsh - sh                       # offset from the right side of the body to the left (far) side
    mid = (sh + lsh) / 2
    ankle = knee + (-8, 108)
    lhip, lknee = hip + side, knee + side + (-40, 0)
    lankle = lknee + (-25, 102)

    base = BG.copy()
    cv2.ellipse(base, px((hip[0] - 10, 672)), (int(75 * SCALE), int(10 * SCALE)), 0, 0, 360, (90, 85, 45), -1, AA)
    # 1. Faded layer: everything that is NOT in the data
    est = base.copy()
    limb(est, lhip, lknee, 30, SHORTS)                       # far leg
    limb(est, lknee, lankle, 24, SKIN)
    limb(est, lankle, lankle + (38, 4), 14, SHOE)
    lel = lsh + (18, 78)                                     # far arm, held still
    limb(est, lsh, lel, 20, SKIN)
    limb(est, lel, lel + (35, 45), 17, SKIN)
    limb(est, knee, ankle, 24, SKIN)                         # near shin
    limb(est, ankle, ankle + (38, 4), 14, SHOE)
    neck_top = mid + (6, -32)
    limb(est, mid, neck_top, 18, SKIN)
    cv2.circle(est, px(neck_top + (4, -30)), int(32 * SCALE) + 2, OUTLINE, -1, AA)  # head
    cv2.circle(est, px(neck_top + (4, -30)), int(32 * SCALE), SKIN, -1, AA)
    d = (wr - el) / np.linalg.norm(wr - el)                  # racket continues the forearm (wrist assumed neutral)
    throat, head_c = wr + 70 * d, wr + 130 * d
    cv2.line(est, px(wr), px(throat), RACKET, int(9 * SCALE), AA)
    ang = np.degrees(np.arctan2(d[1], d[0]))
    cv2.ellipse(est, px(head_c), (int(62 * SCALE), int(42 * SCALE)), ang, 0, 360, RACKET, 4, AA)
    if contact and stroke["type"] == "serve":
        cv2.circle(est, px(head_c + 20 * d), int(11 * SCALE), BALL, -1, AA)
    img = cv2.addWeighted(est, 0.45, base, 0.55, 0)

    # 2. Solid layer: driven by the CSV points
    limb(img, mid, hip + side / 2, 62, SHIRT)                # trunk (its thickness is cosmetic)
    limb(img, hip + side / 2, hip + side / 2 + (0, 10), 60, SHORTS)
    limb(img, hip, knee, 32, SHORTS)                         # near thigh
    limb(img, sh, el, 22, SKIN)                              # hitting arm
    limb(img, el, wr, 19, SKIN)
    for j in (sh, lsh, el, wr, hip, knee):
        cv2.circle(img, px(j), 5, (20, 20, 20), -1, AA)

    # 3. Guides: shoulder line and the two angles
    y = px(sh)[1]
    for x in range(0, W, 18):
        cv2.line(img, (x, y), (x + 9, y), GUIDE, 2, AA)
    above = sh[1] - el[1]
    if stroke and stroke["type"] == "serve":
        c = BAD if above < 0 else GOOD
        arc(img, el, sh, wr, 34, c, f"{row.elbow_deg:.0f}")      # same values analyze.py reports
        arc(img, sh, hip, el, 48, c, f"{row.shoulder_deg:.0f}")

    # 4. Text
    if not text:
        return img
    cv2.putText(img, "shoulder line", (W - 140, px(sh)[1] - 8), 0, 0.5, GUIDE, 1, AA)
    cv2.putText(img, f"t = {row.time_s:5.2f} s", (15, 30), 0, 0.7, (40, 40, 40), 2, AA)
    if stroke:
        col = BAD if risky else (GOOD if stroke["type"] == "serve" else (180, 110, 30))
        cv2.putText(img, stroke["type"].upper(), (15, 70), 0, 1.2, col, 3, AA)
    serve_bad = bool(stroke) and stroke["type"] == "serve" and above < 0
    cv2.putText(img, f"elbow {'above' if above >= 0 else 'below'} shoulder line: {abs(above):.0f} px",
                (15, 100), 0, 0.6, BAD if serve_bad else (40, 40, 40), 2, AA)
    cv2.putText(img, "solid = from the CSV    faded = not in the data", (15, H - 15), 0, 0.5, (240, 240, 240), 1, AA)
    return img


def banner(img, lines, color):
    out = img.copy()
    top = H - 60 - 30 - 28 * len(lines)
    cv2.rectangle(out, (10, top), (W - 10, top + 30 + 28 * len(lines)), (255, 255, 255), -1)
    cv2.rectangle(out, (10, top), (W - 10, top + 30 + 28 * len(lines)), color, 3)
    for i, s in enumerate(lines):
        cv2.putText(out, s, (22, top + 32 + 28 * i), 0, 0.6, color if i == 0 else (40, 40, 40), 2 if i == 0 else 1, AA)
    return out


def main():
    d = pd.read_csv(CSV)
    strokes, risky = analyse(d)
    risky_t = {r["time_s"] for r in risky}
    os.makedirs("plots", exist_ok=True)
    tmp = "plots/_mannequin_mp4v.mp4"
    out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (W, H))
    hold = int(2.5 * OUT_FPS)
    snaps = []
    for i, row in d.iterrows():
        s = next((s for s in strokes if s["start_s"] <= row.time_s <= s["end_s"]), None)
        is_contact = s is not None and i == s["_frame"]
        bad = s is not None and s["time_s"] in risky_t
        img = render(row, s, contact=is_contact, risky=bad)
        out.write(img)
        if is_contact and s["type"] == "serve":
            img = render(row, s, contact=True, risky=bad)
            if bad:
                lines = ["RISK: dropped elbow at contact",
                         f"Elbow {-s['elbow_above_shoulder_px']:.0f} px BELOW the shoulder line",
                         f"Upper arm only {row.shoulder_deg:.0f} deg from the trunk (under 90)",
                         f"Elbow bent to {row.elbow_deg:.0f} deg: the forearm does the work",
                         "-> more strain on the inside of the elbow"]
            else:
                lines = ["Good serve contact",
                         f"Elbow {s['elbow_above_shoulder_px']:.0f} px ABOVE the shoulder line",
                         f"Upper arm {row.shoulder_deg:.0f} deg from the trunk",
                         f"Arm almost straight ({row.elbow_deg:.0f} deg)"]
            frame = banner(img, lines, BAD if bad else GOOD)
            for _ in range(hold):
                out.write(frame)
            snaps.append((render(row, s, contact=True, risky=bad, text=False), row, bad))

    # end card: the two serve contacts side by side
    if len(snaps) == 2:
        crops = [cv2.resize(im[:, 100:530], (W // 2, 540)) for im, _, _ in snaps]
        card = np.vstack([np.full((110, W, 3), 255, np.uint8), np.hstack(crops), np.full((H - 650, W, 3), 255, np.uint8)])
        cv2.putText(card, "Same player, same camera", (20, 50), 0, 0.9, (40, 40, 40), 2, AA)
        cv2.putText(card, "left: 3.12 s (fine)     right: 16.32 s (flagged)", (20, 100), 0, 0.6, (40, 40, 40), 1, AA)
        for k, (_, r, bad) in enumerate(snaps):
            x = 15 + k * W // 2
            y = 650 + 30
            cv2.putText(card, f"elbow {r.r_shoulder_y - r.r_elbow_y:+.0f} px vs line", (x, y), 0, 0.55, BAD if bad else GOOD, 2, AA)
            cv2.putText(card, f"upper arm {r.shoulder_deg:.0f} deg", (x, y + 30), 0, 0.55, BAD if bad else GOOD, 2, AA)
            cv2.putText(card, f"elbow angle {r.elbow_deg:.0f} deg", (x, y + 60), 0, 0.55, BAD if bad else GOOD, 2, AA)
        cv2.putText(card, "2D side view: depth and arm rotation are not visible.", (20, H - 8), 0, 0.5, (90, 90, 90), 1, AA)
        for _ in range(int(5 * OUT_FPS)):
            out.write(card)
    out.release()

    final = "plots/mannequin_video.mp4"
    if shutil.which("ffmpeg"):  # H.264 so it plays in browsers, VS Code and GitHub
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", final],
                       check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, final)
    print(f"wrote {final}")


if __name__ == "__main__":
    main()
