# Tennis Serve Risk from Pose Keypoints

Detect, time and classify tennis strokes from 2D body keypoints, and flag serves where the elbow is at risk. Built for the **Mitus AI case study** (Club Zero, case 2).

<p align="center">
  <a href="plots/mannequin_video.mp4"><img src="plots/mannequin_preview.gif" width="360" alt="Mannequin replay of the flagged serve"></a>
  &nbsp;&nbsp;
  <img src="plots/serve_comparison.png" width="300" alt="Good serve vs flagged serve at contact">
</p>
<p align="center"><sub>Left: replay of the flagged serve, made from the keypoints (<a href="plots/mannequin_video.mp4">full video</a>). Right: the player's two serves at contact.</sub></p>

---

## Contents

- [The case](#the-case)
- [How it works](#how-it-works)
- [Visualisations](#visualisations)
- [Testing on real video](#testing-on-real-video)
- [Limitations](#limitations)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Case deliverables](#case-deliverables)

## The case

A junior player at Club Zero (I.H., U18) has **right elbow pain**. The club's injury register notes *"pain when serving"*, and the pain has come back after a first 10-day break.

**Input:** 30 s of body keypoints from one side camera at 60 fps (1,800 frames). Each frame has the pixel positions of both shoulders, the right elbow, right wrist, right hip and right knee.

**Goal:**

1. Find every stroke and its time.
2. Label it: serve, forehand or backhand.
3. Flag a stroke where the shoulder or elbow looks at risk, and say why.
4. Say what one camera cannot see.

## How it works

```
keypoints.csv ─► relative to shoulder ─► detect strokes ─► classify ─► contact time ─► risk flag ─► results.json
```

| Step | Method | Why |
|---|---|---|
| **1. Normalise** | Every joint is measured relative to the right shoulder. | Removes the player moving around the court, so only the arm motion remains. |
| **2. Detect** | A stroke is a run of frames where the wrist is more than 25 px from its resting spot (the median), lasting at least 0.25 s. | Rest noise is at most 7.4 px and strokes move 100+ px. Any threshold from 8 to 40 px gives the same strokes. |
| **3. Classify** | **Serve:** the wrist goes more than 50 px above the shoulder. **Backhand:** the elbow starts behind the left shoulder (arm across the body). **Forehand:** otherwise. | Detects by the *shape* of the movement, not wrist speed. In this data groundstrokes are faster than serves. |
| **4. Contact** | Serve: the wrist at its highest. Groundstroke: the wrist passes the front hip. | No ball in the data, so contact is inferred from the arm (±0.1 s for groundstrokes). |
| **5. Risk** | Flags the serve where the elbow is lowest against the shoulder line at contact, if it's below the line ("dropped elbow"). | Compares the player with their own other serves, not with a fixed cut-off. |

Angles are computed with the dot product at the joint: elbow = shoulder–elbow–wrist, and upper arm vs trunk = hip–shoulder–elbow.

### Output

[`results.json`](results.json), in the format the case asks for:

```json
{ "strokes": [ { "time_s": 3.12, "type": "serve" }, ... ],
  "risky":   [ { "time_s": 16.32, "joint": "elbow", "why": "dropped elbow at contact: ..." } ] }
```

![Detected strokes](plots/strokes.png)
<sub>Coloured bands = detected strokes, vertical lines = contact. Bottom panel: elbow height against the shoulder line (dashed).</sub>

## Visualisations

| | Script | Output |
|---|---|---|
| **Exploration plots**, made before any rules were written | [`explore.py`](explore.py) | [`plots/overview.png`](plots/overview.png), [`plots/zoom.png`](plots/zoom.png) |
| **Mannequin replay** with angle arcs and a pause at each serve contact | [`render_mannequin_video.py`](render_mannequin_video.py) | [`plots/mannequin_video.mp4`](plots/mannequin_video.mp4) |

In the mannequin video, **solid parts come from the keypoints**. **Faded parts** (head, left arm, lower legs, racket) are not in the data. They're drawn only so the figure reads as a person.

## Testing on real video

The pipeline was also tried on free stock footage (Mixkit), as the case asks:

- **[`serve_contact.py`](try_it_for_real/serve_contact.py)** runs a pose model on a real serve and saves a screenshot at ball contact with the elbow and shoulder angles: [`serve_contact.png`](try_it_for_real/plots/serve_contact.png).
- **[`compare_models.py`](try_it_for_real/compare_models.py)** compares four pose models (MediaPipe, YOLO11x-pose, RTMPose-x, ViTPose+-huge) on two clips: detection rate, jitter, agreement between models, speed. Write-up: [`MODEL_COMPARISON.md`](try_it_for_real/MODEL_COMPARISON.md). RTMPose-x and ViTPose+ are the most reliable on fast tennis motion. MediaPipe is the least reliable.

## Limitations

**No ground truth.** The case gives no labels. Thresholds were set from this data in clear gaps between groups (see [`DECISION_LOG.md`](DECISION_LOG.md)). Forehand vs backhand is the least certain call.

**What one camera cannot see:**

- **Depth.** All angles are 2D projections. A limb pointing toward the camera looks shorter and changes the measured angle.
- **Rotation of a limb around its own length.** Shoulder internal rotation and forearm turn-over power the serve and load the elbow, but they don't move the keypoints in a side view.
- **The far side of the body.** It can't tell whether the arm is in front of the body or across it.
- **Ball and racket.** Contact time is inferred, and racket speed is unknown.
- **Forces.** Elbow load is never measured, only positions linked to it.
- **Scale.** There's no calibration, so speeds are in px/s.
- **Workload.** The number of serves per week matters most for a junior's elbow, and it isn't in a 30 s clip.

A risk flag here is **a prompt for the coach or physio to look**, not a diagnosis.

## Project structure

```
.
├── analyze.py                  # stroke detection, classification, risk flag  -> results.json, plots/strokes.png
├── explore.py                  # exploration plots                            -> plots/overview.png, zoom.png
├── render_mannequin_video.py   # mannequin replay with angles                 -> plots/mannequin_video.mp4
├── results.json                # final output (case format)
├── data/                       # case inputs: keypoints CSV, injury register, output format (+ Mixkit clips, not in repo)
├── plots/                      # charts, mannequin video and preview
├── try_it_for_real/
│   ├── serve_contact.py        # pose model on a real serve, screenshot at contact
│   ├── compare_models.py       # 4 pose models compared
│   ├── MODEL_COMPARISON.md
│   ├── plots/                  # contact screenshot, model comparison grids
│   └── poses/                  # cached model outputs, so the comparison re-runs without the models
├── SPOT_THE_MISTAKES.md
├── DECISION_LOG.md
└── requirements.txt
```

## Getting started

```bash
pip install -r requirements.txt

python analyze.py                    # results.json + strokes.png (with a built-in self-check)
python explore.py                    # exploration plots
python render_mannequin_video.py     # mannequin replay (2x slow; pass 4 for 4x)
```

**Real-video tests** need the two Mixkit clips in `data/` (free, not included: *Man doing a tennis serve* #23025, *Tennis player hitting the ball during a game* #47278) and the model weights in `models/`:

```bash
curl -L -o models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
curl -L -o models/yolo11x-pose.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x-pose.pt

python try_it_for_real/serve_contact.py 207     # 207 = contact frame, checked by eye
python try_it_for_real/compare_models.py        # RTMPose and ViTPose+ weights download on first run
```

The model comparison runs ViTPose+ on a GPU if one is available. RTMPose runs on the CPU.

## Case deliverables

| The case asks for | Where |
|---|---|
| Results in the JSON format | [`results.json`](results.json) |
| Code | this repository |
| Answer to "Spot the mistakes" | [`SPOT_THE_MISTAKES.md`](SPOT_THE_MISTAKES.md) |
| "Try it for real" piece | [`try_it_for_real/`](try_it_for_real/) |
| Decision log | [`DECISION_LOG.md`](DECISION_LOG.md) |

<sub>Club Zero, the athlete and the injury register are fictional, made for the hiring exercise. Videos: Mixkit, free licence.</sub>
