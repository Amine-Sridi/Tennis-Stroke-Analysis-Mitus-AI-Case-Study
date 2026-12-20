# Which pose model for tennis? Four models compared

**Models:** MediaPipe Pose heavy (what I used first), YOLO11x-pose, RTMPose-x (via `rtmlib`), ViTPose+-huge (Hugging Face, with an RT-DETR person detector).
**Clips:** the two Mixkit videos. The serve is filmed from behind and below against the sun. The groundstroke is a telephoto shot from the front, with the player sometimes cut off at the frame edge.
**Code:** [compare_models.py](compare_models.py). Raw outputs are cached in [poses/](poses/).

## No ground truth, so what I measured
No one has labelled these clips, so I used four checks:
1. **Found %**: the model gives all four points (both shoulders, right elbow, right wrist).
2. **Glitch %**: the elbow or wrist jumps more than 40 px away from where its neighbouring frames put it and then comes back. Real motion is smooth, so a jump-and-back is a model error.
3. **Agreement**: the median distance between two models' elbow and wrist points. Models that agree closely are more likely right than one that disagrees with all the others. Agreement still isn't proof.
4. **My own eye** on the hardest frames: [compare_serve.png](plots/compare_serve.png), [compare_groundstroke.png](plots/compare_groundstroke.png).

All numbers are **on the stroke frames only** (serve 60–215, groundstroke 180–230), where the hitting arm is in view. Outside those frames the arm is often out of shot, every model is guessing, and their disagreement means nothing. I first measured on the whole clip, and MediaPipe looked 84 px off, mostly because of those blind frames.

## Results

| Clip | Model | Found % | Glitch % | px from RTMPose | px from ViTPose+ | Elbow at contact (2D) | ms / frame |
|---|---|---|---|---|---|---|---|
| serve | MediaPipe heavy | 97.4 | **16.4** | 36 | 33 | **82°** | 87 (CPU) |
| serve | YOLO11x-pose | 98.1 | 0 | 13 | 11 | 70° | 57 (GPU) |
| serve | RTMPose-x | 100 | 0 | – | **3.7** | 62° | 1,714 (CPU) |
| serve | ViTPose+-huge | 100 | 0 | **3.7** | – | 65° | 251* (GPU) |
| groundstroke | MediaPipe heavy | 98.0 | 0 | 14 | 17 | 144° | 84 (CPU) |
| groundstroke | YOLO11x-pose | 100 | 0 | 10 | 10 | 146° | 50 (GPU) |
| groundstroke | RTMPose-x | 100 | 0 | – | **3.4** | 148° | 1,500 (CPU) |
| groundstroke | ViTPose+-huge | 100 | 0 | **3.4** | – | 148° | 251 (GPU) |

\* ViTPose+ logged 1,310 ms on the serve because that run included downloading and loading the model. 251 ms is its real speed.

## What I saw by eye
- **MediaPipe misses the person** at the fastest moment of the serve (frame 186, racket behind the back), and again when the player is half out of frame (groundstroke frame 96).
- **MediaPipe misplaces the elbow** when the racket is behind the back (serve frame 150): it puts the elbow in the middle of the forearm. The other three models agree, and match what I see.
- **YOLO hides any point it's less than 50% sure of.** Ultralytics returns it at (0, 0). That happens on 194 of the 355 serve frames, so YOLO's "always finds the person" hides many missing points. During the stroke it's almost always confident (98%).
- **RTMPose and ViTPose+ agree with each other to 3–4 px.** That's about the width of a finger at this zoom, on both clips, including the blurred swing.

## Choice
**RTMPose-x** for this job (analysis after the session, accuracy over speed):
- It ties with ViTPose+ on agreement and has zero glitches.
- It's a light install (ONNX, no PyTorch needed) and is the base of open-source sports biomechanics tools such as Pose2Sim and Sports2D.
- Here it ran on the CPU (1.5 s per frame). With `onnxruntime-gpu` it should be much faster. I haven't tested that.

**ViTPose+-huge** is just as good on these clips. It needs a GPU, a separate person detector, and more setup.
**YOLO11x-pose** is the pick if speed matters (real time, about 20 fps here). It's slightly less exact (10–13 px from the best pair).
**MediaPipe** is the weakest on fast tennis: drop-outs, 16% glitch frames in the serve, and a misplaced elbow. It's built for phones and fitness poses, and it shows.

## What a better model does NOT fix
- **The model changes the answer.** At serve contact, the 2D elbow angle ranges from 62° (RTMPose) to 82° (MediaPipe), a 20° spread from the model alone. A threshold like "under 90° = risk" (see Spot the mistakes) would give different verdicts depending on the model.
- **The camera is still the bigger problem.** All four models agree the arm *looks* bent in 2D at serve contact, while it reaches away from a camera that is behind and below. No 2D model can recover the true 3D angle from one view.
- **Agreement isn't accuracy.** RTMPose and ViTPose+ are trained on overlapping data and could share the same mistakes. To settle it, hand-label shoulder, elbow and wrist on about 20 stroke frames and measure each model's error in pixels.
