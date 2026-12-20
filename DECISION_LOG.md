# Decision log

**What I did first, and why.** I read the injury register before the data. The player is I.H. (U18): right elbow pain, "pain when serving", back again on 21/11 after 10 days out. So the question that matters is serves and the right elbow, and I worked on that first. Next I plotted the wrist and elbow relative to the shoulder for the whole 30 s. Measuring relative to the shoulder cancels out the player moving around the court. The plot showed 8 clear strokes. Two go overhead (serves), and one of those has the elbow staying below the shoulder line. Only after reading the plots did I write `analyze.py`, so its thresholds come from what the data showed, and a built-in self-check fails if the output stops matching it.

**No ground truth.** The case gives no labels, so I set every threshold on this CSV, in the gap between the groups I measured. The self-check only confirms the code matches that reading. Stroke detection holds for any activity threshold from 8 to 40 px (rest noise is ≤ 7.4 px). The serve rule has a gap of almost 190 px. The backhand rule has the narrowest gap (14 px), and what it means (arm across the body = backhand) is not checked against any label.

**Choices and how sure I am.**

- *Stroke = the wrist leaves its rest spot* (> 25 px, at least 0.25 s). All 8 strokes are clear-cut, so I'm confident about the count and the times.
- *Serve = wrist more than 50 px above the shoulder.* The serves reach 150–210 px above; groundstrokes stay below the shoulder. Confident.
- *Forehand vs backhand = how far back the elbow starts.* Two strokes (9.82 s, 19.72 s) start with the elbow past the left shoulder, meaning the arm is across the body. I labelled those backhands. **Only moderately sure:** from the side, a single camera can't tell which side of the body the arm is on.
- *Contact time.* Serve = wrist at its highest. Groundstroke = wrist passes the front hip. That second rule is my own convention, so groundstroke times could be off by about ±0.1 s.
- *Risk = the serve at 16.32 s.* The elbow is 17 px below the shoulder line (the other serve is 35 px above it) and the upper arm is 61° from the trunk. It matches "pain when serving". It is a flag for the coach or physio, not a diagnosis.
- *Try it for real.* The Mixkit clip is filmed from behind and below, against the sun, apparently slowed down, with hips out of frame. My automatic contact guess (wrist highest) picked frame 97, which is the preparation, not contact. The camera tilts during the swing and the arm blurs. I picked contact by eye (frame 207, ball on the strings) and kept the override in the script. The 2D elbow angle (82°) and MediaPipe's 3D estimate (90°) both come from the same single image, so they don't confirm each other.

**What I left out.** The groundstroke clip (no time left, and the case is about serves). Ball and racket tracking. Any filtering, since the CSV is clean, with no gaps. Pixel-to-metre conversion (no calibration, so speeds stay in px/s). Any claim about forces on the elbow.

**What I'd do next.** (1) Add a second camera behind the server, at 120 fps or more, to see elbow height against the shoulder line and the contact itself. (2) Count I.H.'s serves per session and per week. For a junior with elbow pain that keeps coming back, workload is the easiest thing to change. (3) Collect a baseline of I.H.'s pain-free serves, so flags compare the player with themselves. (4) Check the forehand/backhand rule against video with a coach.
