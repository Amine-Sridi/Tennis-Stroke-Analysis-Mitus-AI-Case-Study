# Spot the mistakes

> To check the serve, measure the shoulder and elbow angles from the side camera with MediaPipe. With one camera, 2D angles equal the real 3D angles as long as the player is in the middle of the frame. The fastest wrist movement in a rally is always a serve, so use wrist speed to find serves. An elbow angle under 90° at ball contact means risk. 30 frames per second is enough to catch the moment of contact.

I found four clear mistakes and one hidden assumption.

## 1. "2D angles equal the real 3D angles as long as the player is in the middle of the frame"
**Why it's wrong.** Centring the player only reduces lens distortion. It does not bring back depth. A camera flattens the scene, so any limb that points toward or away from the lens looks shorter, and the angle between two limbs changes. A serve is mostly rotation: the trunk turns, the shoulder rotates inward, the forearm turns over. So the arm is rarely flat to the camera at contact.
**Evidence from this work.** In the real serve clip at contact (frame 207), the 2D elbow angle is 82°. In the same frame the arm reaches up and away from the camera toward the ball. The number depends on the camera angle as much as on the elbow.
**Fix.** Treat a 2D angle as a *projected* angle. It is only close to the true angle when the movement happens flat to the camera. For true 3D angles, use two or more synced, calibrated cameras, or IMUs. With one camera, compare a player to their own earlier clips filmed from the same spot, not to an absolute number.

## 2. "The fastest wrist movement in a rally is always a serve, so use wrist speed to find serves"
**Why it's wrong.** It isn't true in this data: the fastest wrist peaks are on groundstrokes (about 6,700 px/s) and the serves peak at about 3,100 px/s. Pixel speed also depends on how far the player is from the camera and which way the arm moves. A fast swing toward the lens barely moves in pixels.
**Fix.** Detect serves by the *shape* of the movement, not its speed: the wrist goes well above the shoulder (overhead), from a still start. That is what `analyze.py` does: wrist more than 50 px above the shoulder means serve.

## 3. "An elbow angle under 90° at ball contact means risk"
**Why it's wrong.** No single validated cut-off like this exists. At serve contact the elbow is normally close to straight, so a reading under 90° more likely means a wrong contact frame or a projection effect (see 1) than a real 90° bend. The risk signs usually discussed for the serve are about *position and load*, not one elbow number: the elbow dropped below the shoulder line at contact, the arm lagging behind the trunk, and for juniors above all, how many serves they hit.
**Fix.** Flag positions (elbow height against the shoulder line, upper-arm angle to the trunk). Compare the player with their own good serves, and report the flag as "worth a look by the coach or physio", not as a diagnosis. In this clip the flagged serve (16.32 s) is the one where the elbow stays below the shoulder line, while the player's other serve gets above it.

## 4. "30 frames per second is enough to catch the moment of contact"
**Why it's wrong.** The ball stays on the strings for only about 4–5 ms. At 30 fps there are 33 ms between frames, so contact almost always falls *between* two frames, and the racket head moves well over a metre between them in a serve. You get a frame near contact, never the contact itself.
**Fix.** Use 120–240 fps to see contact. At lower rates, interpolate between frames and give the time with its error (± half a frame: ±17 ms at 30 fps, ±8 ms at 60 fps). Even the 60 fps data in this case is only accurate to about ±8 ms.

## 5. Hidden assumption: "run MediaPipe on the side camera" and trust the points
**Why it's a problem.** MediaPipe Pose is trained on general human poses, not fast sport. During the swing, motion blur and the arm crossing the body make the points jump or disappear. In the real clip, elbow and wrist visibility fell below 0.35 during the swing, and some frames had no pose at all. A side camera also hides the far arm and sees shoulder abduction (elbow height to the side) poorly, because that happens across the camera's line of sight.
**Fix.** Check each point's visibility score and drop or fill in low-confidence frames. Check contact frames by eye. Put a second camera behind the server to see the elbow against the shoulder line.

## Corrected version
> To check the serve, track the shoulder, elbow and wrist with a pose model (e.g. MediaPipe), and drop frames where the points are low-confidence. One camera gives 2D *projected* angles. They are only close to the true angles when the movement is flat to the camera, so compare a player with their own earlier clips filmed from the same spot, or use two or more calibrated cameras for true 3D angles. Find serves by their shape (the wrist goes well above the shoulder), not by wrist speed: groundstrokes can be faster. Flag positions such as the elbow below the shoulder line at contact, and the number of serves, rather than one elbow-angle cut-off. To catch contact itself, film at 120 fps or more. At 30–60 fps, give contact time with its ± half-frame error.
