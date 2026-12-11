# Calibration guide (practical lessons from the experiments)

1. **Cover the whole image with the target.** With boards only near the centre, k3 came out at
   −0.144 instead of −0.012 and hand-eye calibration built on that lens model was off by 16°
   (experiment 10). Push the board into every corner; the configured quality gate is 80 % corner coverage.
2. **Views:** intrinsic error drops sharply up to ~8 views and keeps improving to 20–30 (experiment 1).
3. **Undistort to convergence.** OpenCV's `undistortPoints` default (5 iterations) leaves up to 0.87 px
   round-trip error at the corners of a k1 = −0.28 lens; `omnical3d` iterates to 1e-14.
4. **Camera-LiDAR: solve the joint problem.** Refining LiDAR point-to-plane residuals alone treats the camera's
   board planes as exact and can make rotation worse than the closed-form start. The joint ML solution was
   best at every board count; 12 boards gave a median 0.05° / 3 mm (experiment 5).
5. **Extrinsic accuracy budget for overlays:** at f = 500 px, every 0.1° of yaw error shifts LiDAR points
   by ≈1 px, and each 1 cm of lateral error by ≈1 px at 3–9 m.
6. **Hand-eye: motion diversity beats station count.** Going from 5° to 35° of station rotation cut translation
   error from ≈27 mm to ≈2 mm, more than going from 5 to 30 stations did (experiment 6). Daniilidis and the
   LM-refined solution degrade least when rotations are small.
7. **When fusing sensors, the extrinsic error enters as a bias.** Many LiDAR returns can outvote a few image
   keypoints and pull a pose by the extrinsic offset (experiment 10); include extrinsic uncertainty or keep
   camera keypoints authoritative when the extrinsics are less accurate than the image measurements.
