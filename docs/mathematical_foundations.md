# Mathematical foundations

## Rigid motions
Rotation vector `w`, angle `θ = |w|`. Rodrigues: `R = I + sinθ/θ [w]× + (1−cosθ)/θ² [w]×²`.
`log` is handled separately near 0 (first order) and near π (axis from `(R+I)/2`).
SE(3) exponential: `exp([ρ, φ]) = [exp(φ), J_l(φ) ρ; 0, 1]` with the left Jacobian
`J_l = I + (1−cosθ)/θ² [φ]× + (θ−sinθ)/θ³ [φ]×²`.

## Camera model
`x_n = (X/Z, Y/Z)`, distorted by `x_d = x_n(1 + k1 r² + k2 r⁴ + k3 r⁶) + tangential(p1, p2)`,
pixels `u = K [x_d; 1]`. Undistortion is a fixed-point iteration run to convergence (1e-14).

## Zhang calibration
Homography `H = λ K [r1 r2 t]`. Orthonormality gives two linear constraints per view on
`B = K⁻ᵀK⁻¹`: `h1ᵀBh2 = 0`, `h1ᵀBh1 = h2ᵀBh2`. Solve `Vb = 0`, extract K in closed form,
recover poses, initialise (k1, k2) by linear least squares, then LM over all parameters.

## Epipolar geometry
`x2ᵀ F x1 = 0`, `E = [t]× R = K2ᵀ F K1`. Eight-point with Hartley normalisation and rank-2
projection. Five-point: E in the 4-D null space `xX + yY + zZ + W`; `det E = 0` and
`2EEᵀE − tr(EEᵀ)E = 0` give 10 cubics in (x, y, z). Gauss-Jordan expresses the 10 cubic
monomials in the 10 monomials of degree ≤ 2; multiplication by x yields a 10×10 action matrix whose
real eigenvectors are the solutions. The correct (R, t) out of four is chosen by cheirality.

## Stereo
Depth `Z = fB/d`; first-order depth noise `σZ = Z² σd / (fB)` (verified in experiment 3).
SGM path cost: `L_r(p,d) = C(p,d) + min(L(p−r,d), L(p−r,d±1)+P1, min_k L(p−r,k)+P2) − min_k L(p−r,k)`.

## Registration
Kabsch: `R = V diag(1,1,det(VUᵀ)) Uᵀ` from the SVD of the cross-covariance. Point-to-plane ICP linearises
`nᵀ(p + φ×p + ρ − q)`. GICP minimises `rᵀ(C_q + R C_p Rᵀ)⁻¹ r` with plane-like covariances.

## Camera-LiDAR
Board plane in camera `(n, d)`, LiDAR points `p`: `nᵀ(R p + t) = d`. Closed form: R from aligned normals,
t from `nᵢᵀ t = dᵢ − eᵢ`. Joint ML additionally estimates every board pose from its corners.

## Hand-eye
`A X = X B` with `A = T_bg(j)⁻¹ T_bg(i)` and `B = T_ct(j) T_ct(i)⁻¹`. Rotation: Tsai-Lenz (modified
Rodrigues), Park-Martin (`R = (MᵀM)^-½ Mᵀ`, `M = Σ βαᵀ` of log-rotations), Horaud (`(L(q_A) − R(q_B)) q = 0`),
Daniilidis (dual-quaternion 6×8 system, two-dimensional null space). Translation: `(R_A − I) t = R t_B − t_A`.

## PnP
EPnP writes each point as a barycentric combination of four control points; the camera-frame control
points live in the null space of a 2N×12 matrix; distance constraints fix the β coefficients (N = 1, 2, 3
approximations + Gauss-Newton). Refinement is Gauss-Newton on SE(3) with the analytic Jacobian
`∂u/∂ξ = ∂π/∂X_c · [I, −[X_c]×]`.

## Optimisation
GN: `(JᵀJ) Δ = −Jᵀr`. LM: `(JᵀJ + λ diag(JᵀJ)) Δ = −Jᵀr` with gain-ratio damping. Robust losses act
through IRLS weights `w = ρ'(s)`. Covariance `σ̂² (JᵀJ)⁻¹`, verified against Monte-Carlo in experiments 1 and 8.
BA eliminates landmarks: `S = H_cc − H_cp H_pp⁻¹ H_pc`.
