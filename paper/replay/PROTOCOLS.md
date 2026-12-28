# Numerical protocols

See [the replay guide](README.md) for the output files. The [pinned acquisition commit](https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1/tree/624cd67d0d01d0dd300f3810c31a6fb3001f9b75) fixes the input provenance.

## Table II

Run `python3 retention.py` with NumPy in the replay output directory. The file table_II.csv reports the four rows printed in the paper. The uncoupled map in retention_summary.csv supplies a check of the separate-map bound. No model or feature cache is required. The input files are exact copies of [the public retention data](https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1/tree/624cd67d0d01d0dd300f3810c31a6fb3001f9b75/experiments/olmoe/retention/data). The script checks their SHA-256 digests before use. The [collection protocol](https://github.com/XinyuZhangPhysics/PhysicsForAI_Project1/blob/624cd67d0d01d0dd300f3810c31a6fb3001f9b75/src/acquisition/olmoe/retention.py) fixes each token's checkpoint top-eight membership and recomputes the full softmax probabilities.

- recomputed_states.json contains the reference states, six gradients and Hessians on that reference, and eight signed trajectories at two amplitudes. Use the first six coordinates for expert rescaling and the last six for the router. The table uses the Hessian from this file throughout, including the construction of the initial probes. The similarly named rotation experiment is separate.
- path_lengths.csv provides a check against the recorded distances. For each of the six steps, each amplitude and each canonical direction, compare the unordered pair of retentions. Only the trajectories in recomputed_states.json have explicit signs. The generic control in path_lengths.csv is outside the four-probe comparison.
- The step size is the smaller of 0.10 divided by the largest absolute initial Hessian eigenvalue and 0.005 divided by the initial gradient norm. Verify all six reference updates. Recover both reflected unit vectors from the initial Hessian, allowing one simultaneous sign reversal of the singular pair. All four models act on these same vectors.
- In retention_summary.csv the first three model predictions apply six identical linear updates. With X and U the positive square roots of the initial diagonal blocks, the router-by-expert block is zero, alpha U X, or the original mixed block. Here alpha is one sixth of the trace of the normalized mixed block in the matched bases. The last model applies the six full linear updates in time order. It uses later curvature measurements and cannot be predicted from the initial Hessian alone.
- retention_arms.csv gives the ratios to initial distance at steps 0 through 6. retention_summary.csv lists dimensionless fractions. Multiply by 100 for Table II. The two RMS columns average over the signs separately for each direction. For linear maps the signs give identical lengths. The pair_contrast column compares the two RMS lengths within a row. Its observed value is the tight lower bound for independent endpoint maps. It is not the model fitting error. The last column is the maximum of the four absolute relative errors against the measured lengths, taken separately at each amplitude before any averaging over signs.
- The scalar and full comparisons are retrospective. All models use the same step size, physical coordinates and probes. The full model supplied the probe directions. Measurements and predictions share the same source documents.

## Figure 1

Panel (a) shows level curves of the signed margin x tanh(u) at ±0.11, ±0.30 and ±0.56. The horizontal arrows at x = 0 show the initial expert drive tanh(u)/2. All arrow lengths use a common scale factor of 1.6. The arrows show only the expert component of the negative task gradient.

Panel (b) uses a = 0.5, mu = 0.55 and eta = 1/mu. The expert and router coordinates are half-differences. The first initial state is (a,0), the second (0,a). The program iterates the exact axis map of Appendix A and verifies each step against the simultaneous gradient update of the full regularized loss in Sec. II.C. The axis map avoids rounding errors in subtracting the penalty step. The normalized variance is x squared divided by a squared. The output vanishes and the task loss is log(2) throughout. The penalty can differ between the trajectories.

The file axis_exchange.csv records the two states and their normalized variances at each integer step from zero to five. Connecting lines guide the eye. This is a deterministic illustration with no fitted parameters or model measurements.

## Figure 2

For each of the twelve combinations of penalty offset and learning-rate ratio, truncate both signed trajectories before either full displacement first exceeds 1.4 times its initial norm. Regress the log projected norm against the update index with an intercept for each sign and average the two slopes. The retained windows span 7–72 updates. The horizontal coordinate is epsilon/(1−epsilon). The secant uses the difference of those coordinates at opposite offsets. Compare its slope with the inverse of 5 + 5/r_eta.

## Figures 3 and 6

The analytic plotting script evaluates the transverse crossover in Appendix E and the reflected-pair example in Appendix C. The first positive crossing for the plotted separation is checked independently in check.py.

## Figure 7, shared directions and stability of the mean loss

The one-step measurements in transfer_inputs.json come from experiments/smollm2/transfer/data/measurements.json at the pinned acquisition commit linked above. Manuscript batches 1 through 8 correspond in order to archive indices 0 through 7. Batches 7 and 8 were used for the retrospective test of the mean response on the first six. No additional batches were collected.

The model evaluation used the single-precision transfer protocol. The subsequent contractions used double precision. The source power iteration reached its cap as recorded in source_axis.json. The archived source directions are used throughout. A new diagonalization checks their accuracy. The acquisition convention is C = -B. Reversing one source axis converts it to the convention of Sec. V.D. This leaves all reported scalar tests unchanged.

### Frozen inputs

In transfer_grams.npz, index 0 is the source and indices 1 through 8 are the targets. The nine lower triangles in lower, including their diagonals, reconstruct the symmetric matrices Q = C C^T / rho^2. Each matrix has 576 rows. The source leading singular value rho is h1. The signed source router and expert directions are denoted here by u and v. For each batch x = C v / rho, y = C^T u / rho, d = u^T x. The array Ygram contains all inner products of the nine y vectors. The matrix U contains four leading router directions per batch in descending singular-value order, with the source first. Vgram contains the Gram matrix of their expert partners. Vdot gives the inner products of these partners with v. The remaining inputs include the expert dimension dx and residuals from the operator checks. No model parameters or token sequences are required for this replay.

### Calculations

- Panel (a) uses the reported odd one-step displacement norm and signed projection for each offset. Its values are percentages. The archival regularizer in the projection denominator changes the squared ratio by less than 1e-24.
- Panel (b) uses sqrt(y^T y - d^2) divided by sqrt(1-epsilon). The expert displacement is constrained to the orthogonal complement of v. This differs from maximizing over both sectors, which gives sqrt(lambda_max(Q)/(1-epsilon)).
- An auxiliary isotropic comparison uses the norms of y and x separately, divided by sqrt(trace(Q)/D) with D = 576 and 884736, respectively. Both gain columns remain in transfer.csv.
- Panel (c) holds the positive offset fixed at 0.08 for every target set. The first bar spans the eight unrestricted leading singular values. Each triangle is the maximum upper bound on the operator norm of the averaged normalized mixed block over subsets of that size. No pooled operator norms were measured. The calculation assumes an equal mean of the task losses with unchanged quadratic costs at the same duplication point. It makes no assertion about sequential updates.
- Each normalized target has squared singular values given by the eigenvalues of Q divided by 0.92. With hi and lo denoting the first two, the leading expert vectors are weighted by sqrt(hi - lo). The Gram matrix of these weighted vectors is the corresponding principal submatrix of weighted in transfer.py. For m batches the squared bound in Appendix G.3 is the sum of the m values of lo and the largest eigenvalue of this Gram matrix, divided by m. The formula is exact at m = 1.
- pool_subsets.csv covers all 255 nonempty subsets. Eight binary columns indicate membership. For the 247 subsets with at least two members, upper_bound is the square root of the right side of the spectral bound in Appendix G.3. The column fixed_router gives the norm of the averaged normalized response for the source router from Ygram. It is a lower bound on the unrestricted norm. The additional uniform_bound uses sqrt(0.33 + 0.85 (1 + 0.047 (m - 1))/m), from the maximum absolute row sum of the Gram matrix of unweighted leading expert vectors. At m = 2 this reproduces the conservative pair argument in Sec. V.D. All comparisons use unrounded arrays.
- pool_summary.csv records m, the number of subsets, and the smallest and largest bounds at that size. The largest of the 28 pair bounds is about 0.86421, and the eight-batch bound is about 0.64041.
- transfer.csv contains the panel data and spectral diagnostics. fixed_pair.csv reconstructs the scores from a factorization of Ygram, with and without projecting away v before averaging. The column score is in units of h1. The column normalized_plus divides it by sqrt(0.92).
- pair_exclusion.csv gives all 28 unordered target pairs. For each target, the necessary squared overlap with its first right singular vector is strictly larger than (1 - s2^2)/(s1^2 - s2^2), where the singular values include the positive-offset cost normalization. The maximum possible sum of the two squared overlaps is one plus the absolute inner product of the two leading expert directions. A positive margin excludes a common expert direction.

## Figure 4

The split inputs use the same source batch, layer, group signs and critical direction at all three offsets. The signs refer to entries of the balanced contrast (1,1,-1,-1)/2. They are assigned before diagonalization. The two group minima are never sorted relative to one another.

- contractions.csv contains the 32 source-sequence contractions in the public split data. The column means h, c and q give the leading singular value h, the signed cubic coefficient q/(8 h^(3/2)) and the routing quartic coefficient -4c/(3 h^2). The curve in panel (c) uses the absolute value of the cubic coefficient and the full quartic coefficient from frozen.csv.
- blocks.npz stores the lower triangles, including the diagonals, of the twelve symmetric 576 by 576 arrays C and D. Their keys match the CSV stems in experiments/smollm2/split/data. Recover either full array by reflecting the lower triangle. No values are rounded. The script follows the compressed spectrum construction in experiments/smollm2/split/src/run.py. It checks the negative index by a second calculation on the Schur complement.
- stationary.csv contains the penalty offset, the Euclidean norm of the stationary displacement in balanced coordinates, its signed cosine with the duplication axis, the final longitudinal Ritz value in units of h and the corresponding residual. The cosine is the field named cosine in each stationary result.json generated by src/acquisition/split/measure.py. The overlap field of the public metrics files describes a Ritz vector and cannot replace this cosine.
- With equal learning rates 0.2/h, the critical amplitude is sqrt(h/2) times the displacement norm times the axis cosine.  The calculation uses the measured amplitudes at full precision.
- Panel (a) uses 0.2 times the two smallest within-pair Hessian eigenvalues in units of h. Panel (b) uses their signed kinetic stiffness difference multiplied by sqrt(N) times T_star divided by 12A, with N = 4 and T_star = 10. The horizontal line uses the token sum alone. Panel (c) combines the growing mode from panel (a) with the longitudinal Ritz estimate using the discrete logarithmic rates. The spectral offset is epsilon/(1-epsilon).
- The spectral and angular estimates share the same batch, stationary points, projected amplitudes and sign convention. Panel (b) uses neither the longitudinal Ritz estimate nor a fit. Its open circles and solid triangles are shifted by 3.6 points to the left and right for visibility. The three offsets do not independently determine a critical exponent.

### Loss measurements in Fig. 4(b)

The 960 rows in angular_inputs.csv are ordered by offset, sequence index, group and positive step size in radians. The group sign specifies the pair. The next two columns after the step are the changes in cross-entropy from zero angle for positive and negative rotations. These two signs are distinct from the group sign. Each value is a mean over 255 targets from one sequence. Each rotation holds the internal displacement fixed and turns the balanced contrast toward (1,-1,0,0)/sqrt(2) or (0,0,1,-1)/sqrt(2). The quadratic penalties stay constant.

For each pair and step s, average the sum of the two loss changes over 32 sequences and divide by s squared. Subtract the result at 0.02 rad from four times the result at 0.01 rad and divide by three. For N = 4, the angular curvature formula in Sec. VI gives the signed estimate as the positive-pair curvature minus the negative-pair curvature, divided by 6 A^3. The script angular.py computes A from stationary.csv and the leading singular value. It runs without blocks.npz or spectra.csv.

The remaining three input columns repeat the zero-angle derivative checks across steps. They give the contraction of the second output derivative with the loss gradient and the first and second derivatives computed by automatic differentiation using the same gradient. They do not contribute to the plotted triangles. The two adjacent step pairs (0.04, 0.02) and (0.01, 0.005) test step sensitivity. The single 0.001 rad step diagnoses subtraction error and is excluded from the fourth-order calculation. The final column of angular.csv reports its signed discrepancy relative to the derivative check. These checks quantify numerical agreement on a fixed batch. They do not estimate the finite-amplitude correction or sampling uncertainty.

## Figure 5

The six chart files reproduce the radial and five perpendicular controls from experiments/olmoe/rotation/data. The script rotation.py recomputes the norms of the total coupling and its two contributions in the same sector metrics. The norms need not add. The step limits in frozen.csv come from the fixed-support steps comparison in the twelve radial coordinates. The trial rate lies between the two upper limits.

For the sensitivity calculation in Appendix F.4, use the primary Hessian, four alternative contrasts and four overlapping document samples. Require the expert block alone to be stable at an expert learning rate of 2.5. For each of the eight admissible Hessians, fit the scalar by tracing the normalized mixed block and divide by six. Compute both upper limits by the Schur complement at kinetic stiffness two. The relative excess uses the full limit as denominator. The trial rate of 2.10 lies between the limits in two of the eight cases.

## Optional comparison with public data

Run the following command with a local checkout at the pinned acquisition commit linked above. It compares the twelve matrices, contractions, stationary lengths, Ritz data and quartic coefficient against the acquisition files. This comparison does not download any data.

~~~sh
python3 compare_release.py /path/to/PhysicsForAI_Project1
~~~
