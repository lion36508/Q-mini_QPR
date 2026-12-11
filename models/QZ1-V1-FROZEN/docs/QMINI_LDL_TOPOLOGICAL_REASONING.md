# Q-Mini-LDL Topological and Planning Primitives — Phase 2

This phase adds three standalone reference components for small active concept
sets. None is wired into the default model graph.

## Cellular Sheaf Consistency

`CellularSheafConsistency` represents each fact as a node-stalk vector and
each edge with two restriction maps into a common edge stalk. The coboundary
residual is the square-root-weighted difference between the two restricted
sections. The energy is exactly one half the squared residual norm and the
Laplacian action is its gradient.

Each restriction map is normalized by its Frobenius norm, which guarantees
spectral norm at most one. For an undirected graph with weighted maximum degree
`d_max`, the block sheaf Laplacian satisfies `lambda_max(L) <= 2*d_max`.
The implementation chooses `eta <= 1/(2*d_max)` and freezes edge weights for
the duration of a diffusion segment. With that fixed PSD Laplacian the
quadratic energy is non-increasing.

This detects inconsistency relative to the learned restriction maps and graph.
A positive energy alone is not a proof that a natural-language proposition is
false; a zero-energy section may also be uninformative if the maps collapse
toward low-rank/zero maps. Restriction-map learning and calibration remain
future work.

## Kuramoto Phase Binding

`KuramotoPhaseBinding` supports at most eight active concepts. It computes
bounded content-dependent natural frequencies, a symmetric content-dependent
coupling matrix, and a discrete Kuramoto update. A cosine-positive phase gate
forms a normalized weighted readout.

The circular cosine is used directly, so angles near 0 and 2*pi are treated as
near each other. Values at or numerically close to quadrature are gated to
zero. This is a structured interference-reduction mechanism, not a proof that
bound vectors are perfectly disentangled or that all object attributes are
retained without loss.

## Bidirectional Means-Ends Planner

`BidirectionalMeansEndsPlanner` runs separate forward and goal-initialized
recurrent trajectories. Each update is a convex interpolation between the
previous latent state and a bounded proposal. The bridge energy measures the
RMS-normalized distance between the terminal trajectories.

`finite_neumann_successor` evaluates the finite series
`I + gamma*T + ... + gamma^N*T^N` for row-stochastic `T`, with at most 16
sub-goals. Its infinity-norm tail bound is
`gamma^(N+1)/(1-gamma)`, because `||T||_inf = 1`.

The planner is a latent proposal mechanism, not an optimal search algorithm.
It needs explicit sub-goal/action supervision and held-out planning tests before
any planning-capability claim.

## Scope and integration

All three components use ordinary floating-point reference operations. They do
not claim multiplier-free execution or formal general reasoning. Their
contribution to the unified cognitive energy is through scalar
`sheaf_energy` and `bridge_energy` interfaces. Ablations must isolate each
module and compare the same recurrent backbone with matched compute budgets.
