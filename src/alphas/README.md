## Hamiltonian Monte Carlo and gradient flow for flavor-degenerate HISQ

This folder contains QEX software for running Hamiltonian Monte Carlo simulations with $N_{\mathrm{f}}=4$ degenerate highly improved staggered fermions, 
Hasenbusch preconditioning, and tree-level improved Symanzik (Luescher-Weiss) gauge action. It also contains software for running and making measurements
of gradient flow observables with arbitrary rectangle flow actions. 

### Hamiltonian Monte Carlo

`alphashmc.nim` runs the HMC defined in `alphas.nim`; `hmc.json` is an example input.

#### Hasenbusch chain and n-th root pseudofermions

With A(m) = D(m) D(m)† on even sites and masses m = m<sub>0</sub> < m<sub>1</sub> < ... < m<sub>N</sub>,

    det A(m_0) = det A(m_N) * prod_k det[A(m_k) / A(m_{k+1})].

Each factor X can be split into n equal roots, det X = (det X<sup>1/n</sup>)<sup>n</sup>, with one pseudofermion per root.
Factors with n = 1 are exact (CG). Factors with n > 1 use best rational approximations in relative error, from
`rational/rationalMinimax.nim` (double precision, no MPFR), applied with the multi-shift CG. The approximations are
computed at startup, and all MPI ranks use rank 0's coefficients. Each factor is placed on one time scale of a
nested integrator.

Input (`"fermion"` block; levels listed outermost first):

```json
"fermion": {
  "levels": [
    {"integrator": "2MN", "steps": 10,
     "factors": [{"masses": [0.001, 0.005], "pseudofermions": 2}]},
    {"integrator": "2MN", "steps": 2,
     "factors": [{"masses": [0.005, 0.05]}, {"masses": [0.05, 0.4]}, {"masses": [0.4]}]}
  ],
  "rational": {"spectral-bound": 8.0, "md-tolerance": 1e-7, "action-tolerance": 1e-12}
}
```

- `masses`: one mass gives det A(m); two masses [lighter, heavier] give a Hasenbusch ratio. The factors must form a
  single chain starting at `"action"` → `"mass"` and ending with a single-mass factor; this is checked at startup.
- `pseudofermions`: the number n of equal roots of the factor (default 1).
- `steps`: per trajectory for level 0; for every other level, and for `"gauge"`, per update of the enclosing level.
- Kicks that fall at the same point of the trajectory are combined into one force evaluation (one pass through the
  smearing chain rule).
- `integrator`: any name accepted by `algorithms/integrator.nim`. The force-gradient ones (names ending in `GV`, `GP` or
  `GVG`, e.g. `4MN2F1GV`) make one extra force evaluation for each gradient term.

Rational settings, in `"fermion"` → `"rational"` (all factors) or inside a factor (that factor only):

| key | meaning | default |
| --- | --- | --- |
| `spectral-bound` | upper bound on the eigenvalues of A(0) = D(0) D(0)† on even sites | 8.0 |
| `power-iterations` | power-method estimate of the largest eigenvalue of A(0) at each heatbath; the run stops if it exceeds `spectral-bound` (0 disables) | 20 |
| `md-tolerance`, `action-tolerance`, `heatbath-tolerance` | maximum relative error of the force, action and heatbath approximations | 1e-7, 1e-12, = action |
| `md-degree`, `action-degree`, `heatbath-degree` | fixed degree instead of a tolerance | — |
| `max-degree` | largest degree tried for a tolerance | 64 |

For a factor with n roots the approximated functions are y<sup>-1/n</sup> (action and force) and y<sup>1/(2n)</sup>
(heatbath) for det A(m), and ((y + d)/y)<sup>1/n</sup> and (y/(y + d))<sup>1/(2n)</sup> for a ratio, with
y ∈ [m<sup>2</sup>, m<sup>2</sup> + spectral-bound] the eigenvalue of A(lighter mass) and d = m<sub>h</sub><sup>2</sup> - m<sub>l</sub><sup>2</sup>.
The startup output lists every approximation with its degree, its audited maximum relative error, a lower bound on
the best possible error, and its coefficients.

The older input, `"action"` → `"hasenbusch-mass"` with `"fermion"` → `"integrator"`/`"steps"`, still works and gives
the factors [mass, hasenbusch-mass] and [hasenbusch-mass], each with n = 1, on one level. It reproduces the previous
code bit for bit.

`"hmc"` → `"force-monitor": true` prints `FORCE factor k level j: dtau ... rms ... max ...` (force per link,
|F| = sqrt(tr F†F), divided by the step) at every fermion kick, and `FORCE gauge: ...` at every gauge kick. In this
mode each factor is evaluated separately.

`rhmctest.nim` checks the rational factors on a configuration. For every rational factor X with n roots it compares
the n-th power of the action and force approximations with X applied exactly, checks the heatbath against the action,
and estimates the largest eigenvalue of A(0). It takes the same JSON and flags as `alphashmc`.

### Gradient flow

details...
