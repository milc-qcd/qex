# Rational approximation for RHMC

Best rational approximations in relative error, computed in double precision,
for RHMC. No MPFR and no extended precision.

For 0 < a < b this finds the type (n, n) rational function r that minimizes

    max over [a, b] of |f(x) - r(x)| / |f(x)|

and returns it as partial fractions, the form a multi-shift solver applies:

    r(x) = c0 + sum_k c_k / (x + s_k),   s_k > 0.

## Method

1. AAA (Nakatsukasa, Sète, Trefethen, arXiv:1612.00337) picks barycentric
   support points on a grid that is logarithmic in x.
2. AAA-Lawson (arXiv:1908.06001; also arXiv:1705.10132) reweights the
   barycentric least-squares problem until the error nearly equioscillates.
3. Barycentric Remez (Filip, Nakatsukasa, Trefethen, Beckermann,
   arXiv:1705.10132, the method behind Chebfun's `minimax`) converges to the
   best approximation, usually quadratically. Support points sit at every
   other reference point, and each step is a symmetric-definite eigenproblem.
   These two steps are what makes double precision sufficient: the monomial
   form used by classical Remez codes is what forces multiprecision.
4. Conversion to partial fractions, in three passes:
   - the poles are the real roots of the barycentric denominator;
   - the constant and residues are refitted by least squares;
   - poles and residues are then fitted jointly by Levenberg–Marquardt.

   A final Remez exchange on the partial fractions themselves is kept if it
   lowers the error.

If AAA-Lawson does not give 2n+2 alternation points, the solver instead
raises the degree one step at a time from type (1, 1).

Every result carries an error bracket:

- `levelledError` is a lower bound on the best possible error;
- `auditError` is the maximum error of the partial fractions, as evaluated
  in double precision, on 40001 log-spaced points plus the reference points;
- `roundingFloor` estimates the double-precision rounding error of evaluating
  the partial fractions.

## Build and test

From the QEX root (`bin/` there is ignored by git):

    nim c -d:release -o:bin/testRationalMinimax src/alphas/rational/testRationalMinimax.nim
    bin/testRationalMinimax          # 123 checks, about 11 s
    nim c -d:release -o:bin/rhmcCoefficients src/alphas/rational/rhmcCoefficients.nim

The library is standard-library Nim only: `rationalMinimax.nim` (solver),
`rationalLinalg.nim` (QR, Jacobi SVD and eigensolver, Cholesky, LU). Other
alphas code can import it as `alphas/rational/rationalMinimax`.

The tests check the solver against Zolotarev's explicit best approximation of
x^(-1/2). The oracle is built from Jacobi elliptic functions and certified by
its own equioscillation. The tests also verify, from the returned partial
fractions alone, that the error alternates in sign at 2n+2 points. The
de la Vallée Poussin bound then gives the gap to the best possible error.

## Coefficients for RHMC

    bin/rhmcCoefficients --lambda-min A --lambda-max B --factor SHIFT:POWER \
        [--factor SHIFT:POWER ...] (--degree N | --tolerance E) [--output FILE]

The tool approximates `f(x) = prod (x + SHIFT)^POWER` on [A, B], and
approximates `1/f` at the same degree. Its output uses the key layout of QEX's
`RemezCoefficients`:

- `f0`, `alpha`, `beta` approximate `f`;
- `if0`, `ialpha`, `ibeta` approximate `1/f`;
- `r(x) = f0 + sum alpha[k]/(x + beta[k])`.

It also writes the error bounds and the rounding floors. `x` is the eigenvalue
variable of whichever operator the bounds A and B describe. For example:

    # fourth root: x^(-1/4)
    --factor 0:-1/4
    # Hasenbusch ratio with an n-th root, in the variable of the lighter operator
    --factor d:1/4 --factor 0:-1/4

## Accuracy, from the test suite

Unless noted, the interval is [4e-6, 64], 7.2 decades.

| case | n | levelled (lower bound) | audited | gap to bound |
|---|---|---|---|---|
| x^(-1/2) on [3e-8, 3], vs Zolotarev | 16 | 8.469298e-07 | 8.469298e-07 | Zolotarev agrees to its own precision |
| x^(-1/4) | 24 | 3.98087e-11 | 3.98108e-11 | 8e-5 |
| x^(+1/4) | 24 | 3.98104e-11 | 3.98557e-11 | 1.6e-3 |
| ((x+0.64)/x)^(1/4) | 16 | 7.14509e-10 | 7.14509e-10 | 1e-6 |
| x^(-1/4), tolerance 1e-14 | 33 | 4.1e-15 | 6.8e-15 | rounding floor |

A degree-24 approximation takes about 0.4 s.

## Limits

- **Relative error only, and a > 0.** The interval and the sampling are
  logarithmic in x.
- **The audited error is a dense-sample maximum, not a proof of the
  supremum.** The extremum search refines every sign run of the error by
  golden-section search, and the audit grid is independent of it.
- **Rounding floor.** Partial fractions for x^(+p) put negative residues
  against a large constant. Evaluated in double precision they cannot get
  below about 3e-13 on [1e-5, 90], whatever computed them. For x^(-p) the
  terms are all positive and the floor is about 2e-15. Tolerance mode reports
  this case explicitly instead of raising the degree further.
- **Degree ceiling.** Past about n = 35 on these intervals the best possible
  error is near 1e-16 and the levelled-error step breaks down. Those degrees
  are unusable in double precision anyway.
