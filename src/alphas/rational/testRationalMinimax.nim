## Checks of the double-precision minimax solver.
##
## Oracle: Zolotarev's explicit best approximation of y^(-1/2), type (m, m),
##   R(y) = A prod_{l=1..m} (y + c_{2l})/(y + c_{2l-1}),
##   c_l = sn^2(l K/(2m+1); k)/cn^2(l K/(2m+1); k),  k = sqrt(1 - ymin/ymax),
## on [1, ymax/ymin]. It is built here from Jacobi elliptic functions alone and
## certified independently by counting its own equioscillation points, so the
## comparison does not rely on the solver.

import std/[fenv]
import std/[math]
import std/[monotimes]
import std/[strformat]
import std/[times]

import rationalMinimax

var failures = 0

proc check(condition: bool; message: string) =
  if condition: echo "  ok    ", message
  else:
    echo "  FAIL  ", message
    inc failures

# Jacobi elliptic functions by the arithmetic-geometric mean (descending Landen).

proc ellipticK(kprime: float64): float64 =
  var a = 1.0
  var b = kprime
  for _ in 0..<60:
    let an = 0.5*(a + b)
    b = sqrt(a*b)
    a = an
    if abs(a - b) <= 1e-17*a: break
  PI/(2.0*a)

proc jacobiAmplitude(u, kprime: float64): float64 =
  var a = @[1.0]
  var c = @[sqrt((1.0 - kprime)*(1.0 + kprime))]
  var b = kprime
  while abs(c[^1]) > 1e-17*a[^1] and a.len < 60:
    let an = 0.5*(a[^1] + b)
    let cn = 0.5*(a[^1] - b)
    b = sqrt(a[^1]*b)
    a.add an
    c.add cn
  let n = a.len - 1
  var phi = pow(2.0, float64(n))*a[n]*u
  for i in countdown(n, 1):
    phi = 0.5*(phi + arcsin(c[i]*sin(phi)/a[i]))
  phi

proc zolotarevError(m: int; ratio: float64; samples = 400001): tuple[error, spread: float64; alternations: int] =
  ## Max relative error of Zolotarev's type (m, m) approximation of y^(-1/2)
  ## on [1, 1/ratio], the number of sign runs of its error, and the spread
  ## (largest - smallest)/largest of the run maxima, which is zero for a best
  ## approximation.
  let kprime = sqrt(ratio)
  let bigK = ellipticK(kprime)
  var c = newSeq[float64](2*m + 1)
  for l in 1..2*m:
    let phi = jacobiAmplitude(float64(l)*bigK/float64(2*m + 1), kprime)
    c[l] = tan(phi)^2
  var g = newSeq[float64](samples)
  var gmin = Inf
  var gmax = -Inf
  for i in 0..<samples:
    let y = exp(-ln(ratio)*float64(i)/float64(samples - 1))
    var v = sqrt(y)
    for l in 1..m: v *= (y + c[2*l])/(y + c[2*l - 1])
    g[i] = v
    gmin = min(gmin, v)
    gmax = max(gmax, v)
  let a = 2.0/(gmax + gmin)
  result.error = (gmax - gmin)/(gmax + gmin)
  var runMax: seq[float64]
  var lastSign = 0
  for v in g:
    let e = 1.0 - a*v
    let s = if e >= 0: 1 else: -1
    if s != lastSign:
      runMax.add 0.0
      lastSign = s
    runMax[^1] = max(runMax[^1], abs(e))
  result.alternations = runMax.len
  var lo = Inf
  for v in runMax: lo = min(lo, v)
  result.spread = (result.error - lo)/result.error

proc reportShape(name: string; ap: Approximation) =
  echo &"  {name}: n={ap.degree} [{ap.initialization}] iters={ap.remezIterations}+{ap.fractionIterations} bary={ap.barycentricError:.3e} " &
       &"levelled={ap.levelledError:.6e} max={ap.maxError:.6e} audit={ap.auditError:.6e} " &
       &"shifts=[{ap.fractions.shifts[0]:.3e}, {ap.fractions.shifts[^1]:.3e}]"

proc checkStructure(name: string; f: TargetFunction; ap: Approximation; residueSign: float64) =
  let n = ap.degree
  check ap.fractions.shifts.len == n and ap.fractions.residues.len == n,
        name & ": n real poles"
  var positive = true
  var signs = true
  for k in 0..<n:
    if not (ap.fractions.shifts[k] > 0.0): positive = false
    if not (ap.fractions.residues[k]*residueSign > 0.0): signs = false
  check positive, name & ": all shifts positive (poles on the negative axis)"
  check signs, name & ": residue signs as expected for this function class"
  # Optimality certificate computed here from the returned partial fractions:
  # if their error alternates in sign at 2n+2 ordered points, the best
  # possible error is at least min |e| there (de la Vallee Poussin).
  var alternates = ap.references.len == 2*n + 2
  var lowerBound = Inf
  var previous = 0.0
  for l, x in ap.references:
    let e = (f(x) - ap.fractions.evaluate(x))/abs(f(x))
    if l > 0 and e*previous >= 0.0: alternates = false
    previous = e
    lowerBound = min(lowerBound, abs(e))
  check alternates, name & ": partial-fraction error alternates in sign at 2n+2 points"
  let gap = ap.auditError - lowerBound
  check gap <= 3e-3*lowerBound or gap <= 3e-14,
        name & &": audited error {ap.auditError:.4e} vs certified lower bound {lowerBound:.4e} (gap {gap/lowerBound:.1e} relative)"

echo "Zolotarev oracle, y^(-1/2):"
for (ratio, m) in [(1e-4, 4), (1e-4, 8), (1e-6, 8), (1e-6, 12), (1e-8, 16), (1e-8, 20)]:
  let z = zolotarevError(m, ratio)
  check z.alternations == 2*m + 2,
        &"Zolotarev m={m} ratio={ratio:.0e}: {z.alternations} alternations, own spread {z.spread:.1e}"
  let f: TargetFunction = proc(x: float64): float64 = 1.0/sqrt(x)
  # same problem on a shifted interval: relative error is scale invariant
  let ap = minimax(f, 3.0*ratio, 3.0, m)
  let rel = ap.maxError/z.error - 1.0
  check abs(rel) <= max(2.0*z.spread, 1e-6) and ap.levelledError <= z.error*(1.0 + 1e-9),
        &"m={m} ratio={ratio:.0e}: minimax {ap.maxError:.10e} (levelled {ap.levelledError:.10e}) vs Zolotarev {z.error:.10e} (rel diff {rel:.1e}, init {ap.initialization})"

echo "Powers and Hasenbusch ratios on [4e-6, 64]:"
let lo = 4e-6
let hi = 64.0
let cases: seq[(string, TargetFunction, float64)] = @[
  ("x^(-1/4)", (proc(x: float64): float64 = pow(x, -0.25)), 1.0),
  ("x^(+1/4)", (proc(x: float64): float64 = pow(x, 0.25)), -1.0),
  ("x^(-1/2)", (proc(x: float64): float64 = pow(x, -0.5)), 1.0),
  ("x^(+1/8)", (proc(x: float64): float64 = pow(x, 0.125)), -1.0),
  ("x^(-3/4)", (proc(x: float64): float64 = pow(x, -0.75)), 1.0),
  ("((x+0.64)/x)^(1/4)", (proc(x: float64): float64 = pow((x + 0.64)/x, 0.25)), 1.0),
  ("(x/(x+0.64))^(1/8)", (proc(x: float64): float64 = pow(x/(x + 0.64), 0.125)), -1.0)]
for (name, f, residueSign) in cases:
  for n in [8, 16, 24]:
    let t0 = getMonoTime()
    let ap = minimax(f, lo, hi, n)
    let dt = (getMonoTime() - t0).inMilliseconds
    reportShape(name & &" ({dt} ms)", ap)
    checkStructure(name & &" n={n}", f, ap, residueSign)

echo "Degree for a tolerance:"
for (tol, name) in [(1e-6, "1e-6"), (1e-10, "1e-10"), (1e-14, "1e-14")]:
  let f: TargetFunction = proc(x: float64): float64 = pow(x, -0.25)
  let t0 = getMonoTime()
  let ap = minimaxForTolerance(f, lo, hi, tol)
  let dt = (getMonoTime() - t0).inMilliseconds
  reportShape(&"x^(-1/4) to {name} ({dt} ms)", ap)
  check ap.auditError <= tol, &"x^(-1/4) meets {name} with n={ap.degree}"
  if ap.degree > 1:
    let lower = minimax(f, lo, hi, ap.degree - 1)
    check lower.levelledError > tol, &"n={ap.degree - 1} cannot meet {name} (best error >= {lower.levelledError:.3e})"

if failures > 0:
  echo failures, " check(s) failed"
  quit 1
echo "all checks passed"
