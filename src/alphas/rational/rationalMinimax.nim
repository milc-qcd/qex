## Best rational approximation in relative error, in double precision.
##
## For 0 < a < b and a target f that is nonzero on [a, b], this computes the
## type (n, n) rational function r minimizing max |f(x) - r(x)|/|f(x)| over
## [a, b], and returns it in partial fractions
##
##   r(x) = c0 + sum_k c_k/(x + s_k),
##
## the form a multi-shift solver applies.
##
## Method (no multiprecision anywhere):
## 1. AAA (Nakatsukasa, Sete, Trefethen, arXiv:1612.00337) picks support
##    points on a sample grid that is logarithmically spaced on [a, b].
## 2. AAA-Lawson (Filip, Nakatsukasa, Trefethen, Beckermann, arXiv:1705.10132;
##    Nakatsukasa, Trefethen, arXiv:1908.06001) reweights the barycentric
##    least-squares problem until the error nearly equioscillates.
## 3. The barycentric Remez algorithm of arXiv:1705.10132 then converges to the
##    best approximation, usually quadratically. Support points sit at every
##    other reference point, which makes the basis well conditioned, and each
##    levelled-error step is a symmetric-definite eigenproblem.
## 4. Partial fractions: poles are the real roots of the denominator; constant
##    and residues are refitted by least squares to the barycentric values;
##    poles and residues are then fitted jointly (Levenberg-Marquardt), and a
##    last Remez exchange on the partial fractions themselves is kept if it
##    helps. Whatever is returned is audited as evaluated, in double precision.
## If the AAA-Lawson start does not give enough alternation points, the solver
## falls back to raising the degree one step at a time from type (1, 1).
## Certificates: levelledError <= best possible error <= auditError.
## roundingFloor estimates the error of evaluating the partial fractions in
## double precision; for x^(+p) (negative residues against a large constant)
## it is near 1e-13 on spectra spanning 7 decades, whatever computed the
## coefficients.

import std/[algorithm]
import std/[fenv]
import std/[math]

import rationalLinalg

export rationalLinalg

type
  TargetFunction* = proc(x: float64): float64

  Barycentric* = object
    ## r(x) = sum_k numerator[k]/(x - support[k]) / sum_k denominator[k]/(x - support[k])
    support*, numerator*, denominator*: seq[float64]

  PartialFractions* = object
    ## r(x) = constant + sum_k residues[k]/(x + shifts[k])
    constant*: float64
    residues*, shifts*: seq[float64]

  Approximation* = object
    degree*: int
    lower*, upper*: float64
    barycentric*: Barycentric
    references*: seq[float64]
    levelledError*: float64 ## |lambda| of the last Remez step: lower bound on the best error
    maxError*: float64      ## max relative error found by the extremum search: upper bound
    remezIterations*: int
    initialization*: string ## which start succeeded
    barycentricError*: float64 ## max error of the barycentric stage
    fractionIterations*: int
    fractions*: PartialFractions
    auditError*: float64    ## max relative error of `fractions` on a dense grid
    roundingFloor*: float64 ## estimated rounding error of evaluating `fractions` in double

  MinimaxError* = object of CatchableError

  MinimaxOptions* = object
    samples*: int            ## AAA-Lawson sample points; 0 selects max(2000, 80(n+1))
    lawsonSteps*: int
    spreadTolerance*: float64 ## stop when maxError - levelledError <= this*maxError
    maxRemezIterations*: int
    auditPoints*: int
    trace*: bool             ## print each Remez step to stderr

proc defaultOptions*: MinimaxOptions =
  MinimaxOptions(samples: 0, lawsonSteps: 40, spreadTolerance: 1e-8,
                 maxRemezIterations: 60, auditPoints: 40001)

proc fail(message: string) {.noreturn.} =
  raise newException(MinimaxError, message)

# Evaluation

proc evaluate*(r: Barycentric; x: float64): float64 =
  var num, den = 0.0
  for k in 0..<r.support.len:
    let dx = x - r.support[k]
    if dx == 0.0: return r.numerator[k]/r.denominator[k]
    num += r.numerator[k]/dx
    den += r.denominator[k]/dx
  num/den

proc evaluate*(p: PartialFractions; x: float64): float64 =
  result = p.constant
  for k in 0..<p.residues.len: result += p.residues[k]/(x + p.shifts[k])

proc relativeError(fx, rx: float64): float64 {.inline.} = (fx - rx)/abs(fx)

proc evaluationNoise(r: Barycentric; x: float64): float64 =
  ## Rounding-error estimate for r(x) relative to |r(x)|: cancellation factors
  ## of the numerator and denominator sums, times the unit roundoff.
  var num, den, numAbs, denAbs = 0.0
  for k in 0..<r.support.len:
    let dx = x - r.support[k]
    if dx == 0.0: return 2.0*epsilon(float64)
    num += r.numerator[k]/dx
    den += r.denominator[k]/dx
    numAbs += abs(r.numerator[k]/dx)
    denAbs += abs(r.denominator[k]/dx)
  epsilon(float64)*(2.0 + numAbs/abs(num) + denAbs/abs(den))

proc logGrid(a, b: float64; count: int): seq[float64] =
  result = newSeq[float64](count)
  let la = ln(a)
  let lb = ln(b)
  for i in 0..<count: result[i] = exp(la + (lb - la)*float64(i)/float64(count - 1))
  result[0] = a
  result[^1] = b

proc checkTarget(f: TargetFunction; x: openArray[float64]): seq[float64] =
  result = newSeq[float64](x.len)
  for i, xi in x:
    result[i] = f(xi)
    if not (result[i].classify in {fcNormal, fcSubnormal}):
      fail("target is zero or not finite at x = " & $xi)

# Alternation bookkeeping

proc sameSign(u, v: float64): bool {.inline.} = (u >= 0.0) == (v >= 0.0)

proc trimAlternation(x, e: var seq[float64]; count: int) =
  ## Drops points of an alternating sequence until `count` remain, keeping
  ## alternation and the largest errors.
  while x.len > count:
    var drop: seq[int]
    if x.len - count == 1:
      drop = @[if abs(e[0]) <= abs(e[^1]): 0 else: x.len - 1]
    else:
      var k = 0
      for i in 1..<x.len:
        if abs(e[i]) < abs(e[k]): k = i
      if k == 0 or k == x.len - 1: drop = @[k]
      elif abs(e[k-1]) <= abs(e[k+1]): drop = @[k-1, k]
      else: drop = @[k, k+1]
    for i in countdown(drop.len - 1, 0):
      x.delete(drop[i])
      e.delete(drop[i])

proc alternatingPoints(x, e: seq[float64]): tuple[x, e: seq[float64]] =
  ## One point of largest |e| per maximal run of constant sign.
  var i = 0
  while i < x.len:
    var best = i
    var j = i
    while j < x.len and sameSign(e[j], e[i]):
      if abs(e[j]) > abs(e[best]): best = j
      inc j
    result.x.add x[best]
    result.e.add e[best]
    i = j

# AAA and AAA-Lawson

proc aaa(z, f: seq[float64]; degree: int): Barycentric =
  ## Interpolatory AAA with relative weights 1/|f|, stopped at degree+1
  ## support points.
  let m = z.len
  var isSupport = newSeq[bool](m)
  var approx = newSeq[float64](m)
  var mean = 0.0
  for v in f: mean += v
  mean /= float64(m)
  for j in 0..<m: approx[j] = mean
  var support: seq[int]
  var beta: seq[float64]
  for step in 0..degree:
    var jmax = -1
    var emax = -1.0
    for j in 0..<m:
      if isSupport[j]: continue
      let e = abs(f[j] - approx[j])/abs(f[j])
      if e > emax:
        emax = e
        jmax = j
    support.add jmax
    isSupport[jmax] = true
    var rows: seq[int]
    for j in 0..<m:
      if not isSupport[j]: rows.add j
    var loewner = newMatrix(rows.len, support.len)
    for row, j in rows:
      for k, s in support:
        loewner[row, k] = (f[j] - f[s])/(z[j] - z[s])/abs(f[j])
    beta = smallestRightSingularVector(loewner)
    for j in rows:
      var num, den = 0.0
      for k, s in support:
        let c = beta[k]/(z[j] - z[s])
        num += c*f[s]
        den += c
      approx[j] = num/den
    for s in support: approx[s] = f[s]
  result.support = newSeq[float64](support.len)
  result.numerator = newSeq[float64](support.len)
  result.denominator = beta
  for k, s in support:
    result.support[k] = z[s]
    result.numerator[k] = beta[k]*f[s]

proc maxRelativeError(r: Barycentric; z, f: seq[float64]): float64 =
  for j in 0..<z.len:
    let e = abs(relativeError(f[j], r.evaluate(z[j])))
    if not (e <= result): result = e  # also propagates NaN

proc lawson(z, f: seq[float64]; start: Barycentric; steps: int): Barycentric =
  ## AAA-Lawson: fixed support points, numerator and denominator weights
  ## found by the reweighted least-squares problem
  ## min ||sqrt(w) (f D - N)/|f| ||, ||alpha||^2 + ||beta||^2 = 1,
  ## with w <- w |e|^gamma and gamma halved whenever the max error grows.
  let t = start.support
  let n1 = t.len
  var rows: seq[int]
  for j in 0..<z.len:
    if z[j] notin t: rows.add j
  var w = newSeq[float64](rows.len)
  for i in 0..<w.len: w[i] = 1.0/float64(w.len)
  result = start
  var bestError = maxRelativeError(start, z, f)
  var previousError = Inf
  var gamma = 1.0
  var a = newMatrix(rows.len, 2*n1)
  var e = newSeq[float64](rows.len)
  for step in 0..<steps:
    for row, j in rows:
      let sw = sqrt(w[row])/abs(f[j])
      for k in 0..<n1:
        let c = 1.0/(z[j] - t[k])
        a[row, k] = sw*c
        a[row, n1 + k] = -sw*f[j]*c
    let v = smallestRightSingularVector(a)
    let candidate = Barycentric(support: t, numerator: v[0..<n1],
                                denominator: v[n1..<2*n1])
    let err = maxRelativeError(candidate, z, f)
    if not (err < Inf): break
    if err < bestError:
      bestError = err
      result = candidate
    if err >= previousError: gamma *= 0.5
    previousError = err
    var total = 0.0
    for row, j in rows:
      e[row] = relativeError(f[j], candidate.evaluate(z[j]))
      w[row] *= pow(abs(e[row]), gamma)
      total += w[row]
    if not (total > 0.0 and total < Inf): break
    for row in 0..<w.len: w[row] /= total

# Barycentric Remez

type Scaled = object
  ## mantissa * 2^exponent, for long products that would leave the double range
  mantissa: float64
  exponent: int

proc initScaled: Scaled = Scaled(mantissa: 1.0, exponent: 0)

proc multiply(s: var Scaled; v: float64) =
  let (m, e) = frexp(s.mantissa*v)
  s.mantissa = m
  s.exponent += e

proc toFloat(m: float64; e: int): float64 =
  result = m
  var r = e
  while r > 960:
    result *= pow(2.0, 960.0)
    r -= 960
  while r < -960:
    result *= pow(2.0, -960.0)
    r += 960
  result *= pow(2.0, float64(r))

proc sqrtValue(s: Scaled): float64 =
  var m = s.mantissa
  var e = s.exponent
  if e mod 2 != 0:
    m *= 2.0
    e -= 1
  toFloat(sqrt(m), e div 2)

proc sqrtHalf(s: Scaled): Scaled =
  ## sqrt(s/2), still scaled
  var m = 0.5*s.mantissa
  var e = s.exponent
  if e mod 2 != 0:
    m *= 2.0
    e -= 1
  Scaled(mantissa: sqrt(m), exponent: e div 2)

proc `*`(a, b: Scaled): float64 = toFloat(a.mantissa*b.mantissa, a.exponent + b.exponent)

proc levelledInterpolant*(
    x, fx: seq[float64]
  ): tuple[r: Barycentric; lambda: float64] =
  ## Type (n, n) rational r and levelled error lambda with
  ## (f(x_l) - r(x_l))/|f(x_l)| = (-1)^(l+1) lambda on 2n+2 references, pole
  ## free. Support points t_k = x_(2k+1); the thin QR factor Q1 of the scaled
  ## Cauchy matrix is explicit (arXiv:1705.10132, Corollary to its conditioning
  ## theorem), and lambda solves Q1^T S F Q1 y = lambda Q1^T |F| Q1 y.
  let count = x.len
  let n1 = count div 2
  var t = newSeq[float64](n1)
  for k in 0..<n1: t[k] = x[2*k + 1]
  # Products of difference ratios, with the binary exponent carried apart from
  # the mantissa: entries keep about n*eps relative accuracy (exp of summed
  # logarithms would lose eps times the size of the sum).
  var q1 = newMatrix(count, n1)
  for k in 0..<n1: q1[2*k + 1, k] = sqrt(0.5)
  for l in 0..<n1:
    let j = 2*l
    for k in 0..<n1:
      # Q1[j,k] = sign(x_j - t_k) P1 sqrt(P2/2), with
      # P1 = prod_{i != k} |x_j - t_i|/|t_k - t_i|,
      # P2 = prod_{i not in {j, 2k+1}} |t_k - x_i|/|x_j - x_i|.
      var p1 = initScaled()
      for i in 0..<n1:
        if i != k: p1.multiply(abs(x[j] - t[i])/abs(t[k] - t[i]))
      var p2 = initScaled()
      for i in 0..<count:
        if i != j and i != 2*k + 1: p2.multiply(abs(t[k] - x[i])/abs(x[j] - x[i]))
      let sgn = if x[j] > t[k]: 1.0 else: -1.0
      q1[j, k] = sgn*(p1*p2.sqrtHalf)
  var rdiag = newSeq[float64](n1)
  for k in 0..<n1:
    # R_k = sqrt(2) sqrt(prod_{i != k} |t_k - t_i| / prod_l |t_k - x_(2l)|)
    var p3 = initScaled()
    for i in 0..<n1:
      p3.multiply(1.0/abs(t[k] - x[2*i]))
      if i != k: p3.multiply(abs(t[k] - t[i]))
    rdiag[k] = sqrt(2.0)*p3.sqrtValue
  var a = newMatrix(n1, n1)
  var b = newMatrix(n1, n1)
  for p in 0..<n1:
    for q in 0..<n1:
      var sa, sb = 0.0
      for j in 0..<count:
        let qq = q1[j, p]*q1[j, q]
        if qq == 0.0: continue
        let s = if j mod 2 == 0: -1.0 else: 1.0
        sa += qq*s*fx[j]
        sb += qq*abs(fx[j])
      a[p, q] = sa
      b[p, q] = sb
  let eig = try: symmetricDefiniteEigen(a, b)
            except ValueError: fail("levelled-error pencil is not definite")
  var chosen = -1
  for i in 0..<n1:
    var beta = newSeq[float64](n1)
    for k in 0..<n1: beta[k] = eig.vectors[k, i]/rdiag[k]
    # q(x) = omega_t(x) D(x) must keep one sign on all references.
    var sgn = 0
    var ok = true
    for j in 0..<count:
      var qsign: float64
      if j mod 2 == 1:
        let k = j div 2
        qsign = beta[k]*(if (n1 - 1 - k) mod 2 == 0: 1.0 else: -1.0)
      else:
        var d = 0.0
        var flips = 0
        for k in 0..<n1:
          d += beta[k]/(x[j] - t[k])
          if x[j] < t[k]: inc flips
        qsign = if flips mod 2 == 0: d else: -d
      let s = if qsign > 0.0: 1 elif qsign < 0.0: -1 else: 0
      if s == 0 or (sgn != 0 and s != sgn):
        ok = false
        break
      sgn = s
    if ok and (chosen < 0 or abs(eig.values[i]) < abs(eig.values[chosen])):
      chosen = i
  if chosen < 0: fail("no pole-free levelled interpolant on this reference")
  let lambda = eig.values[chosen]
  var r = Barycentric(support: t, numerator: newSeq[float64](n1),
                      denominator: newSeq[float64](n1))
  for k in 0..<n1:
    let beta = eig.vectors[k, chosen]/rdiag[k]
    r.denominator[k] = beta
    r.numerator[k] = beta*(fx[2*k + 1] - lambda*abs(fx[2*k + 1]))
  (r, lambda)

proc goldenMaximum(g: proc(u: float64): float64; lo, hi: float64): tuple[u, value: float64] =
  const invPhi = 0.6180339887498949
  var a = lo
  var b = hi
  var c = b - invPhi*(b - a)
  var d = a + invPhi*(b - a)
  var gc = g(c)
  var gd = g(d)
  for _ in 0..<64:
    if b - a <= 4.0*epsilon(float64)*max(abs(a), abs(b)): break
    if gc > gd:
      b = d
      d = c
      gd = gc
      c = b - invPhi*(b - a)
      gc = g(c)
    else:
      a = c
      c = d
      gc = gd
      d = a + invPhi*(b - a)
      gd = g(d)
  if gc > gd: (c, gc) else: (d, gd)

type Evaluator = proc(x: float64): float64

proc findReferences(
    f: TargetFunction; eval, noise: Evaluator; a, b: float64;
    old: seq[float64]; count: int
  ): tuple[x, e: seq[float64]; maxError, noise: float64] =
  ## Local extrema of the relative error of `eval`, one per sign run, located
  ## on a grid that is logarithmic between consecutive old references and
  ## refined by golden-section search in log x. `noise` gives the relative
  ## rounding error of `eval`; the returned noise bounds the rounding error of
  ## the error values at the chosen extrema.
  const perInterval = 32
  var breaks = @[a]
  for xi in old:
    if xi > breaks[^1]: breaks.add xi
  if b > breaks[^1]: breaks.add b
  var grid: seq[float64]
  for i in 0..<breaks.len - 1:
    let lu = ln(breaks[i])
    let lv = ln(breaks[i+1])
    for k in 0..<perInterval: grid.add exp(lu + (lv - lu)*float64(k)/float64(perInterval))
  grid.add b
  grid[0] = a
  var e = newSeq[float64](grid.len)
  for i, xi in grid:
    e[i] = relativeError(f(xi), eval(xi))
    if not (abs(e[i]) < Inf): fail("non-finite error at x = " & $xi)
  var i = 0
  while i < grid.len:
    var best = i
    var j = i
    while j < grid.len and sameSign(e[j], e[i]):
      if abs(e[j]) > abs(e[best]): best = j
      inc j
    let s = if e[i] >= 0.0: 1.0 else: -1.0
    var xbest = grid[best]
    var ebest = e[best]
    let lo = ln(grid[max(best - 1, i)])
    let hi = ln(grid[min(best + 1, j - 1)])
    if hi > lo:
      let g = proc(u: float64): float64 =
        let xu = exp(u)
        s*relativeError(f(xu), eval(xu))
      let m = goldenMaximum(g, lo, hi)
      if m.value > abs(ebest):
        xbest = min(max(exp(m.u), a), b)
        ebest = s*m.value
    result.x.add xbest
    result.e.add ebest
    i = j
  for v in result.e: result.maxError = max(result.maxError, abs(v))
  trimAlternation(result.x, result.e, count)
  for xi in result.x:
    let ratio = abs(eval(xi)/f(xi))
    result.noise = max(result.noise, ratio*noise(xi) + 2.0*epsilon(float64))

proc remez(
    f: TargetFunction; a, b: float64; start: seq[float64];
    options: MinimaxOptions
  ): Approximation =
  ## Stops when maxError - levelledError is below spreadTolerance*maxError or
  ## below the rounding noise of the error values. If the spread stops
  ## improving for `stall` iterations at a level that is within 1e-3 of
  ## levelled, it returns the iterate with the smallest maxError; its two
  ## error bounds remain valid.
  const stall = 5
  let count = start.len
  var refs = start
  var best: Approximation
  best.maxError = Inf
  var sinceBest = 0
  for it in 1..options.maxRemezIterations:
    let fx = checkTarget(f, refs)
    let (r, lambda) = levelledInterpolant(refs, fx)
    let eval: Evaluator = proc(x: float64): float64 = r.evaluate(x)
    let noise: Evaluator = proc(x: float64): float64 = evaluationNoise(r, x)
    let next = findReferences(f, eval, noise, a, b, refs, count)
    if next.x.len < count:
      fail("error curve has fewer than " & $count & " alternation points")
    let spread = next.maxError - abs(lambda)
    let floor = max(4.0*next.noise, 32.0*epsilon(float64))
    if options.trace:
      stderr.writeLine "remez n=", count div 2 - 1, " it=", it, " levelled=", abs(lambda),
        " max=", next.maxError, " spread=", spread/next.maxError, " noise=", floor/next.maxError
    if next.maxError < best.maxError:
      best.barycentric = r
      best.references = refs
      best.levelledError = abs(lambda)
      best.maxError = next.maxError
      best.remezIterations = it
      sinceBest = 0
    else:
      inc sinceBest
    if spread <= max(options.spreadTolerance*next.maxError, floor):
      best.barycentric = r
      best.references = refs
      best.levelledError = abs(lambda)
      best.maxError = next.maxError
      best.remezIterations = it
      return best
    if sinceBest >= stall and best.maxError - best.levelledError <= 1e-3*best.maxError:
      return best
    refs = next.x
  if best.maxError - best.levelledError <= 1e-3*best.maxError: return best
  fail("Remez did not level the error within " & $options.maxRemezIterations &
       " iterations (spread " & $((best.maxError - best.levelledError)/best.maxError) & ")")

proc logChebyshevReferences(a, b: float64; count: int): seq[float64] =
  let la = ln(a)
  let lb = ln(b)
  result = newSeq[float64](count)
  for l in 0..<count:
    let c = cos(PI*(1.0 - float64(l)/float64(count - 1)))
    result[l] = exp(0.5*(la + lb) + 0.5*(lb - la)*c)
  result[0] = a
  result[^1] = b

proc stretchReferences(old: seq[float64]; count: int): seq[float64] =
  ## Reference guess for a higher degree: piecewise linear in normalized index,
  ## in log x.
  result = newSeq[float64](count)
  for l in 0..<count:
    let s = float64(l)/float64(count - 1)*float64(old.len - 1)
    let i = min(int(floor(s)), old.len - 2)
    let frac = s - float64(i)
    result[l] = exp((1.0 - frac)*ln(old[i]) + frac*ln(old[i + 1]))
  result[0] = old[0]
  result[^1] = old[^1]

# Partial fractions

proc denominatorSign(r: Barycentric; x: float64): float64 =
  ## Sign of the denominator polynomial q(x) = omega_t(x) D(x).
  var d = 0.0
  var flips = 0
  for k in 0..<r.support.len:
    d += r.denominator[k]/(x - r.support[k])
    if x < r.support[k]: inc flips
  if flips mod 2 == 1: d = -d
  if d > 0.0: 1.0 elif d < 0.0: -1.0 else: 0.0

proc partialFractions*(r: Barycentric; a, b: float64): PartialFractions =
  ## Poles are located as sign changes of the denominator polynomial, scanned
  ## in log |x| over 50 e-folds beyond [a, b] on both sides of zero and over
  ## [a, b] itself, then refined by bisection and Newton. All n poles must be
  ## found, real and outside [a, b]; otherwise this raises (it never returns
  ## an approximation with complex or missed poles).
  let n = r.support.len - 1
  var sumBeta, sumAlpha = 0.0
  for k in 0..n:
    sumBeta += r.denominator[k]
    sumAlpha += r.numerator[k]
  if sumBeta == 0.0: fail("denominator degree below n; no finite constant term")
  const step = 0.002
  const reach = 50.0
  var poles: seq[float64]
  proc scan(lo, hi, side: float64; inside: bool) =
    # x = side*exp(s) for s in [lo, hi]
    let steps = max(2, int(ceil((hi - lo)/step)))
    var sPrev = lo
    var qPrev = denominatorSign(r, side*exp(lo))
    for i in 1..steps:
      let s = lo + (hi - lo)*float64(i)/float64(steps)
      let q = denominatorSign(r, side*exp(s))
      if q != qPrev and q != 0.0 and qPrev != 0.0:
        if inside: fail("denominator changes sign inside [a, b]")
        var l = sPrev
        var h = s
        for _ in 0..<200:
          let mid = 0.5*(l + h)
          if mid == l or mid == h: break
          if denominatorSign(r, side*exp(mid)) == qPrev: l = mid else: h = mid
        var p = side*exp(0.5*(l + h))
        for _ in 0..<3:
          var d, dd = 0.0
          for k in 0..n:
            let u = 1.0/(p - r.support[k])
            d += r.denominator[k]*u
            dd -= r.denominator[k]*u*u
          let p1 = p - d/dd
          let lo = min(side*exp(l), side*exp(h))
          let hi = max(side*exp(l), side*exp(h))
          if p1 >= lo and p1 <= hi: p = p1
        poles.add p
      sPrev = s
      qPrev = q
  let la = ln(a)
  let lb = ln(b)
  scan(la - reach, lb + reach, -1.0, false)
  scan(la - reach, la, 1.0, false)
  scan(la, lb, 1.0, true)
  scan(lb, lb + reach, 1.0, false)
  if poles.len != n:
    fail("found " & $poles.len & " real poles, expected " & $n)
  poles.sort(order = SortOrder.Descending) # ascending shifts -p
  result.constant = sumAlpha/sumBeta
  for p in poles:
    var num, dd = 0.0
    for k in 0..n:
      let u = 1.0/(p - r.support[k])
      num += r.numerator[k]*u
      dd -= r.denominator[k]*u*u
    result.residues.add num/dd
    result.shifts.add -p

proc audit(f: TargetFunction; p: PartialFractions; a, b: float64; points: int;
           extra: seq[float64]): float64 =
  var x = logGrid(a, b, points)
  x.add extra
  for xi in x:
    let e = abs(relativeError(f(xi), p.evaluate(xi)))
    if not (e <= result): result = e

# Fitting partial fractions to the barycentric approximation

proc leastSquares(a: Matrix; rhs: seq[float64]): seq[float64] =
  ## min ||a x - rhs||_2 through Householder QR of [a | rhs].
  let m = a.rows
  let n = a.cols
  var aug = newMatrix(m, n + 1)
  for i in 0..<m:
    for j in 0..<n: aug[i, j] = a[i, j]
    aug[i, n] = rhs[i]
  let r = triangularFactor(aug)
  result = newSeq[float64](n)
  for i in countdown(n - 1, 0):
    var t = r[i, n]
    for j in i+1..<n: t -= r[i, j]*result[j]
    if r[i, i] == 0.0: fail("rank-deficient least-squares problem")
    result[i] = t/r[i, i]

proc refitResidues(x, target, weight: seq[float64]; shifts: seq[float64]): PartialFractions =
  ## Constant and residues for fixed shifts, by weighted linear least squares.
  let n = shifts.len
  var a = newMatrix(x.len, n + 1)
  var rhs = newSeq[float64](x.len)
  for j in 0..<x.len:
    a[j, 0] = weight[j]
    for k in 0..<n: a[j, 1 + k] = weight[j]/(x[j] + shifts[k])
    rhs[j] = weight[j]*target[j]
  let c = leastSquares(a, rhs)
  result.constant = c[0]
  result.shifts = shifts
  for k in 0..<n: result.residues.add c[1 + k]

proc fitFractions(x, target, weight: seq[float64]; start: PartialFractions): PartialFractions =
  ## Levenberg-Marquardt fit of c0, c_k and log s_k to target values in the
  ## weighted 2-norm. The QR-based damped step stays accurate along
  ## well-determined directions even when the parameters themselves are
  ## ill-conditioned, as they are for clustered poles.
  let n = start.shifts.len
  let np = 2*n + 1
  let m = x.len
  var theta = newSeq[float64](np)
  theta[0] = start.constant
  for k in 0..<n:
    theta[1 + k] = start.residues[k]
    theta[1 + n + k] = ln(start.shifts[k])
  proc residual(theta: seq[float64]): seq[float64] =
    result = newSeq[float64](m)
    for j in 0..<m:
      var v = theta[0]
      for k in 0..<n: v += theta[1 + k]/(x[j] + exp(theta[1 + n + k]))
      result[j] = weight[j]*(v - target[j])
  proc cost(r: seq[float64]): float64 =
    for v in r: result += v*v
  var rho = residual(theta)
  var c = cost(rho)
  var mu = 1e-3
  var quiet = 0
  for iteration in 0..<200:
    var jac = newMatrix(m + np, np)
    var colNorm = newSeq[float64](np)
    for j in 0..<m:
      jac[j, 0] = weight[j]
      for k in 0..<n:
        let shift = exp(theta[1 + n + k])
        let d = 1.0/(x[j] + shift)
        jac[j, 1 + k] = weight[j]*d
        jac[j, 1 + n + k] = -weight[j]*theta[1 + k]*shift*d*d
      for q in 0..<np: colNorm[q] += jac[j, q]*jac[j, q]
    var accepted = false
    for attempt in 0..<20:
      for q in 0..<np: jac[m + q, q] = sqrt(mu*colNorm[q])
      var rhs = newSeq[float64](m + np)
      for j in 0..<m: rhs[j] = -rho[j]
      let delta = try: leastSquares(jac, rhs) except MinimaxError: break
      var trial = theta
      for q in 0..<np: trial[q] += delta[q]
      let rhoTrial = residual(trial)
      let cTrial = cost(rhoTrial)
      if cTrial < c:
        quiet = if cTrial > c*(1.0 - 1e-6): quiet + 1 else: 0
        theta = trial
        rho = rhoTrial
        c = cTrial
        mu = max(mu/4.0, 1e-15)
        accepted = true
        break
      mu *= 8.0
    if not accepted or quiet >= 3: break
  result.constant = theta[0]
  var order = newSeq[int](n)
  for k in 0..<n: order[k] = k
  order.sort(proc(i, j: int): int = cmp(theta[1 + n + i], theta[1 + n + j]))
  for k in order:
    result.residues.add theta[1 + k]
    result.shifts.add exp(theta[1 + n + k])

# Remez in partial-fraction form

proc fractionNoise(p: PartialFractions; x: float64): float64 =
  ## Rounding-error estimate for the partial-fraction sum relative to its value.
  var v = p.constant
  var s = abs(p.constant)
  for k in 0..<p.residues.len:
    let t = p.residues[k]/(x + p.shifts[k])
    v += t
    s += abs(t)
  epsilon(float64)*(2.0 + sqrt(float64(p.residues.len + 1))*s/abs(v))

proc levelFractions(
    x, fx: seq[float64]; start: PartialFractions; lambda0: float64
  ): tuple[p: PartialFractions; lambda: float64] =
  ## Newton's method, with step halving, for c0, c_k, log s_k and lambda in
  ## (f(x_l) - r(x_l))/|f(x_l)| = (-1)^(l+1) lambda on the 2n+2 references,
  ## r(x) = c0 + sum_k c_k/(x + s_k). Stops when the residual no longer drops.
  let n = start.shifts.len
  let m = x.len
  if m != 2*n + 2: fail("reference count does not match the degree")
  var c0 = start.constant
  var c = start.residues
  var sigma = newSeq[float64](n)
  for k in 0..<n: sigma[k] = ln(start.shifts[k])
  var lambda = lambda0
  proc residual(c0: float64; c, sigma: seq[float64]; lambda: float64): seq[float64] =
    result = newSeq[float64](m)
    for l in 0..<m:
      var r = c0
      for k in 0..<n: r += c[k]/(x[l] + exp(sigma[k]))
      let sl = if l mod 2 == 1: 1.0 else: -1.0
      result[l] = (r - fx[l])/abs(fx[l]) + sl*lambda
  proc size(v: seq[float64]): float64 =
    for u in v: result = max(result, abs(u))
  var g = residual(c0, c, sigma, lambda)
  var gsize = size(g)
  for iteration in 0..<40:
    var jac = newMatrix(m, m)
    for l in 0..<m:
      let w = 1.0/abs(fx[l])
      jac[l, 0] = w
      for k in 0..<n:
        let shift = exp(sigma[k])
        let d = 1.0/(x[l] + shift)
        jac[l, 1 + k] = w*d
        jac[l, 1 + n + k] = -w*c[k]*shift*d*d
      jac[l, m - 1] = if l mod 2 == 1: 1.0 else: -1.0
    let delta = try: solveLinear(jac, g)
                except ValueError: fail("singular Newton system in the partial-fraction Remez step")
    var t = 1.0
    var accepted = false
    for halving in 0..<30:
      var cTrial = c
      var sigmaTrial = sigma
      for k in 0..<n:
        cTrial[k] -= t*delta[1 + k]
        sigmaTrial[k] -= t*delta[1 + n + k]
      let c0Trial = c0 - t*delta[0]
      let lambdaTrial = lambda - t*delta[m - 1]
      let gTrial = residual(c0Trial, cTrial, sigmaTrial, lambdaTrial)
      let sizeTrial = size(gTrial)
      if sizeTrial < gsize:
        c0 = c0Trial
        c = cTrial
        sigma = sigmaTrial
        lambda = lambdaTrial
        g = gTrial
        gsize = sizeTrial
        accepted = true
        break
      t *= 0.5
    if not accepted: break
  var order = newSeq[int](n)
  for k in 0..<n: order[k] = k
  order.sort(proc(i, j: int): int = cmp(sigma[i], sigma[j]))
  result.p.constant = c0
  for k in order:
    result.p.residues.add c[k]
    result.p.shifts.add exp(sigma[k])
  result.lambda = lambda

proc remezFractions(
    f: TargetFunction; a, b: float64; start: seq[float64];
    initial: PartialFractions; options: MinimaxOptions
  ): tuple[p: PartialFractions; references: seq[float64];
           levelled, maxError: float64; iterations: int] =
  ## Remez exchange carried out directly on the partial fractions, so the
  ## levelled error and the extremum search apply to the form that is used.
  ## Same stopping rules as the barycentric stage.
  const stall = 5
  let count = start.len
  var refs = start
  var p = initial
  result.maxError = Inf
  var sinceBest = 0
  for it in 1..options.maxRemezIterations:
    let fx = checkTarget(f, refs)
    var lambda0 = 0.0
    for l in 0..<count:
      let sl = if l mod 2 == 1: 1.0 else: -1.0
      lambda0 += sl*relativeError(fx[l], p.evaluate(refs[l]))
    lambda0 /= float64(count)
    let levelled = levelFractions(refs, fx, p, lambda0)
    p = levelled.p
    let pc = p
    let eval: Evaluator = proc(x: float64): float64 = pc.evaluate(x)
    let noise: Evaluator = proc(x: float64): float64 = fractionNoise(pc, x)
    let next = findReferences(f, eval, noise, a, b, refs, count)
    if next.x.len < count:
      fail("partial-fraction error has fewer than " & $count & " alternation points")
    let spread = next.maxError - abs(levelled.lambda)
    let floor = max(4.0*next.noise, 32.0*epsilon(float64))
    if options.trace:
      stderr.writeLine "fractions n=", count div 2 - 1, " it=", it, " levelled=", abs(levelled.lambda),
        " max=", next.maxError, " spread=", spread/next.maxError, " noise=", floor/next.maxError
    let improved = next.maxError < result.maxError
    let done = spread <= max(options.spreadTolerance*next.maxError, floor)
    if improved or done:
      result.p = pc
      result.references = refs
      result.levelled = abs(levelled.lambda)
      result.maxError = next.maxError
      result.iterations = it
      sinceBest = 0
    else:
      inc sinceBest
    if done: return
    if sinceBest >= stall and result.maxError - result.levelled <= 1e-3*result.maxError: return
    refs = next.x
  if result.maxError - result.levelled <= 1e-3*result.maxError: return
  fail("partial-fraction Remez did not level the error within " &
       $options.maxRemezIterations & " iterations")

proc finish(f: TargetFunction; approx: var Approximation; options: MinimaxOptions) =
  ## Barycentric to partial fractions: poles from the denominator's real
  ## roots; constant and residues refitted by least squares to the barycentric
  ## values; poles and residues then fitted jointly (Levenberg-Marquardt); a
  ## final Remez exchange on the partial fractions themselves is kept only if
  ## it lowers the audited error. Every candidate is judged by the same dense
  ## audit of the partial fractions as they are evaluated in use.
  let a = approx.lower
  let b = approx.upper
  approx.barycentricError = approx.maxError
  let fitPoints = max(2000, 100*(approx.degree + 1))
  var x = logGrid(a, b, fitPoints)
  for xi in approx.references: x.add xi
  var target = newSeq[float64](x.len)
  var weight = newSeq[float64](x.len)
  for j, xi in x:
    target[j] = approx.barycentric.evaluate(xi)
    weight[j] = 1.0/abs(f(xi))
  let refs = approx.references
  let degree = approx.degree
  var best = partialFractions(approx.barycentric, a, b)
  var bestAudit = audit(f, best, a, b, options.auditPoints, refs)
  proc consider(p: PartialFractions; name: string) =
    var ok = p.shifts.len == degree
    for s in p.shifts:
      if not (s > 0.0 and s < Inf): ok = false
    if not ok: return
    let e = audit(f, p, a, b, options.auditPoints, refs)
    if options.trace: stderr.writeLine "partial fractions, ", name, ": audit ", e
    if e < bestAudit:
      best = p
      bestAudit = e
  try: consider(refitResidues(x, target, weight, best.shifts), "residues refitted")
  except MinimaxError: discard
  try: consider(fitFractions(x, target, weight, best), "poles and residues fitted")
  except MinimaxError: discard
  approx.fractions = best
  approx.maxError = bestAudit
  try:
    let pf = remezFractions(f, a, b, approx.references, best, options)
    let e = audit(f, pf.p, a, b, options.auditPoints, pf.references)
    if options.trace: stderr.writeLine "partial fractions, Remez: audit ", e
    if e < bestAudit:
      approx.fractions = pf.p
      approx.references = pf.references
      approx.levelledError = pf.levelled
      approx.maxError = max(pf.maxError, e)
      approx.fractionIterations = pf.iterations
      bestAudit = e
  except MinimaxError as err:
    if options.trace: stderr.writeLine "partial-fraction Remez: ", err.msg
  approx.auditError = bestAudit
  for xi in logGrid(a, b, options.auditPoints):
    let ratio = abs(approx.fractions.evaluate(xi)/f(xi))
    approx.roundingFloor = max(approx.roundingFloor, ratio*fractionNoise(approx.fractions, xi))

proc continuation(
    f: TargetFunction; a, b: float64; fromDegree, toDegree: int;
    start: seq[float64]; options: MinimaxOptions
  ): Approximation =
  var refs = start
  for n in fromDegree..toDegree:
    if refs.len != 2*n + 2: refs = stretchReferences(refs, 2*n + 2)
    result = remez(f, a, b, refs, options)
    refs = result.references

proc barycentricMinimax*(
    f: TargetFunction; a, b: float64; degree: int;
    options = defaultOptions()
  ): Approximation =
  ## Best type (degree, degree) approximation in barycentric form only.
  ## Starts tried in order: AAA-Lawson, then degree continuation from type
  ## (1, 1); each followed by barycentric Remez.
  if not (a > 0.0 and b > a): fail("need 0 < a < b")
  if degree < 1: fail("degree must be at least 1")
  let count = 2*degree + 2
  var errors: seq[string]
  try:
    let samples = if options.samples > 0: options.samples else: max(2000, 80*(degree + 1))
    let z = logGrid(a, b, samples)
    let fz = checkTarget(f, z)
    let start = lawson(z, fz, aaa(z, fz, degree), options.lawsonSteps)
    var e = newSeq[float64](z.len)
    for j in 0..<z.len: e[j] = relativeError(fz[j], start.evaluate(z[j]))
    var alt = alternatingPoints(z, e)
    if alt.x.len >= count:
      trimAlternation(alt.x, alt.e, count)
      result = remez(f, a, b, alt.x, options)
      result.initialization = "AAA-Lawson"
    else:
      errors.add "AAA-Lawson: " & $alt.x.len & " alternation points, need " & $count
  except MinimaxError as err:
    errors.add "AAA-Lawson: " & err.msg
  if result.initialization.len == 0:
    if options.trace:
      for e in errors: stderr.writeLine e
    try:
      result = continuation(f, a, b, 1, degree, logChebyshevReferences(a, b, 4), options)
      result.initialization = "continuation"
    except MinimaxError as err:
      errors.add "continuation: " & err.msg
      var message = "no start succeeded for degree " & $degree
      for e in errors: message.add "\n  " & e
      fail(message)
  result.degree = degree
  result.lower = a
  result.upper = b

proc minimax*(
    f: TargetFunction; a, b: float64; degree: int;
    options = defaultOptions()
  ): Approximation =
  ## Best type (degree, degree) approximation of f on [a, b] in relative error,
  ## returned in partial fractions with a dense audit of their error.
  result = barycentricMinimax(f, a, b, degree, options)
  finish(f, result, options)

proc minimaxForTolerance*(
    f: TargetFunction; a, b: float64; tolerance: float64; maxDegree = 64;
    options = defaultOptions()
  ): Approximation =
  ## Lowest degree whose partial fractions meet `tolerance` in max relative
  ## error on the audit grid. Best errors per degree are estimated cheaply by
  ## barycentric Remez with degree continuation; the full solve runs once the
  ## estimate is within a factor 4 of the tolerance, or once the estimate
  ## itself stops working near the rounding floor.
  if not (a > 0.0 and b > a): fail("need 0 < a < b")
  var refs = logChebyshevReferences(a, b, 4)
  var estimating = true
  var levelReached = false
  var triesSinceLevel = 0
  var bestAudit = Inf
  var bestFloor = 0.0
  for n in 1..maxDegree:
    var estimate = 0.0
    if estimating:
      try:
        if refs.len != 2*n + 2: refs = stretchReferences(refs, 2*n + 2)
        let stage = remez(f, a, b, refs, options)
        refs = stage.references
        estimate = stage.levelledError
      except MinimaxError:
        estimating = false
    if not estimating or estimate <= 4.0*tolerance:
      try:
        result = minimax(f, a, b, n, options)
        if result.auditError <= tolerance: return
        if result.auditError < bestAudit:
          bestAudit = result.auditError
          bestFloor = result.roundingFloor
        if result.levelledError <= tolerance: levelReached = true
      except MinimaxError:
        discard
      if levelReached:
        # The best possible error meets the tolerance but the partial
        # fractions, evaluated in double precision, do not.
        inc triesSinceLevel
        if triesSinceLevel >= 3:
          fail("tolerance " & $tolerance & " is below the rounding floor of these " &
               "partial fractions in double precision: best audited error " &
               $bestAudit & ", estimated floor " & $bestFloor)
  fail("tolerance " & $tolerance & " not reached by degree " & $maxDegree)
