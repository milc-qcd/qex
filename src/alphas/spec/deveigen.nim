## Lowest eigenpairs of H = -D_eo D_oe (even sites) on GPUs: Chebyshev-filtered subspace iteration.
##
## H is Hermitian and positive; its eigenvalues lambda^2 are the squared moduli of the eigenvalues
## +-i lambda of the anti-Hermitian staggered D, and for an eigenvector v of H, the pair
## (v, 0), (0, D_oe v / lambda) spans a two-dimensional invariant subspace of D (see devlow.nim).
##
## Method (Chebyshev-filtered subspace iteration, Zhou and Saad): a block X of nb = nev + guard
## vectors is repeatedly
##   1. filtered, X <- p(H) X, with p the scaled Chebyshev polynomial of degree d that is small on
##      [a, b] (b >= the largest eigenvalue of H, a = the largest Ritz value of the block) and
##      large below a; every matrix-vector product runs on `batch` columns at once, so each link
##      read serves a batch of vectors;
##   2. orthonormalized (SVQB: X <- X Q L^-1/2 from the Gram matrix X^H X = Q L Q^H, twice);
##   3. rotated to the Ritz vectors of X^H H X (Rayleigh-Ritz).
## until the nev lowest Ritz pairs have residuals |H v - theta v| <= tol b. The degree of each pass is
## the one that would bring the worst unconverged residual to a tenth of the target in that pass (within
## [degree, maxDegree]): when the wanted eigenvalues lie close to the cut a relative to b - a, k
## passes of degree d amplify them only by cosh(d t)^k ~ exp(k (d t)^2 / 2), one pass of degree k d
## by cosh(k d t), so long single filters are far cheaper than many short ones. The Ritz values theta
## are the Rayleigh quotients v^H H v of the orthonormal Ritz vectors. Dense products are BLAS
## (zgemm) on the GPU, summed over ranks; the small Hermitian eigenproblems run in LAPACK on the
## GPU of rank 0 and are broadcast, so every rank rotates with the same matrix.
## The upper bound b comes from a short Lanczos run: its largest Ritz value plus that Ritz vector's
## residual norm, times a safety factor.

import qex
import std/[times, math, algorithm, strutils]
import devstag, devsolve

type
  EigenParams* = object
    nev*: int            ## wanted eigenpairs
    guard*: int          ## extra block vectors
    degree*: int         ## smallest Chebyshev degree
    maxDegree*: int      ## largest Chebyshev degree
    tol*: float64        ## |H v - theta v| <= tol * b
    maxIterations*: int
    seed*: uint64
    verbose*: int

  EigenStats* = object
    iterations*, matvecs*: int
    upper*: float64      ## the upper bound b used for H
    seconds*: float64

# ----------------------------------------------------------------------------- random vectors

template splitmix(z0: uint64): uint64 =
  (block:
    var z = z0 + 0x9E3779B97F4A7C15'u64
    z = (z xor (z shr 30)) * 0xBF58476D1CE4E5B9'u64
    z = (z xor (z shr 27)) * 0x94D049BB133111EB'u64
    z xor (z shr 31))

template siteRandom(h: int; g, p, origin, phys, seed, kind, v, voff, nb: untyped) =
  ## v[b] at the site of parity p, half index h: a function of the global site, the component, the
  ## slot b and the seed only (independent of the rank layout). kind 0: uniform in (-1, 1) per real
  ## component; kind 1: complex Z2 noise (+-1 +-i)/sqrt 2 per colour.
  var x {.noinit.}: array[4, int]
  discard siteCoords(g, h, p, x)
  var gi = 0'u64
  for mu in countdown(3, 0):
    gi = gi*uint64(phys[mu]) + uint64(origin[mu] + x[mu])
  for b in 0..<batch:
    if b < nb:
      for c in 0..<devNc:
        for q in 0..1:
          let key = seed[b] xor ((gi*uint64(nq) + uint64(2*c + q))*0xD1B54A32D192ED03'u64)
          let z = splitmix(key)
          let j = voff[b] + (c*g.Vh + h)*2 + q
          if kind == 0:
            v[j] = typeof(v[0])(float64(z shr 11)*(2.0/9007199254740992.0) - 1.0)
          else:
            v[j] = typeof(v[0])(if (z and 1'u64) == 0: 0.7071067811865476 else: -0.7071067811865476)

proc fillRandom*[T](ctx: EoContext; v: DevArray[T]; first, n, p: int; seed: uint64; kind: int) =
  ## Slots first ..< first + n of v (parity p) = random vectors (kind 0 uniform, 1 complex Z2), from
  ## seed and the slot number: the same numbers for every rank layout.
  let g = ctx.geom
  let origin = ctx.origin
  let phys = ctx.physGeom
  var k0 = 0
  while k0 < n:
    let nb = min(batch, n - k0)
    let voff = ctx.slots(first + k0, nb)
    var seed2: array[batch, uint64]
    for b in 0..<nb: seed2[b] = splitmix(seed + uint64(first + k0 + b)*0x632BE59BD9B4E019'u64)
    devFor(g.Vh, h):
      siteRandom(h, g, p, origin, phys, seed2, kind, v, voff, nb)
    k0 += nb

# ----------------------------------------------------------------------------- small dense helpers

proc gram(ctx: EoContext; a, b: DevArray[float64]; na, nb: int; dev: DevArray[float64]): seq[float64] =
  ## A^H B (na x nb, column-major, interleaved complex), summed over ranks.
  let n = ctx.vecLen div 2
  zgemm(true, false, na, nb, n, (1.0, 0.0), a.p, n, b.p, n, (0.0, 0.0), dev.p, na)
  result = newSeq[float64](2*na*nb)
  result.toHost(dev)
  ctx.comm.sumAll(result)

proc heev(ctx: EoContext; m: var seq[float64]; n: int; dev, w: DevArray[float64]): seq[float64] =
  ## Eigenvalues (returned, ascending) and eigenvectors (columns of m, in place) of the Hermitian
  ## n x n matrix m; computed on rank 0's GPU and broadcast.
  var vals = newSeq[float64](n)
  if ctx.comm.rank == 0:
    dev.toDevice(m)
    let info = zheevd(n, dev.p, n, w)
    if info != 0: qexError "zheevd failed: info " & $info
    m.toHost(dev)
    vals.toHost(w)
  ctx.comm.bcast(m)
  ctx.comm.bcast(vals)
  vals

proc rotate(ctx: EoContext; x, y: DevArray[float64]; nx, ny: int; q: seq[float64]; dev: DevArray[float64]) =
  ## Y[:, 0..<ny] = X[:, 0..<nx] Q with Q (nx x ny) given on the host.
  let n = ctx.vecLen div 2
  dev.toDevice(q)
  zgemm(false, false, n, ny, nx, (1.0, 0.0), x.p, n, dev.p, nx, (0.0, 0.0), y.p, n)

# ----------------------------------------------------------------------------- H on a block

type Work = object
  t: DevArray[float64]           ## odd, batch slots
  w: array[3, DevArray[float64]] ## even, batch slots each

proc applyH(op: DevStag[float64]; x: DevArray[float64]; xoff: array[batch, int]; nb: int;
            t: DevArray[float64]; y: DevArray[float64]; yoff: array[batch, int]) =
  ## y = H x = -D_eo D_oe x.
  let o = op.ctx.slots(0, batch)
  op.apply(1, 1.0, x, xoff, nb, t, o)
  op.apply(0, -1.0, t, o, nb, y, yoff)

proc blockH(op: DevStag[float64]; x, y: DevArray[float64]; n: int; wk: Work; mv: var int) =
  ## Y[:, k] = H X[:, k], k < n.
  let ctx = op.ctx
  var k0 = 0
  while k0 < n:
    let nb = min(batch, n - k0)
    let off = ctx.slots(k0, nb)
    op.applyH(x, off, nb, wk.t, y, off)
    mv += nb
    k0 += nb

proc filter(op: DevStag[float64]; x: DevArray[float64]; first, n, degree: int; a, b, lo: float64; wk: Work;
            mv: var int) =
  ## X[:, first ..< n] <- p(H) X: Chebyshev filter of the given degree damping [a, b], scaled to 1
  ## at lo < a.
  let ctx = op.ctx
  let e = (b - a)/2
  let c = (b + a)/2
  let o = ctx.slots(0, batch)
  var k0 = first
  while k0 < n:
    let nb = min(batch, n - k0)
    let xo = ctx.slots(k0, nb)
    var sigma = e/(lo - c)
    let sigma1 = sigma
    let tau = 2.0/sigma1
    # Y1 = (sigma/e) (H X - c X)   [H X = -D_eo D_oe X]
    op.apply(1, 1.0, x, xo, nb, wk.t, o)
    op.apply(0, -sigma/e, wk.t, o, nb, wk.w[0], o, x, xo, -sigma*c/e, DevArray[float64](), o, 0.0, 0)
    mv += nb
    # previous = X (in place in x), current = w0
    var prevIsX = true
    var prev = 2        # work slot holding the previous iterate when not X
    var cur = 0
    for i in 2..degree:
      let sigmaNew = 1.0/(tau - sigma)
      let nxt = 3 - cur - (if prevIsX: 2 else: prev) # the work buffer that is neither cur nor prev
      op.apply(1, 1.0, wk.w[cur], o, nb, wk.t, o)
      if prevIsX:
        op.apply(0, -2.0*sigmaNew/e, wk.t, o, nb, wk.w[nxt], o, wk.w[cur], o, -2.0*sigmaNew*c/e,
                 x, xo, -sigma*sigmaNew, 0)
      else:
        op.apply(0, -2.0*sigmaNew/e, wk.t, o, nb, wk.w[nxt], o, wk.w[cur], o, -2.0*sigmaNew*c/e,
                 wk.w[prev], o, -sigma*sigmaNew, 0)
      mv += nb
      prev = cur
      prevIsX = false
      cur = nxt
      sigma = sigmaNew
    # X chunk = result
    for bb in 0..<nb:
      copyD2D(x, xo[bb], wk.w[cur], o[bb], ctx.vecLen)
    k0 += nb

proc svqb(ctx: EoContext; x, tmp: DevArray[float64]; n: int; dev, w: DevArray[float64]) =
  ## Orthonormalize the n columns of X (in place; tmp: n columns of workspace).
  var g = ctx.gram(x, x, n, n, dev)
  var d = newSeq[float64](n)
  for i in 0..<n: d[i] = 1.0/sqrt(max(g[2*(i*n + i)], 1e-300))
  for j in 0..<n:
    for i in 0..<n:
      g[2*(j*n + i)] *= d[i]*d[j]
      g[2*(j*n + i) + 1] *= d[i]*d[j]
  let lam = ctx.heev(g, n, dev, w)
  let floor = 1e-14*max(lam[^1], 1e-300)
  # Q' = D Q L^-1/2
  for j in 0..<n:
    let s = 1.0/sqrt(max(lam[j], floor))
    for i in 0..<n:
      g[2*(j*n + i)] *= d[i]*s
      g[2*(j*n + i) + 1] *= d[i]*s
  ctx.rotate(x, tmp, n, n, g, dev)
  copyD2D(x, 0, tmp, 0, n*ctx.vecLen)

proc lanczosUpper(op: DevStag[float64]; steps: int; seed: uint64; wk: Work; mv: var int): float64 =
  ## Upper bound on the spectrum of H from `steps` Lanczos steps (no reorthogonalization): the
  ## largest Ritz value plus the residual norm |beta_m s_m| of its Ritz vector.
  let ctx = op.ctx
  let o1 = ctx.slots(0, 1)
  let v = wk.w[0]
  let vprev = wk.w[1]
  let wv = wk.w[2]
  ctx.fillRandom(v, 0, 1, 0, seed, 0)
  let n0 = ctx.norms(1, v, o1)[0]
  ctx.scale(1, v, o1, v, o1, 1.0/sqrt(n0))
  vprev.zero
  var alpha, beta: seq[float64]
  var bprev = 0.0
  for j in 0..<steps:
    op.applyH(v, o1, 1, wk.t, wv, o1)
    inc mv
    let a = ctx.dots(1, v, o1, wv, o1)[0]
    alpha.add a
    discard ctx.combine(1, wv, o1, wv, o1, 1.0, v, o1, -a)
    let b = sqrt(ctx.combine(1, wv, o1, wv, o1, 1.0, vprev, o1, -bprev, norm = true)[0])
    beta.add b
    copyD2D(vprev, 0, v, 0, ctx.vecLen)
    ctx.scale(1, v, o1, wv, o1, 1.0/b)
    bprev = b
  let m = alpha.len
  var tm = newSeq[float64](2*m*m)
  for i in 0..<m:
    tm[2*(i*m + i)] = alpha[i]
    if i + 1 < m:
      tm[2*(i*m + i + 1)] = beta[i]
      tm[2*((i + 1)*m + i)] = beta[i]
  var dev = newDevArray[float64](2*m*m)
  var w = newDevArray[float64](m)
  let vals = ctx.heev(tm, m, dev, w)
  dev.free
  w.free
  let last = tm[2*((m - 1)*m + m - 1)]       # last component of the top Ritz vector
  let lastIm = tm[2*((m - 1)*m + m - 1) + 1]
  vals[^1] + beta[^1]*sqrt(last*last + lastIm*lastIm)

# ----------------------------------------------------------------------------- driver

proc lowModes*(op: DevStag[float64]; ep: EigenParams; stats: var EigenStats): LowModes =
  ## The ep.nev lowest eigenpairs of H = -D_eo D_oe.
  let t0 = epochTime()
  let ctx = op.ctx
  let nev = ep.nev
  let n = nev + ep.guard
  var wk: Work
  wk.t = newVecs[float64](ctx, batch)
  for i in 0..2: wk.w[i] = newVecs[float64](ctx, batch)
  var x = newVecs[float64](ctx, n)
  var y = newVecs[float64](ctx, n)
  var dev = newDevArray[float64](2*n*n)
  var w = newDevArray[float64](n)
  var mv = 0
  let upper = 1.05*lanczosUpper(op, 40, ep.seed xor 0x5DEECE66D'u64, wk, mv)
  stats.upper = upper
  ctx.fillRandom(x, 0, n, 0, ep.seed, 0)
  ctx.svqb(x, y, n, dev, w)
  # initial Ritz values from the random block
  op.blockH(x, y, n, wk, mv)
  var g = ctx.gram(x, y, n, n, dev)
  var theta = ctx.heev(g, n, dev, w)
  ctx.rotate(x, y, n, n, g, dev)
  copyD2D(x, 0, y, 0, n*ctx.vecLen)
  var res = newSeq[float64](nev)
  for k in 0..<nev: res[k] = upper
  var degree = ep.degree
  var it = 0
  while it < ep.maxIterations:
    inc it
    let a = theta[^1]
    let lo = theta[0]
    # skip the leading converged pairs; the degree that would reduce the worst remaining residual
    # to a tenth of the target in one pass (a Ritz pair's residual shrinks by about 1/|T_d(x)| per
    # filter, x its image in the filter's variable; aiming at the target itself stalls just above
    # it), within [ep.degree, ep.maxDegree]
    var first = 0
    while first < nev and res[first] <= ep.tol*upper: inc first
    first = (first div batch)*batch
    let e = (upper - a)/2
    let c = (upper + a)/2
    var need = ep.degree.float
    for k in first..<nev:
      if res[k] > ep.tol*upper:
        let xk = abs((theta[k] - c)/e)
        if xk > 1.0:
          need = max(need, ln(10.0*res[k]/(ep.tol*upper))/arccosh(xk))
    degree = min(ep.maxDegree, max(ep.degree, int(ceil(need))))
    op.filter(x, first, n, degree, a, upper, lo, wk, mv)
    ctx.svqb(x, y, n, dev, w)
    ctx.svqb(x, y, n, dev, w)
    op.blockH(x, y, n, wk, mv)
    g = ctx.gram(x, y, n, n, dev)
    for j in 0..<n:            # Hermitian part
      for i in 0..<j:
        let re = 0.5*(g[2*(j*n + i)] + g[2*(i*n + j)])
        let im = 0.5*(g[2*(j*n + i) + 1] - g[2*(i*n + j) + 1])
        g[2*(j*n + i)] = re
        g[2*(j*n + i) + 1] = im
        g[2*(i*n + j)] = re
        g[2*(i*n + j) + 1] = -im
      g[2*(j*n + j) + 1] = 0.0
    theta = ctx.heev(g, n, dev, w)
    ctx.rotate(x, y, n, n, g, dev)        # Y = X Q (Ritz vectors)
    copyD2D(x, 0, y, 0, n*ctx.vecLen)
    # residuals of the wanted pairs: |H v - theta v|
    op.blockH(x, y, nev, wk, mv)
    var k0 = 0
    while k0 < nev:
      let nb = min(batch, nev - k0)
      let off = ctx.slots(k0, nb)
      let o = ctx.slots(0, batch)
      # w0 = H v - theta v (per slot), |w0|^2
      for bb in 0..<nb:
        let ob = ctx.slots(k0 + bb, 1)
        let o0 = ctx.slots(0, 1)
        res[k0 + bb] = sqrt(ctx.combine(1, wk.w[0], o0, y, ob, 1.0, x, ob, -theta[k0 + bb], norm = true)[0])
      discard off
      discard o
      k0 += nb
    var worst = 0.0
    var nconv = 0
    for k in 0..<nev:
      worst = max(worst, res[k])
      if res[k] <= ep.tol*upper: inc nconv
    if ep.verbose > 0:
      echo "EIGEN iteration ", it, ": ", nconv, "/", nev, " converged, worst residual ",
        (worst/upper).formatFloat(ffScientific, 2), " (relative to ", upper.formatFloat(ffDecimal, 4), "), theta ",
        theta[0].formatFloat(ffScientific, 4), " .. ", theta[nev - 1].formatFloat(ffScientific, 4),
        ", cut ", theta[^1].formatFloat(ffScientific, 4), ", degree ", degree, " from column ", first, ", ",
        mv, " matvecs"
    if nconv == nev: break
  if it >= ep.maxIterations:
    echo "WARNING: eigensolver stopped after ", it, " iterations"
  result = LowModes(nev: nev, lambda2: theta[0..<nev], residual: res)
  # keep the first nev columns
  result.vec = newDevArray[float64](nev*ctx.vecLen)
  copyD2D(result.vec, 0, x, 0, nev*ctx.vecLen)
  x.free
  y.free
  dev.free
  w.free
  wk.t.free
  for i in 0..2: wk.w[i].free
  stats.iterations = it
  stats.matvecs = mv
  stats.seconds = epochTime() - t0
