## Batched conjugate-gradient solves of the staggered equation (m + D) x = b on GPUs.
##
## Even-odd reduction: with A = m^2 - D_eo D_oe on the even sites (Hermitian, positive),
##   x_e = A^-1 (m b_e - D_eo b_o),   x_o = (b_o - D_oe x_e) / m,
## and the residual of the full system is r_e = (m b_e - D_eo b_o - A x_e) / m, r_o = 0, so
## |b - (m + D) x| = |r_A| / m: the solver stops on |r_A| <= tol m |b|, i.e. on the relative residual
## of the full system, and reports the true FP64 relative residual of every solution.
##
## Up to `batch` right-hand sides go through each kernel together (each link read serves all of
## them); each right-hand side has its own CG coefficients and stops on its own residual.
##
## Precision. Every solve runs CG in float32 with reliable updates (Sleijpen and van der Vorst):
## the float32 iterate is folded into the float64 solution, and the float32 residual replaced by
## the true float64 residual, whenever the float32 residual has fallen by `delta` since the last
## update and at the end, so the result meets its tolerance in float64. Sloppy and exact solves
## differ only in the tolerance (the sloppy ones of all-mode averaging have their bias removed by the
## exact ones on a subset of the sources). The updates matter for the sloppy solves too: the stopping
## rule |r_A| <= tol m |b| asks for |r_A| / |b| = 1e-7 at tol = 1e-4 and m = 0.001, below what a float32
## residual tracks, and the recursive float32 residual alone then drifts far from the true one.
##
## Deflation. Given the lowest eigenpairs (v_k, lambda_k^2) of H = -D_eo D_oe (deveigen.nim), the
## initial guess is x_e0 = sum_k v_k (v_k^H rhs) / (m^2 + lambda_k^2): exact on the eigenspace, so
## CG only resolves the rest of the spectrum.

import qex
import std/[times, math]
import devstag

type
  LowModes* = ref object
    ## Lowest eigenpairs of H = -D_eo D_oe: vectors as float64 BLAS columns (even sites).
    nev*: int
    vec*: DevArray[float64]      ## [k][colour][h] complex
    lambda2*: seq[float64]       ## eigenvalues lambda_k^2 of H, ascending
    residual*: seq[float64]      ## |H v_k - lambda_k^2 v_k|

  SolveStats* = object
    iterations*: seq[int]        ## CG iterations per right-hand side (all precisions)
    relres*: seq[float64]        ## true FP64 |b - (m + D) x| / |b| per right-hand side
    reliable*: int               ## reliable updates (solveExact)
    seconds*: float

  Solver* = ref object
    ## Workspace for batched solves: float64 and float32 operators share the context.
    ctx*: EoContext
    op64*: DevStag[float64]
    op32*: DevStag[float32]
    mass*: float64
    lm*: LowModes
    # float64 even-site work vectors (batch slots each) and an odd one
    rhs, xh, rh, ah: DevArray[float64]
    th: DevArray[float64]
    # float32
    xl, rl, pl, al: DevArray[float32]
    tl: DevArray[float32]
    coef: DevArray[float64]      ## deflation coefficients, nev x batch complex
    delta*: float64              ## reliable update threshold (residual reduction)
    maxIterations*: int
    verbose*: int

# ----------------------------------------------------------------------------- BLAS-1 kernels

template siteAxpyNorm(h: int; Vh, nb, x, xoff, p, poff, r, roff, ap, apoff, alpha, red: untyped) =
  ## x[b] += alpha[b] p[b]; r[b] -= alpha[b] ap[b]; red[b][h] = |r[b]|^2 at h.
  for b in 0..<batch:
    if b < nb:
      var s = 0.0
      let a = alpha[b]
      for c in 0..<devNc:
        for q in 0..1:
          let j = (c*Vh + h)*2 + q
          x[xoff[b] + j] = x[xoff[b] + j] + a*p[poff[b] + j]
          let rn = r[roff[b] + j] - a*ap[apoff[b] + j]
          r[roff[b] + j] = rn
          s += float64(rn)*float64(rn)
      red[b*Vh + h] = s

template siteXpay(h: int; Vh, nb, r, roff, p, poff, beta: untyped) =
  ## p[b] = r[b] + beta[b] p[b] at h.
  for b in 0..<batch:
    if b < nb:
      let be = beta[b]
      for c in 0..<devNc:
        for q in 0..1:
          let j = (c*Vh + h)*2 + q
          p[poff[b] + j] = r[roff[b] + j] + be*p[poff[b] + j]

template siteConvert(h: int; Vh, nb, dst, doff, src, soff, zsrc: untyped) =
  ## dst[b] = src[b] (precision conversion); zsrc: src[b] = 0 afterwards.
  for b in 0..<batch:
    if b < nb:
      for c in 0..<devNc:
        for q in 0..1:
          let j = (c*Vh + h)*2 + q
          dst[doff[b] + j] = typeof(dst[0])(src[soff[b] + j])
          if zsrc: src[soff[b] + j] = typeof(src[0])(0)

template siteAddConvert(h: int; Vh, nb, dst, doff, src, soff: untyped) =
  ## dst[b] += src[b]; src[b] = 0 (fold a float32 iterate into a float64 solution).
  for b in 0..<batch:
    if b < nb:
      for c in 0..<devNc:
        for q in 0..1:
          let j = (c*Vh + h)*2 + q
          dst[doff[b] + j] = dst[doff[b] + j] + typeof(dst[0])(src[soff[b] + j])
          src[soff[b] + j] = typeof(src[0])(0)

template siteNorm(h: int; Vh, nb, x, xoff, red: untyped) =
  for b in 0..<batch:
    if b < nb:
      var s = 0.0
      for c in 0..<devNc:
        for q in 0..1:
          let v = float64(x[xoff[b] + (c*Vh + h)*2 + q])
          s += v*v
      red[b*Vh + h] = s

template siteCombine(h: int; Vh, nb, outv, ooff, y1, y1off, c1, y2, y2off, c2, red, dot: untyped) =
  ## out[b] = c1 y1[b] + c2 y2[b] (c2 = 0: y2 not read); dot = 2: red[b][h] = |out[b]|^2.
  for b in 0..<batch:
    if b < nb:
      var d = 0.0
      for c in 0..<devNc:
        for q in 0..1:
          let j = (c*Vh + h)*2 + q
          var o = c1*y1[y1off[b] + j]
          if c2 != typeof(c1)(0): o += c2*y2[y2off[b] + j]
          outv[ooff[b] + j] = o
          if dot == 2: d += float64(o)*float64(o)
      if dot != 0: red[b*Vh + h] = d

template siteDot(h: int; Vh, nb, x, xoff, y, yoff, red: untyped) =
  ## red[2b][h], red[2b+1][h] = Re, Im <x[b], y[b]> at h (2 nb <= 2 batch slots: see dots).
  for b in 0..<batch:
    if b < nb:
      var re, im = 0.0
      for c in 0..<devNc:
        let j = (c*Vh + h)*2
        let xr = float64(x[xoff[b] + j])
        let xi = float64(x[xoff[b] + j + 1])
        let yr = float64(y[yoff[b] + j])
        let yi = float64(y[yoff[b] + j + 1])
        re += xr*yr + xi*yi
        im += xr*yi - xi*yr
      red[(2*b)*Vh + h] = re
      red[(2*b + 1)*Vh + h] = im

proc combine*[T](ctx: EoContext; nb: int; outv: DevArray[T]; ooff: array[batch, int]; y1: DevArray[T];
                 y1off: array[batch, int]; c1: T; y2: DevArray[T]; y2off: array[batch, int]; c2: T;
                 norm = false): seq[float64] =
  ## out[b] = c1 y1[b] + c2 y2[b]; with norm, returns |out[b]|^2 over all ranks. out may be y1.
  let Vh = ctx.geom.Vh
  let red = ctx.red
  let dot = if norm: 2 else: 0
  devFor(Vh, h):
    siteCombine(h, Vh, nb, outv, ooff, y1, y1off, c1, y2, y2off, c2, red, dot)
  if norm: result = ctx.reduceSlots(nb)

proc scale*[T](ctx: EoContext; nb: int; outv: DevArray[T]; ooff: array[batch, int]; y1: DevArray[T];
               y1off: array[batch, int]; c1: T) =
  ## out[b] = c1 y1[b].
  discard ctx.combine(nb, outv, ooff, y1, y1off, c1, y1, y1off, T(0))

proc dots*[T](ctx: EoContext; nb: int; x: DevArray[T]; xoff: array[batch, int]; y: DevArray[T];
              yoff: array[batch, int]): seq[float64] =
  ## <x[b], y[b]> over all ranks as (re, im) pairs, b < nb.
  if 2*nb > batch:
    result = ctx.dots(batch div 2, x, xoff, y, yoff)
    var xo2, yo2: array[batch, int]
    for b in batch div 2 ..< nb:
      xo2[b - batch div 2] = xoff[b]
      yo2[b - batch div 2] = yoff[b]
    result.add ctx.dots(nb - batch div 2, x, xo2, y, yo2)
    return
  let Vh = ctx.geom.Vh
  let red = ctx.red
  devFor(Vh, h):
    siteDot(h, Vh, nb, x, xoff, y, yoff, red)
  result = ctx.reduceSlots(2*nb)

proc axpyNorm[T](ctx: EoContext; nb: int; x: DevArray[T]; xoff: array[batch, int]; p: DevArray[T];
                 poff: array[batch, int]; r: DevArray[T]; roff: array[batch, int]; ap: DevArray[T];
                 apoff: array[batch, int]; alpha: array[batch, T]): seq[float64] =
  let Vh = ctx.geom.Vh
  let red = ctx.red
  devFor(Vh, h):
    siteAxpyNorm(h, Vh, nb, x, xoff, p, poff, r, roff, ap, apoff, alpha, red)
  ctx.reduceSlots(nb)

proc xpay[T](ctx: EoContext; nb: int; r: DevArray[T]; roff: array[batch, int]; p: DevArray[T];
             poff: array[batch, int]; beta: array[batch, T]) =
  let Vh = ctx.geom.Vh
  devFor(Vh, h):
    siteXpay(h, Vh, nb, r, roff, p, poff, beta)

proc convert*[S, T](ctx: EoContext; nb: int; dst: DevArray[S]; doff: array[batch, int]; src: DevArray[T];
                    soff: array[batch, int]; zeroSource = false) =
  ## dst[b] = src[b] for b < nb (any precisions).
  let Vh = ctx.geom.Vh
  let zsrc = zeroSource
  devFor(Vh, h):
    siteConvert(h, Vh, nb, dst, doff, src, soff, zsrc)

proc addConvert[S, T](ctx: EoContext; nb: int; dst: DevArray[S]; doff: array[batch, int]; src: DevArray[T];
                      soff: array[batch, int]) =
  let Vh = ctx.geom.Vh
  devFor(Vh, h):
    siteAddConvert(h, Vh, nb, dst, doff, src, soff)

proc norms*[T](ctx: EoContext; nb: int; x: DevArray[T]; xoff: array[batch, int]): seq[float64] =
  ## |x[b]|^2 over all ranks.
  let Vh = ctx.geom.Vh
  let red = ctx.red
  devFor(Vh, h):
    siteNorm(h, Vh, nb, x, xoff, red)
  ctx.reduceSlots(nb)

# ----------------------------------------------------------------------------- setup

proc newSolver*(ctx: EoContext; op64: DevStag[float64]; op32: DevStag[float32]; mass: float64): Solver =
  result = Solver(ctx: ctx, op64: op64, op32: op32, mass: mass, delta: 0.1, maxIterations: 100000)
  result.rhs = newVecs[float64](ctx, batch)
  result.xh = newVecs[float64](ctx, batch)
  result.rh = newVecs[float64](ctx, batch)
  result.ah = newVecs[float64](ctx, batch)
  result.th = newVecs[float64](ctx, batch)
  result.xl = newVecs[float32](ctx, batch)
  result.rl = newVecs[float32](ctx, batch)
  result.pl = newVecs[float32](ctx, batch)
  result.al = newVecs[float32](ctx, batch)
  result.tl = newVecs[float32](ctx, batch)

proc free*(s: Solver) =
  s.rhs.free
  s.xh.free
  s.rh.free
  s.ah.free
  s.th.free
  s.xl.free
  s.rl.free
  s.pl.free
  s.al.free
  s.tl.free
  s.coef.free

proc slotOffsets(ctx: EoContext): array[batch, int] = ctx.slots(0, batch)

# ----------------------------------------------------------------------------- operators

proc residualA(s: Solver; nb: int): seq[float64] =
  ## rh = rhs - A xh (float64), returns |rh|^2.
  let o = s.ctx.slotOffsets
  let m2 = s.mass*s.mass
  s.op64.apply(1, 1.0, s.xh, o, nb, s.th, o)                                # th = D_oe xh
  s.op64.apply(0, 1.0, s.th, o, nb, s.rh, o, s.xh, o, -m2, s.rhs, o, 1.0, 2)  # rh = D_eo th - m^2 xh + rhs
  s.ctx.reduceSlots(nb)

proc applyA32(s: Solver; nb: int): seq[float64] =
  ## al = A pl (float32), returns Re<pl, al>.
  let o = s.ctx.slotOffsets
  let m2 = float32(s.mass*s.mass)
  s.op32.apply(1, 1'f32, s.pl, o, nb, s.tl, o)
  s.op32.apply(0, -1'f32, s.tl, o, nb, s.al, o, s.pl, o, m2, DevArray[float32](), o, 0'f32, 1)
  s.ctx.reduceSlots(nb)

# ----------------------------------------------------------------------------- deflation

proc deflate*(s: Solver; nb: int) =
  ## xh = sum_k v_k (v_k^H rhs) / (m^2 + lambda_k^2) for the batch (zero without low modes).
  let ctx = s.ctx
  let n = ctx.vecLen div 2          # complex numbers per vector
  s.xh.zero(0, nb*ctx.vecLen)
  if s.lm == nil or s.lm.nev == 0: return
  let nev = s.lm.nev
  if s.coef.n < 2*nev*batch:
    s.coef.free
    s.coef = newDevArray[float64](2*nev*batch)
  # C = V^H B (nev x nb), summed over ranks
  zgemm(true, false, nev, nb, n, (1.0, 0.0), s.lm.vec.p, n, s.rhs.p, n, (0.0, 0.0), s.coef.p, nev)
  var c = newSeq[float64](2*nev*nb)
  c.toHost(s.coef)
  ctx.comm.sumAll(c)
  let m2 = s.mass*s.mass
  for b in 0..<nb:
    for k in 0..<nev:
      let w = 1.0/(m2 + s.lm.lambda2[k])
      c[2*(b*nev + k)] *= w
      c[2*(b*nev + k) + 1] *= w
  s.coef.toDevice(c)
  zgemm(false, false, n, nb, nev, (1.0, 0.0), s.lm.vec.p, n, s.coef.p, nev, (0.0, 0.0), s.xh.p, n)

# ----------------------------------------------------------------------------- even-site solves

proc cg32(s: Solver; nb: int; r2stop: seq[float64]; stats: var SolveStats) =
  ## float32 CG on A from xh (rh, rhs set), with reliable updates into xh.
  let ctx = s.ctx
  let o = ctx.slotOffsets
  var rr = s.residualA(nb)
  var rrMax = rr
  ctx.convert(nb, s.rl, o, s.rh, o)
  ctx.convert(nb, s.pl, o, s.rh, o)
  s.xl.zero(0, nb*ctx.vecLen)
  var done = newSeq[bool](nb)
  for b in 0..<nb: done[b] = rr[b] <= r2stop[b]
  var it = 0
  while it < s.maxIterations:
    var all = true
    for b in 0..<nb: all = all and done[b]
    if all: break
    inc it
    let rrPrev = rr
    let pap = s.applyA32(nb)
    var alpha: array[batch, float32]
    for b in 0..<nb:
      if not done[b] and pap[b] > 0: alpha[b] = float32(rr[b]/pap[b])
    let rrNew = ctx.axpyNorm(nb, s.xl, o, s.pl, o, s.rl, o, s.al, o, alpha)
    for b in 0..<nb:
      if not done[b]: inc stats.iterations[b]
    var update = false
    var conv = newSeq[bool](nb)
    for b in 0..<nb:
      conv[b] = rrNew[b] <= r2stop[b]
      if not done[b] and (conv[b] or rrNew[b] < s.delta*s.delta*rrMax[b]): update = true
    if update:
      # fold the float32 iterate into the float64 solution, replace the residual by the true one
      ctx.addConvert(nb, s.xh, o, s.xl, o)
      rr = s.residualA(nb)
      ctx.convert(nb, s.rl, o, s.rh, o)
      inc stats.reliable
      for b in 0..<nb:
        rrMax[b] = rr[b]
        if not done[b] and rr[b] <= r2stop[b]: done[b] = true
      if s.verbose > 1:
        echo "  reliable update at ", it, ": |r|^2 = ", rr
      var beta: array[batch, float32]
      for b in 0..<nb:
        if not done[b]: beta[b] = float32(rr[b]/rrPrev[b])
      ctx.xpay(nb, s.rl, o, s.pl, o, beta)
    else:
      var beta: array[batch, float32]
      for b in 0..<nb:
        if not done[b]: beta[b] = float32(rrNew[b]/rrPrev[b])
        rr[b] = rrNew[b]
      ctx.xpay(nb, s.rl, o, s.pl, o, beta)
  var unfinished = false
  for b in 0..<nb:
    if not done[b]:
      unfinished = true
      echo "WARNING: CG reached ", s.maxIterations, " iterations without converging (rhs ", b, ")"
  if unfinished:
    # stopped by the iteration limit: keep the float32 progress since the last update
    ctx.addConvert(nb, s.xh, o, s.xl, o)

# ----------------------------------------------------------------------------- full solves

proc solve*(s: Solver; nb: int; be, bo, xe, xo: DevArray[float64]; boff, xoff: array[batch, int];
            tol: float64; guess = false): SolveStats =
  ## (m + D) x = b for the nb sources at boff of (be, bo), solutions to xoff of (xe, xo), to the
  ## relative residual tol (float32 CG with float64 reliable updates, tol met in float64). The
  ## initial guess is the even part of the given x with guess,
  ## otherwise the deflated one (zero without low modes).
  let t0 = epochTime()
  let ctx = s.ctx
  let o = ctx.slotOffsets
  let m = s.mass
  result.iterations = newSeq[int](nb)
  result.relres = newSeq[float64](nb)
  # rhs = m b_e - D_eo b_o
  s.op64.apply(0, -1.0, bo, boff, nb, s.rhs, o, be, boff, m, DevArray[float64](), o, 0.0, 0)
  let b2e = ctx.norms(nb, be, boff)
  let b2o = ctx.norms(nb, bo, boff)
  var r2stop = newSeq[float64](nb)
  for b in 0..<nb: r2stop[b] = tol*tol*m*m*(b2e[b] + b2o[b])
  if guess: ctx.convert(nb, s.xh, o, xe, xoff)
  else: s.deflate(nb)
  s.cg32(nb, r2stop, result)
  # x_e, x_o = (b_o - D_oe x_e) / m
  ctx.convert(nb, xe, xoff, s.xh, o)
  s.op64.apply(1, -1.0/m, s.xh, o, nb, xo, xoff, bo, boff, 1.0/m, DevArray[float64](), o, 0.0, 0)
  # true residual: r_e = b_e - m x_e - D_eo x_o (r_o = b_o - m x_o - D_oe x_e vanishes by construction)
  s.op64.apply(0, -1.0, xo, xoff, nb, s.rh, o, xe, xoff, -m, be, boff, 1.0, 2)
  let r2e = ctx.reduceSlots(nb)
  s.op64.apply(1, -1.0, xe, xoff, nb, s.th, o, xo, xoff, -m, bo, boff, 1.0, 2)
  let r2o = ctx.reduceSlots(nb)
  for b in 0..<nb:
    result.relres[b] = sqrt((r2e[b] + r2o[b])/(b2e[b] + b2o[b]))
  result.seconds = epochTime() - t0
