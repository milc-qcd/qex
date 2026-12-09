## GPU spectrum checks against QEX on a random gauge field (links near the identity by default; HISQ
## links, staggered phases, antiperiodic time):
##   operator      D_eo, D_oe in float64 and float32 against QEX stagD
##   solver        exact and sloppy solves (true residuals) against QEX's solve
##   eigensolver   residuals, orthonormality, the eigen equation with QEX's D; deflated solves
##   contractions  corner-wall propagators: the 20 mesons against the CPU alphasspec code; wall
##                 sinks, baryons and Goldstone momentum projections against direct CPU sums;
##                 low-mode propagators against the projection of the exact ones on the low modes
##
## Usage: tspecgpu [--lat=8,8,8,16] [--seed=N] [--warm=0.3 (0: Haar random links)] [--ipc=0] [--ranks-per-node=N]
##        [--rank-geom=1,2,2,1 [--simd-geom=2,1,1,4]]
## Run with any number of MPI ranks (QEX picks the rank geometry); every check prints PASS/FAIL.

import qex
import gauge/hisqsmear
import physics/stagSolve
import std/[strutils, strformat, parseopt, sequtils, math]
import devstag, devsolve, deveigen, devspec
import observables/nlStagMeson
import std/[complex, bitops]

var failures = 0

proc report(name: string; err, tol: float) =
  let ok = err <= tol
  if not ok: inc failures
  echo (if ok: "PASS " else: "FAIL "), name, ": ", err.formatFloat(ffScientific, 3), " (tolerance ",
    tol.formatFloat(ffScientific, 1), ")"

qexInit()
var lat = @[8, 8, 8, 16]
var seed = 17
var ipc = true
var rpn = 0
var warmth = 0.3
var rgeom, sgeom: seq[int]
var cmd = initOptParser()
while true:
  cmd.next()
  case cmd.kind
  of cmdLongOption, cmdShortOption:
    case cmd.key
    of "lat": lat = cmd.val.split(',').mapIt(it.parseInt)
    of "seed": seed = cmd.val.parseInt
    of "ipc": ipc = cmd.val.parseInt != 0
    of "ranks-per-node": rpn = cmd.val.parseInt
    of "warm": warmth = cmd.val.parseFloat
    of "rank-geom": rgeom = cmd.val.split(',').mapIt(it.parseInt)
    of "simd-geom": sgeom = cmd.val.split(',').mapIt(it.parseInt)
    else: discard
  of cmdArgument: discard
  of cmdEnd: break

let lo = if sgeom.len == 4: newLayout(lat, VLEN, rgeom, sgeom)
         elif rgeom.len == 4: newLayout(lat, rgeom)
         else: newLayout(lat)
var g = lo.newGauge
var rng = lo.newRNGField(RngMilc6, seed.uint64)
if warmth > 0:
  g.warm(warmth, rng)
else:
  threads:
    g.random(rng)
threads:
  g.setBC
  threadBarrier()
  g.stagPhase
var sg = lo.newGauge
var sgl = lo.newGauge
discard newHISQ(0.0, 1.0).smearGetForce(g, sg, sgl)
let stag = newStag3(sg, sgl)

let comm = newDevComm(rpn)
let ctx = newEoContext(comm, lo, 3, ipc)
for line in ctx.describeAll():
  echo "GPU ", line
let op64 = newDevStag(ctx, float64, sg, sgl)
let op32 = newDevStag(ctx, float32, sg, sgl)

# ----------------------------------------------------------------------------- operator

block:
  const nv = 5
  var x = newSeq[typeof(lo.ColorVector())](nv)
  var y = lo.ColorVector()
  var z = lo.ColorVector()
  for k in 0..<nv:
    x[k] = lo.ColorVector()
    threads: x[k].gaussian(rng)
  template check(T: typedesc; op: untyped; tol: float) =
    let xe = newVecs[T](ctx, nv)
    let xo = newVecs[T](ctx, nv)
    let re = newVecs[T](ctx, nv)
    let ro = newVecs[T](ctx, nv)
    for k in 0..<nv: ctx.uploadVector(xe, xo, k, x[k])
    var k0 = 0
    while k0 < nv:
      let nb = min(batch, nv - k0)
      let off = ctx.slots(k0, nb)
      op.apply(0, T(1), xo, off, nb, re, off)
      op.apply(1, T(1), xe, off, nb, ro, off)
      k0 += nb
    var worst = 0.0
    for k in 0..<nv:
      ctx.downloadVector(re, ro, k, y)
      var d, n: float
      threads:
        stag.D(z, x[k], 0.0)
        threadBarrier()
        let n0 = z.norm2
        z -= y
        let d0 = z.norm2
        threadMaster:
          n = n0
          d = d0
      worst = max(worst, sqrt(d/n))
    report("operator " & $T & " |D x (GPU) - D x (QEX)| / |D x|", worst, tol)
  check(float64, op64, 1e-14)
  check(float32, op32, 1e-6)

# ----------------------------------------------------------------------------- solver

let mass = 0.05
let solver = newSolver(ctx, op64, op32, mass)
var srcs: seq[typeof(lo.ColorVector())]
const nsrc = 6
for k in 0..<nsrc:
  srcs.add lo.ColorVector()
  threads: srcs[k].gaussian(rng)
let be = newVecs[float64](ctx, nsrc)
let bo = newVecs[float64](ctx, nsrc)
for k in 0..<nsrc: ctx.uploadVector(be, bo, k, srcs[k])
# QEX reference solutions
var xq: seq[typeof(lo.ColorVector())]
block:
  var sp = initSolverParams()
  sp.r2req = 1e-24
  sp.maxits = 100000
  sp.verbosity = 0
  for k in 0..<nsrc:
    xq.add lo.ColorVector()
    threads: xq[k] := 0
    stag.solve(xq[k], srcs[k], mass, sp)

proc solveAll(tol: float; xe, xo: DevArray[float64]; s = solver): SolveStats =
  var k0 = 0
  while k0 < nsrc:
    let nb = min(batch, nsrc - k0)
    let off = ctx.slots(k0, nb)
    let st = s.solve(nb, be, bo, xe, xo, off, off, tol)
    result.iterations.add st.iterations
    result.relres.add st.relres
    result.reliable += st.reliable
    result.seconds += st.seconds
    k0 += nb

proc compareQex(xe, xo: DevArray[float64]): float =
  var y = lo.ColorVector()
  for k in 0..<nsrc:
    ctx.downloadVector(xe, xo, k, y)
    var d, n: float
    threads:
      let n0 = xq[k].norm2
      y -= xq[k]
      let d0 = y.norm2
      threadMaster:
        d = d0
        n = n0
    result = max(result, sqrt(d/n))

block:
  let xe = newVecs[float64](ctx, nsrc)
  let xo = newVecs[float64](ctx, nsrc)
  let st = solveAll(1e-10, xe, xo)
  echo "exact solves: iterations ", st.iterations, ", reliable updates ", st.reliable, ", relres ", st.relres,
    ", ", st.seconds.formatFloat(ffDecimal, 3), " s"
  report("exact solve: max true relative residual (target 1e-10)", max(st.relres), 1e-10)
  report("exact solve: |x (GPU) - x (QEX)| / |x|", compareQex(xe, xo), 1e-8)
  let sl = solveAll(1e-4, xe, xo)
  echo "sloppy solves: iterations ", sl.iterations, ", relres ", sl.relres
  report("sloppy solve: max true relative residual (target 1e-4)", max(sl.relres), 1e-4)
  # at a small mass the stopping rule asks for a reduced residual below float32 precision
  block:
    let light = newSolver(ctx, op64, op32, 1e-3)
    let sm = solveAll(1e-4, xe, xo, light)
    echo "sloppy solves at m = 1e-3: iterations ", sm.iterations, ", reliable updates ", sm.reliable, ", relres ", sm.relres
    report("sloppy solve at m = 1e-3: max true relative residual (target 1e-4)", max(sm.relres), 1e-4)
    light.free

# ----------------------------------------------------------------------------- eigensolver, deflation

var lmTop: LowModes
block:
  var ep = EigenParams(nev: 24, guard: 16, degree: 20, maxDegree: 400, tol: 1e-10, maxIterations: 60, seed: 1234, verbose: 1)
  var es: EigenStats
  let lm = op64.lowModes(ep, es)
  echo "eigensolver: ", es.iterations, " iterations, ", es.matvecs, " matvecs, ", es.seconds.formatFloat(ffDecimal, 2),
    " s, upper bound ", es.upper
  echo "lambda^2: ", lm.lambda2[0..min(5, lm.nev-1)], " ... ", lm.lambda2[^1]
  report("eigen: max |H v - theta v| / upper", max(lm.residual)/es.upper, 1e-10)
  # orthonormality
  block:
    let n = ctx.vecLen div 2
    var dev = newDevArray[float64](2*lm.nev*lm.nev)
    zgemm(true, false, lm.nev, lm.nev, n, (1.0, 0.0), lm.vec.p, n, lm.vec.p, n, (0.0, 0.0), dev.p, lm.nev)
    var gm = newSeq[float64](2*lm.nev*lm.nev)
    gm.toHost(dev)
    ctx.comm.sumAll(gm)
    var worst = 0.0
    for j in 0..<lm.nev:
      for i in 0..<lm.nev:
        let want = if i == j: 1.0 else: 0.0
        worst = max(worst, abs(gm[2*(j*lm.nev + i)] - want) + abs(gm[2*(j*lm.nev + i) + 1]))
    dev.free
    report("eigen: max |V^H V - 1|", worst, 1e-12)
  # eigen equation with QEX's operator: H v = -D_eo D_oe v = -(D D v) on even sites
  block:
    var v = lo.ColorVector()
    var t = lo.ColorVector()
    var u = lo.ColorVector()
    let zo = newVecs[float64](ctx, lm.nev)
    var worst = 0.0
    for k in [0, lm.nev div 2, lm.nev - 1]:
      ctx.downloadVector(lm.vec, zo, k, v)
      var d: float
      let th = lm.lambda2[k]
      threads:
        stag.D(t, v, 0.0)
        threadBarrier()
        stag.D(u, t, 0.0)
        threadBarrier()
        u := -u
        u -= th*v
        let d0 = u.norm2
        threadMaster: d = d0
      worst = max(worst, sqrt(d)/es.upper)
    report("eigen: |H_QEX v - theta v| / upper (3 vectors)", worst, 1e-9)
  # deflated solves
  solver.lm = lm
  let xe = newVecs[float64](ctx, nsrc)
  let xo = newVecs[float64](ctx, nsrc)
  let st = solveAll(1e-10, xe, xo)
  echo "deflated exact solves: iterations ", st.iterations, ", relres ", st.relres
  report("deflated exact solve: max true relative residual", max(st.relres), 1e-10)
  report("deflated exact solve: |x (GPU) - x (QEX)| / |x|", compareQex(xe, xo), 1e-8)
  solver.lm = nil
  lmTop = lm

# ----------------------------------------------------------------------------- contractions

block:
  const t0 = 3
  let nt = lat[^1]
  let momenta = allMomenta(2)
  let cc = newContractor(ctx, op64, momenta)
  let ops = mesonOps()
  let wbe = newVecs[float64](ctx, nCorner)
  let wbo = newVecs[float64](ctx, nCorner)
  var acc = cc.newAccum(t0)
  var props: array[devNc, array[nCorner, typeof(lo.ColorVector())]]
  var st: SolveStats
  for c in 0..<devNc:
    cc.solvedProps(solver, wbe, wbo, c, t0, 1e-12, false, st)
    for f in 0..<nCorner:
      props[c][f] = lo.ColorVector()
      ctx.downloadVector(cc.props.e, cc.props.o, f, props[c][f])
    cc.contractColour(acc, c)
  cc.finish(acc)
  let cr = acc.correlators(nt, ops)
  report("corner-wall solves: max true relative residual (target 1e-12)", max(st.relres), 1e-12)
  # the source of colour 1, corner 5 as the CPU alphasspec builds it, solved by QEX
  block:
    let (c, f) = (1, 5)
    var src = lo.ColorVector()
    threads:
      let cs = lo.coords
      src := 0
      threadBarrier()
      for i in src.sites:
        if cs[3][i] == t0 and (cs[0][i] and 1) == px(f) and (cs[1][i] and 1) == py(f) and (cs[2][i] and 1) == pz(f):
          src{i}[c] := 1.0
    var x = lo.ColorVector()
    var sp = initSolverParams()
    sp.r2req = 1e-26
    sp.maxits = 100000
    sp.verbosity = 0
    threads: x := 0
    stag.solve(x, src, mass, sp)
    var d, n: float
    threads:
      let n0 = x.norm2
      x -= props[c][f]
      let d0 = x.norm2
      threadMaster:
        (d, n) = (d0, n0)
    report("corner wall (c 1, f 5): |G (GPU) - G (QEX from the CPU source)| / |G|", sqrt(d/n), 1e-11)

  proc absT(rel: seq[float64]; wrap = false): seq[float64] =
    result = newSeq[float64](nt)
    for dt in 0..<nt:
      result[(t0 + dt) mod nt] = (if wrap and t0 + dt >= nt: -rel[dt] else: rel[dt])
  proc relErr(a, b: seq[float64]): float =
    ## max_t |a - b| / max_t |b|
    var num, den = 0.0
    for t in 0..<a.len:
      num = max(num, abs(a[t] - b[t]))
      den = max(den, abs(b[t]))
    num/den
  proc coordsOf(i: int): array[4, int] =
    for mu in 0..3: result[mu] = int(lo.coords[mu][i])

  # mesons: the CPU alphasspec contraction
  block:
    var worst = 0.0
    var tmp = lo.ColorVector()
    for n in 0..<ops.len:
      var corr = newSeq[float](nt)
      for c in 0..<devNc:
        for term in ops[n]:
          for fw in 0..<nCorner:
            let bw = shiftIdx(fw, term.delta)
            let base = [px(fw), py(fw), pz(fw), t0]
            shiftAndRephase(tmp, props[c][bw], term.delta, 15 - term.phase, base)
            let d = dotByTimeslice(props[c][fw], tmp)
            for t in 0..<nt: corr[t] -= term.factor.float*d[t]
      worst = max(worst, relErr(absT(cr.point[n]), corr))
      if n == 0: echo "pi_05 (dt = 0 ..< Nt): ", cr.point[0]
    report("mesons (20): max_t |C (GPU) - C (CPU alphasspec)| / max_t |C|", worst, 1e-12)

  # wall sinks: S_Delta G_b summed over the wall directly
  block:
    var worst = 0.0
    var tmp = lo.ColorVector()
    for n in 0..<ops.len:
      var corr = newSeq[float](nt)
      for c in 0..<devNc:
        for term in ops[n]:
          let s = 15 - term.phase
          for fw in 0..<nCorner:
            let bw = shiftIdx(fw, term.delta)
            shiftAndRephase(tmp, props[c][bw], term.delta, 0, [0, 0, 0, 0])
            var wa = newSeq[float](nt*8*nq)
            var wb = newSeq[float](nt*8*nq)
            for i in tmp.sites:
              let x = coordsOf(i)
              let eta = (x[0] and 1) + 2*(x[1] and 1) + 4*(x[2] and 1)
              var va {.noinit.}, vb {.noinit.}: DColorVector
              va := props[c][fw]{i}
              vb := tmp{i}
              for a in 0..<devNc:
                let k = (x[3]*8 + eta)*nq + 2*a
                wa[k] += va[a].re
                wa[k + 1] += va[a].im
                wb[k] += vb[a].re
                wb[k + 1] += vb[a].im
            wa.rankSum
            wb.rankSum
            for t in 0..<nt:
              for eta in 0..7:
                var e = countSetBits(s and eta and 7) + countSetBits(s and fw and 7)
                if (s and 8) != 0: e += t - t0
                let sg = if (e and 1) == 0: 1.0 else: -1.0
                var d = 0.0
                for q in 0..<nq: d += wa[(t*8 + eta)*nq + q]*wb[(t*8 + eta)*nq + q]
                corr[t] -= term.factor.float*sg*d
      worst = max(worst, relErr(absT(cr.wall[n]), corr))
    report("wall sinks (20): max_t |C (GPU) - C (CPU)| / max_t |C|", worst, 1e-12)

  # baryons
  when devNc == 3:
    block:
      var ge, gq: array[3, typeof(lo.ColorVector())]
      var sgq: array[3, array[3, typeof(lo.ColorVector())]]
      for c in 0..2:
        ge[c] = lo.ColorVector()
        gq[c] = lo.ColorVector()
        threads:
          ge[c] := 0
          gq[c] := 0
          threadBarrier()
          for f in 0..<nCorner:
            gq[c] += props[c][f]
            if countSetBits(f) mod 2 == 0: ge[c] += props[c][f]
        for j in 0..2:
          sgq[j][c] = lo.ColorVector()
          shiftAndRephase(sgq[j][c], gq[c], @[j], 0, [0, 0, 0, 0])
      proc row(v: typeof(lo.ColorVector()); i: int): array[3, Complex64] =
        var w {.noinit.}: DColorVector
        w := v{i}
        for a in 0..2: result[a] = complex64(w[a].re, w[a].im)
      proc det(a, b, c: array[3, Complex64]): Complex64 =
        a[0]*(b[1]*c[2] - b[2]*c[1]) - a[1]*(b[0]*c[2] - b[2]*c[0]) + a[2]*(b[0]*c[1] - b[1]*c[0])
      var bar = newSeq[float](3*nt)
      let perms = [(0, 1, 2, 1.0), (1, 2, 0, 1.0), (2, 0, 1, 1.0), (1, 0, 2, -1.0), (0, 2, 1, -1.0), (2, 1, 0, -1.0)]
      for i in gq[0].sites:
        let x = coordsOf(i)
        if (x[0] and 1) + (x[1] and 1) + (x[2] and 1) != 0: continue
        let t = x[3]
        bar[t] += det(row(ge[0], i), row(ge[1], i), row(ge[2], i)).re
        bar[nt + t] += det(row(gq[0], i), row(gq[1], i), row(gq[2], i)).re
        for (c0, c1, c2, sg) in perms:
          bar[2*nt + t] += sg*det(row(sgq[0][c0], i), row(sgq[1][c1], i), row(sgq[2][c2], i)).re
      bar.rankSum
      for k in 0..2:
        report("baryon " & baryonNames[k] & ": max_t |C (GPU) - C (CPU)| / max_t |C|",
               relErr(absT(cr.baryon[k], true), bar[k*nt ..< (k + 1)*nt]), 1e-12)
      echo "nucleon (dt = 0 ..< Nt, wrap sign applied): ", cr.baryon[0]

  # Goldstone momentum projections
  block:
    let np = momenta.len
    var cre = newSeq[float](np*nt)
    var cim = newSeq[float](np*nt)
    var scale = newSeq[float](nt)
    for i in props[0][0].sites:
      let x = coordsOf(i)
      var rho = 0.0
      for c in 0..<devNc:
        for f in 0..<nCorner:
          var v {.noinit.}: DColorVector
          v := props[c][f]{i}
          var n2 = 0.0
          for a in 0..<devNc: n2 += v[a].re*v[a].re + v[a].im*v[a].im
          let e = x[0] + x[1] + x[2] + x[3] + px(f) + py(f) + pz(f) + t0
          rho += (if (e and 1) == 0: -n2 else: n2)
      scale[x[3]] += abs(rho)
      for ip in 0..<np:
        var ph = 0.0
        for mu in 0..2: ph += 2.0*PI*float(momenta[ip][mu]*x[mu])/float(lat[mu])
        cre[ip*nt + x[3]] += rho*cos(ph)
        cim[ip*nt + x[3]] += rho*sin(ph)
    cre.rankSum
    cim.rankSum
    scale.rankSum
    var worst = 0.0
    for ip in 0..<np:
      let gr = absT(cr.goldRe[ip])
      let gi = absT(cr.goldIm[ip])
      for t in 0..<nt:
        worst = max(worst, (abs(gr[t] - cre[ip*nt + t]) + abs(gi[t] - cim[ip*nt + t]))/scale[t])
    report("Goldstone momenta (" & $np & ", |n|^2 <= 2): max |C (GPU) - C (CPU)| / sum |rho|", worst, 1e-13)
    report("Goldstone p = 0 against pi_05", relErr(cr.goldRe[0], cr.point[0]), 1e-12)

  # low-mode propagators = projection of the exact propagators on the low modes
  block:
    let lm = lmTop
    let lw = cc.lowWalls(lm)
    let c = 2
    cc.lowProps(lm, lw, mass, t0, c)
    var ek = newSeq[typeof(lo.ColorVector())](lm.nev)
    var ok = newSeq[typeof(lo.ColorVector())](lm.nev)
    let zo = newVecs[float64](ctx, lm.nev)
    for k in 0..<lm.nev:
      ek[k] = lo.ColorVector()
      ok[k] = lo.ColorVector()
      ctx.downloadVector(lm.vec, zo, k, ek[k])
      let il = 1.0/sqrt(lm.lambda2[k])
      threads:
        stag.D(ok[k], ek[k], 0.0)
        threadBarrier()
        ok[k] := il*ok[k]
    var worst = 0.0
    var y = lo.ColorVector()
    var pxv = lo.ColorVector()
    for f in 0..<nCorner:
      threads: pxv := 0
      for k in 0..<lm.nev:
        let ce = ek[k].dot(props[c][f])
        let co = ok[k].dot(props[c][f])
        pxv += ce*ek[k]
        pxv += co*ok[k]
      ctx.downloadVector(cc.props.e, cc.props.o, f, y)
      var d, n: float
      threads:
        let n0 = pxv.norm2
        y -= pxv
        let d0 = y.norm2
        threadMaster:
          (d, n) = (d0, n0)
      worst = max(worst, sqrt(d/n))
    # x_L = P x holds for exact eigenvectors; with residuals r_k the difference is of order
    # |r_k| / lambda_k^2 (about 1e-8 here)
    let bound = max(lm.residual)/lm.lambda2[0]
    report("low-mode propagators (24 modes): |x_L (GPU) - P x (CPU)| / |P x|, tolerance 10 max |r_k| / lambda_0^2",
           worst, 10.0*bound)

  # condensate: each noise source's high-mode estimate (1/V) Re <b, x_e> against a QEX solve of
  # the same vector b; without low modes b is the raw noise (+-1/sqrt 2 per real component on the
  # even sites), with them b is orthogonal to every e_k
  block:
    let vol = float(lat.foldl(a*b, 1))
    let nNoise = batch
    let be = newVecs[float64](ctx, nNoise)
    let bo = newVecs[float64](ctx, nNoise)
    let nz = max(nNoise, lmTop.nev)
    let zo = newVecs[float64](ctx, nz)
    zo.zero(0, nz*ctx.vecLen)
    var ek = newSeq[typeof(lo.ColorVector())](lmTop.nev)
    for k in 0..<lmTop.nev:
      ek[k] = lo.ColorVector()
      ctx.downloadVector(lmTop.vec, zo, k, ek[k])
    var sp = initSolverParams()
    sp.r2req = 1e-26
    sp.maxits = 100000
    sp.verbosity = 0
    var b = lo.ColorVector()
    var x = lo.ColorVector()
    for withLow in [false, true]:
      let lm = if withLow: lmTop else: nil
      var st: SolveStats
      let (low, high) = cc.condensate(solver, lm, nNoise, 0x5EED'u64, mass, vol, 1e-11, be, bo, st)
      var worst, noiseDev, proj, low0 = 0.0
      if withLow:
        for k in 0..<lm.nev: low0 += mass/(mass*mass + lm.lambda2[k])
        low0 /= vol
      for k in 0..<nNoise:
        ctx.downloadVector(be, zo, k, b)
        if not withLow:
          for s in 0..<ctx.sitePar.len:
            var v {.noinit.}: DColorVector
            v := b{s}
            for c in 0..<devNc:
              for r in [float64(v[c].re), float64(v[c].im)]:
                let want = if ctx.sitePar[s] == 0: 0.7071067811865476 else: 0.0
                noiseDev = max(noiseDev, abs(abs(r) - want))
        else:
          let nb2 = b.norm2
          for e in ek: proj = max(proj, abs(e.dot(b))/sqrt(nb2))
        threads: x := 0
        stag.solve(x, b, mass, sp)
        let h = b.dot(x).re/vol
        worst = max(worst, abs(high[k] - h)/abs(h))
      echo "condensate ", (if withLow: "with" else: "without"), " low modes: low ",
        low.formatFloat(ffScientific, 12), ", high ", high.mapIt(it.formatFloat(ffScientific, 12))
      let tag = if withLow: " (24 low modes projected)" else: " (no low modes)"
      if withLow:
        report("condensate low part: |low - (m/V) sum 1/(m^2 + lambda^2)| / low", abs(low - low0)/low0, 1e-14)
        report("condensate noise" & tag & ": max |<e_k, b>| / |b|", proj, 1e-12)
      else:
        report("condensate noise" & tag & ": max ||b component| - (1/sqrt 2 even, 0 odd)|", noiseDev, 1e-15)
      report("condensate high part" & tag & ": max |h (GPU) - (1/V) Re <b, x> (QEX)| / |h|", worst, 1e-9)
  cc.free

echo "devices: ", (devBytesPeak.float/1048576.0).formatFloat(ffDecimal, 1), " MiB peak on rank 0"
if failures > 0: echo "FAILED ", failures, " checks"
else: echo "ALL PASSED"
qexFinalize()
