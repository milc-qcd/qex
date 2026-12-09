## Gauge fixing on the GPU (Coulomb: directions 0, 1, 2; Landau: 0 ..< 4): QEX's
## getGaugeFixTransform (src/gauge/gaugefix.nim) step for step, so that it gives QEX's gauge
## transformation up to rounding.
##
## The links U stay fixed; the transformation G, from G = 1, maximises
##   F[G] = sum_x sum_{mu in dirs} Re Tr G(x) U_mu(x) G(x + mu)^dag.
## Each iteration computes at every site
##   K(x) = sum_{mu in dirs} [U_mu(x) G(x + mu)^dag + U_mu(x - mu)^dag G(x - mu)^dag]
## and the metrics
##   link trace  = (1 / (2 nd V Nc)) sum_x Re Tr G K,
##   grad_{e, o} = (1 / (V Nc)) sum_{x even, odd} |TAH(G K)|^2,  grad = grad_e + grad_o,
## and stops once grad has stayed <= gstop for 11 iterations in a row. Until grad <= gstop it
## updates one parity per iteration (odd, even, odd, ...): at each site, for the SU(2) subgroups
## (0, 1), (0, 2), (1, 2) in turn, G is multiplied from the left by the overrelaxed (factor orf)
## subgroup element that maximises Re Tr G K. Once grad <= gstop, each iteration is a step
## G -> exp(-x A) G along A = TAH(G K) on all sites, x from a three-point line search
## (QEX's gfLineMin), followed by a projection on SU(3).
##
## G lives on the GPU as three colour vectors per parity (its columns), so the vectors' halo
## exchange (depth 1) fills its ghosts; K and the links are [p][e][h] arrays as in devstag.

import qex
import std/times
import devstag
export devstag

type GaugeFixStats* = object
  iterations*: int
  linkTrace*, gradE*, gradO*, grad*: float64   ## at the end, as QEX's [GFIX] lines print them
  seconds*: float64

# ----------------------------------------------------------------------------- 3x3 complex matrices
# float64[nm], element (a, b) at 2 (a Nc + b) (real part) and 2 (a Nc + b) + 1 (imaginary part).

template cmulTo(c, a, b: untyped) =
  ## c = a b
  for i in 0..<devNc:
    for k in 0..<devNc:
      var re = 0.0
      var im = 0.0
      for j in 0..<devNc:
        let ar = a[2*(i*devNc+j)]
        let ai = a[2*(i*devNc+j)+1]
        let br = b[2*(j*devNc+k)]
        let bi = b[2*(j*devNc+k)+1]
        re += ar*br - ai*bi
        im += ar*bi + ai*br
      c[2*(i*devNc+k)] = re
      c[2*(i*devNc+k)+1] = im

template cmulAdjAdd(c, a, b: untyped) =
  ## c += a b^dag
  for i in 0..<devNc:
    for k in 0..<devNc:
      var re = c[2*(i*devNc+k)]
      var im = c[2*(i*devNc+k)+1]
      for j in 0..<devNc:
        let ar = a[2*(i*devNc+j)]
        let ai = a[2*(i*devNc+j)+1]
        let br = b[2*(k*devNc+j)]
        let bi = -b[2*(k*devNc+j)+1]
        re += ar*br - ai*bi
        im += ar*bi + ai*br
      c[2*(i*devNc+k)] = re
      c[2*(i*devNc+k)+1] = im

template cadjAdjAdd(c, a, b: untyped) =
  ## c += a^dag b^dag
  for i in 0..<devNc:
    for k in 0..<devNc:
      var re = c[2*(i*devNc+k)]
      var im = c[2*(i*devNc+k)+1]
      for j in 0..<devNc:
        let ar = a[2*(j*devNc+i)]
        let ai = -a[2*(j*devNc+i)+1]
        let br = b[2*(k*devNc+j)]
        let bi = -b[2*(k*devNc+j)+1]
        re += ar*br - ai*bi
        im += ar*bi + ai*br
      c[2*(i*devNc+k)] = re
      c[2*(i*devNc+k)+1] = im

template loadG(m, gv, vl, Vh, h: untyped) =
  ## m = G at half index h from the column vectors gv (slot b = column b, slot stride vl)
  for a in 0..<devNc:
    for b in 0..<devNc:
      let j = b*vl + (a*Vh + h)*2
      m[2*(a*devNc+b)] = gv[j]
      m[2*(a*devNc+b)+1] = gv[j+1]

template storeG(gv, vl, Vh, h, m: untyped) =
  for a in 0..<devNc:
    for b in 0..<devNc:
      let j = b*vl + (a*Vh + h)*2
      gv[j] = m[2*(a*devNc+b)]
      gv[j+1] = m[2*(a*devNc+b)+1]

template loadGhostG(m, gh, F, fh: untyped) =
  ## m = G from a depth-1 ghost buffer of the column vectors (face half index fh)
  for a in 0..<devNc:
    for b in 0..<devNc:
      let j = ((b*devNc + a)*F + fh)*2
      m[2*(a*devNc+b)] = gh[j]
      m[2*(a*devNc+b)+1] = gh[j+1]

template loadLink(u, lnk, p, mu, Vh, h: untyped) =
  for e in 0..<ncc:
    let li = (((p*4 + mu)*ncc + e)*Vh + h)*2
    u[2*e] = lnk[li]
    u[2*e+1] = lnk[li+1]

template loadK(m, kk, p, Vh, h: untyped) =
  for e in 0..<ncc:
    let j = ((p*ncc + e)*Vh + h)*2
    m[2*e] = kk[j]
    m[2*e+1] = kk[j+1]

template storeK(kk, p, Vh, h, m: untyped) =
  for e in 0..<ncc:
    let j = ((p*ncc + e)*Vh + h)*2
    kk[j] = m[2*e]
    kk[j+1] = m[2*e+1]

template tahTo(r, m: untyped) =
  ## r = (m - m^dag)/2 - Tr[(m - m^dag)/2]/Nc (QEX's projectTAH)
  var ti = 0.0
  for a in 0..<devNc: ti += m[2*(a*devNc+a)+1]
  ti = ti/float64(devNc)
  for a in 0..<devNc:
    for b in 0..<devNc:
      r[2*(a*devNc+b)] = 0.5*(m[2*(a*devNc+b)] - m[2*(b*devNc+a)])
      r[2*(a*devNc+b)+1] = 0.5*(m[2*(a*devNc+b)+1] + m[2*(b*devNc+a)+1])
    r[2*(a*devNc+a)+1] = r[2*(a*devNc+a)+1] - ti

template overRelaxSu2(r, xx, ii, jj, o: untyped) =
  ## QEX's overRelaxSu2: r = S r, S the overrelaxed SU(2) element in rows ii, jj from xx = r K.
  var r0 = xx[2*(ii*devNc+ii)] + xx[2*(jj*devNc+jj)]
  let r1 = -xx[2*(jj*devNc+ii)+1] - xx[2*(ii*devNc+jj)+1]
  let r2 = xx[2*(jj*devNc+ii)] - xx[2*(ii*devNc+jj)]
  let r3 = xx[2*(jj*devNc+jj)+1] - xx[2*(ii*devNc+ii)+1]
  let n = pfSqrt(r0*r0 + r1*r1 + r2*r2 + r3*r3)
  r0 += n*(1.0 - o)/o
  if (if r0 < 0.0: -r0 else: r0) < 1e-12:
    r0 = (if r0 < 0.0: -1e-12 else: 1e-12)
  let nn = 1.0/pfSqrt(r0*r0 + r1*r1 + r2*r2 + r3*r3)
  let u0r = nn*r0
  let u0i = nn*r3
  let u1r = nn*r2
  let u1i = nn*r1
  for l in 0..<devNc:
    let air = r[2*(ii*devNc+l)]
    let aii = r[2*(ii*devNc+l)+1]
    let ajr = r[2*(jj*devNc+l)]
    let aji = r[2*(jj*devNc+l)+1]
    # row ii: u00 a_ii + u01 a_jj; row jj: conj(u00) a_jj - conj(u01) a_ii
    r[2*(ii*devNc+l)] = u0r*air - u0i*aii + u1r*ajr - u1i*aji
    r[2*(ii*devNc+l)+1] = u0r*aii + u0i*air + u1r*aji + u1i*ajr
    r[2*(jj*devNc+l)] = u0r*ajr + u0i*aji - (u1r*air + u1i*aii)
    r[2*(jj*devNc+l)+1] = u0r*aji - u0i*ajr - (u1r*aii - u1i*air)

template expTo(e, xm: untyped) =
  ## e = exp(xm): scaling and squaring with a degree-16 Taylor polynomial (Horner)
  var y {.noinit.}: array[nm, float64]
  var t {.noinit.}: array[nm, float64]
  var nrm = 0.0
  for q in 0..<nm: nrm += xm[q]*xm[q]
  var sc = 1.0
  var k = 0
  while nrm > 0.25 and k < 64:
    nrm = 0.25*nrm
    sc = 0.5*sc
    k += 1
  for q in 0..<nm: y[q] = sc*xm[q]
  for q in 0..<nm: e[q] = 0.0
  for a in 0..<devNc: e[2*(a*devNc+a)] = 1.0
  for d in 0..<16:
    let c = 1.0/float64(16 - d)
    cmulTo(t, y, e)
    for q in 0..<nm: e[q] = c*t[q]
    for a in 0..<devNc: e[2*(a*devNc+a)] = e[2*(a*devNc+a)] + 1.0
  for j in 0..<k:
    cmulTo(t, e, e)
    for q in 0..<nm: e[q] = t[q]

template mre(m: untyped; i, j: int): untyped = m[2*(i*3+j)]
template mim(m: untyped; i, j: int): untyped = m[2*(i*3+j)+1]

template projectSU3(m: untyped) =
  ## m = the special unitary matrix nearest m (m near unitary: four Newton-Schulz steps for the
  ## unitary polar factor, then the determinant's phase removed, as QEX's projectSU)
  var a {.noinit.}: array[nm, float64]
  var b {.noinit.}: array[nm, float64]
  for it in 0..<4:
    for i in 0..<devNc:
      for k in 0..<devNc:
        var re = 0.0
        var im = 0.0
        for j in 0..<devNc:
          let xr = m[2*(j*devNc+i)]
          let xi = m[2*(j*devNc+i)+1]
          let yr = m[2*(j*devNc+k)]
          let yi = m[2*(j*devNc+k)+1]
          re += xr*yr + xi*yi
          im += xr*yi - xi*yr
        b[2*(i*devNc+k)] = -0.5*re
        b[2*(i*devNc+k)+1] = -0.5*im
    for i in 0..<devNc: b[2*(i*devNc+i)] = b[2*(i*devNc+i)] + 1.5
    cmulTo(a, m, b)
    for q in 0..<nm: m[q] = a[q]
  # det m (Nc = 3), by the first row
  let c0r = mre(m,1,1)*mre(m,2,2) - mim(m,1,1)*mim(m,2,2) - (mre(m,1,2)*mre(m,2,1) - mim(m,1,2)*mim(m,2,1))
  let c0i = mre(m,1,1)*mim(m,2,2) + mim(m,1,1)*mre(m,2,2) - (mre(m,1,2)*mim(m,2,1) + mim(m,1,2)*mre(m,2,1))
  let c1r = mre(m,1,0)*mre(m,2,2) - mim(m,1,0)*mim(m,2,2) - (mre(m,1,2)*mre(m,2,0) - mim(m,1,2)*mim(m,2,0))
  let c1i = mre(m,1,0)*mim(m,2,2) + mim(m,1,0)*mre(m,2,2) - (mre(m,1,2)*mim(m,2,0) + mim(m,1,2)*mre(m,2,0))
  let c2r = mre(m,1,0)*mre(m,2,1) - mim(m,1,0)*mim(m,2,1) - (mre(m,1,1)*mre(m,2,0) - mim(m,1,1)*mim(m,2,0))
  let c2i = mre(m,1,0)*mim(m,2,1) + mim(m,1,0)*mre(m,2,1) - (mre(m,1,1)*mim(m,2,0) + mim(m,1,1)*mre(m,2,0))
  let dr = mre(m,0,0)*c0r - mim(m,0,0)*c0i - (mre(m,0,1)*c1r - mim(m,0,1)*c1i) + mre(m,0,2)*c2r - mim(m,0,2)*c2i
  let di = mre(m,0,0)*c0i + mim(m,0,0)*c0r - (mre(m,0,1)*c1i + mim(m,0,1)*c1r) + mre(m,0,2)*c2i + mim(m,0,2)*c2r
  let ph = -pfAtan2(di, dr)/3.0
  let cr = pfCos(ph)
  let ci = pfSin(ph)
  for q in 0..<ncc:
    let xr = m[2*q]
    let xi = m[2*q+1]
    m[2*q] = cr*xr - ci*xi
    m[2*q+1] = cr*xi + ci*xr

# ----------------------------------------------------------------------------- site kernels

template siteUnit(h: int; g, ge, go: untyped) =
  let vl = nq*g.Vh
  for a in 0..<devNc:
    for b in 0..<devNc:
      let j = b*vl + (a*g.Vh + h)*2
      ge[j] = (if a == b: 1.0 else: 0.0)
      ge[j+1] = 0.0
      go[j] = (if a == b: 1.0 else: 0.0)
      go[j+1] = 0.0

template siteGrad(h: int; p, g, use, lnk, lnkG, gs, gn, gh, kk, store, red, slot: untyped) =
  ## K at the site of parity p (gs: G of parity p, gn and its ghosts gh: of parity 1 - p); stores
  ## K if store; red[slot][h] = Re Tr G K, red[slot + 1][h] = |TAH(G K)|^2.
  var x {.noinit.}: array[4, int]
  let i = siteCoords(g, h, p, x)
  let s = 1 - p
  let vl = nq*g.Vh
  var acc {.noinit.}: array[nm, float64]
  var u {.noinit.}: array[nm, float64]
  var v {.noinit.}: array[nm, float64]
  for q in 0..<nm: acc[q] = 0.0
  for mu in 0..3:
    if use[mu]:
      let xm = x[mu]
      loadLink(u, lnk, p, mu, g.Vh, h)
      if xm + 1 < g.L[mu] or not g.split[mu]:
        let iy = if xm + 1 < g.L[mu]: i + g.st[mu] else: i + (1 - g.L[mu])*g.st[mu]
        loadG(v, gn, vl, g.Vh, iy shr 1)
      else:
        let fh = faceHalf(g, x, mu)
        loadGhostG(v, gh[mu][1], g.Fh[mu], fh)
      cmulAdjAdd(acc, u, v)
      if xm >= 1 or not g.split[mu]:
        let iy = if xm >= 1: i - g.st[mu] else: i + (g.L[mu] - 1)*g.st[mu]
        let hy = iy shr 1
        loadLink(u, lnk, s, mu, g.Vh, hy)
        loadG(v, gn, vl, g.Vh, hy)
      else:
        let fh = faceHalf(g, x, mu)
        for e in 0..<ncc:
          u[2*e] = lnkG[mu][(e*g.Fh[mu] + fh)*2]
          u[2*e+1] = lnkG[mu][(e*g.Fh[mu] + fh)*2 + 1]
        loadGhostG(v, gh[mu][0], g.Fh[mu], fh)
      cadjAdjAdd(acc, u, v)
  if store:
    storeK(kk, p, g.Vh, h, acc)
  loadG(u, gs, vl, g.Vh, h)
  cmulTo(v, u, acc)
  var tr = 0.0
  for a in 0..<devNc: tr += v[2*(a*devNc+a)]
  tahTo(u, v)
  var n2 = 0.0
  for q in 0..<nm: n2 += u[q]*u[q]
  red[slot*g.Vh + h] = tr
  red[(slot + 1)*g.Vh + h] = n2

template siteRelax(h: int; p, g, gp, kk, orf, red, slot: untyped) =
  ## The overrelaxed update of G at the site of parity p, then the metrics of the new G with K
  ## (unchanged: K of parity p depends on G of parity 1 - p only) in red[slot], red[slot + 1].
  let vl = nq*g.Vh
  var gm {.noinit.}: array[nm, float64]
  var km {.noinit.}: array[nm, float64]
  var m0 {.noinit.}: array[nm, float64]
  loadG(gm, gp, vl, g.Vh, h)
  loadK(km, kk, p, g.Vh, h)
  for jc in 1..<devNc:
    for ic in 0..<jc:
      cmulTo(m0, gm, km)
      overRelaxSu2(gm, m0, ic, jc, orf)
  storeG(gp, vl, g.Vh, h, gm)
  cmulTo(m0, gm, km)
  var tr = 0.0
  for a in 0..<devNc: tr += m0[2*(a*devNc+a)]
  tahTo(km, m0)
  var n2 = 0.0
  for q in 0..<nm: n2 += km[q]*km[q]
  red[slot*g.Vh + h] = tr
  red[(slot + 1)*g.Vh + h] = n2

template siteTah(h: int; p, g, gp, kk: untyped) =
  ## K = TAH(G K)
  let vl = nq*g.Vh
  var gm {.noinit.}: array[nm, float64]
  var km {.noinit.}: array[nm, float64]
  var m0 {.noinit.}: array[nm, float64]
  loadG(gm, gp, vl, g.Vh, h)
  loadK(km, kk, p, g.Vh, h)
  cmulTo(m0, gm, km)
  tahTo(km, m0)
  storeK(kk, p, g.Vh, h, km)

template siteExpMul(h: int; p, g, gp, kk, step: untyped) =
  ## G = exp(-step K) G
  let vl = nq*g.Vh
  var gm {.noinit.}: array[nm, float64]
  var km {.noinit.}: array[nm, float64]
  var em {.noinit.}: array[nm, float64]
  loadG(gm, gp, vl, g.Vh, h)
  loadK(km, kk, p, g.Vh, h)
  for q in 0..<nm: km[q] = -step*km[q]
  expTo(em, km)
  cmulTo(km, em, gm)
  storeG(gp, vl, g.Vh, h, km)

template siteProject(h: int; g, gp: untyped) =
  let vl = nq*g.Vh
  var gm {.noinit.}: array[nm, float64]
  loadG(gm, gp, vl, g.Vh, h)
  projectSU3(gm)
  storeG(gp, vl, g.Vh, h, gm)

# ----------------------------------------------------------------------------- passes

proc gradOne(ctx: EoContext; p: int; use: array[4, bool]; lnk: DevArray[float64];
             lnkG: array[2, array[4, DevArray[float64]]]; gs, gn, kk: DevArray[float64]; store: bool) =
  ## K at the sites of parity p (gs: G of parity p, gn: of parity 1 - p, whose ghosts this fills),
  ## stored if store; Re Tr G K and |TAH(G K)|^2 per site in ctx.red slots 2 p, 2 p + 1.
  let g = ctx.geom
  let gh = ctx.exchange(gn, ctx.slots(0, devNc), devNc, 1 - p, 1)
  let red = ctx.red
  let lg = lnkG[p]
  let slot = 2*p
  devFor(g.Vh, h):
    siteGrad(h, p, g, use, lnk, lg, gs, gn, gh, kk, store, red, slot)

proc gradAll(ctx: EoContext; use: array[4, bool]; lnk: DevArray[float64];
             lnkG: array[2, array[4, DevArray[float64]]]; ge, go, kk: DevArray[float64];
             store: bool): seq[float64] =
  ## K at every site (stored if store), and over all ranks the sums [Re Tr G K (even),
  ## |TAH(G K)|^2 (even), Re Tr G K (odd), |TAH(G K)|^2 (odd)].
  ctx.gradOne(0, use, lnk, lnkG, ge, go, kk, store)
  ctx.gradOne(1, use, lnk, lnkG, go, ge, kk, store)
  ctx.reduceSlots(4)

proc relaxPass(ctx: EoContext; p: int; gp, kk: DevArray[float64]; orf: float64) =
  let g = ctx.geom
  let red = ctx.red
  let slot = 2*p
  devFor(g.Vh, h):
    siteRelax(h, p, g, gp, kk, orf, red, slot)

proc tahPass(ctx: EoContext; ge, go, kk: DevArray[float64]) =
  let g = ctx.geom
  devFor(g.Vh, h):
    siteTah(h, 0, g, ge, kk)
    siteTah(h, 1, g, go, kk)

proc expPass(ctx: EoContext; ge, go, kk: DevArray[float64]; step: float64) =
  let g = ctx.geom
  devFor(g.Vh, h):
    siteExpMul(h, 0, g, ge, kk, step)
    siteExpMul(h, 1, g, go, kk, step)

proc projectPass(ctx: EoContext; ge, go: DevArray[float64]) =
  let g = ctx.geom
  devFor(g.Vh, h):
    siteProject(h, g, ge)
    siteProject(h, g, go)

# ----------------------------------------------------------------------------- driver

proc gaugeFix*[G, M](ctx: EoContext; u: seq[G]; dirs: openArray[int]; gstop, orf: float64; t: M;
                     verb = 0): GaugeFixStats =
  ## t = the transformation (QEX colour-matrix field) that fixes the links u to the gauge of the
  ## directions dirs, from t = 1: QEX's getGaugeFixTransform(t, u, dirs, gstop, orf, verb) with
  ## t := 1 before. The links fixed are t(x) u_mu(x) t(x + mu)^dag (QEX's gaugeTransform).
  static: doAssert devNc == 3 and devNc <= batch
  let t0 = epochTime()
  let g = ctx.geom
  var use: array[4, bool]
  for mu in dirs: use[mu] = true
  var vol = 1.0
  for mu in 0..3: vol *= float(ctx.physGeom[mu])
  let sf = 0.5/(float(dirs.len)*vol*float(devNc))
  let sfg = 2.0*sf*float(dirs.len)
  var lnk = uploadField(ctx, float64, u)
  var lnkG = uploadGhostLinks(ctx, float64, u, 1)
  var ge = newVecs[float64](ctx, devNc)
  var go = newVecs[float64](ctx, devNc)
  var be = newVecs[float64](ctx, devNc)
  var bo = newVecs[float64](ctx, devNc)
  var kk = newDevArray[float64](2*ncc*2*g.Vh)
  devFor(g.Vh, h):
    siteUnit(h, g, ge, go)
  let bytes = devNc*ctx.vecLen*sizeof(float64)
  var eps = 0.1
  var polish = 0
  var its = 0
  # Each iteration needs K and the metrics at every site for the current G, as QEX computes them.
  # After an update of parity p only K of parity 1 - p changes, so the relaxation kernel gives the
  # metrics of parity p and K is recomputed on parity 1 - p alone: the same numbers as QEX's
  # recomputation everywhere.
  var r = ctx.gradAll(use, lnk, lnkG, ge, go, kk, true)
  while true:
    let met = sf*(r[0] + r[2])
    let gre = sfg*r[1]
    let gro = sfg*r[3]
    let gdsq = gre + gro
    if gdsq <= gstop: inc polish
    else: polish = 0
    if (verb > 0 and (its mod verb == 0)) or polish > 10:
      echo "[GFIX] iterations: ", its
      echo "[GFIX] link trace: ", met
      echo "[GFIX] gradE: ", 2.0*gre
      echo "[GFIX] gradO: ", 2.0*gro
      echo "[GFIX] grad:  ", gdsq
    if polish > 10:
      result.iterations = its
      result.linkTrace = met
      result.gradE = 2.0*gre
      result.gradO = 2.0*gro
      result.grad = gdsq
      break
    inc its
    var updateType = its mod 2
    if polish > 0: updateType = 2
    case updateType
    of 0:
      ctx.relaxPass(0, ge, kk, orf)
      ctx.gradOne(1, use, lnk, lnkG, go, ge, kk, true)
      r = ctx.reduceSlots(4)
    of 1:
      ctx.relaxPass(1, go, kk, orf)
      ctx.gradOne(0, use, lnk, lnkG, ge, go, kk, true)
      r = ctx.reduceSlots(4)
    else:
      # QEX's gfLineMin along A = TAH(G K), m0 = met
      copyBytesD2D(be.p, ge.p, bytes)
      copyBytesD2D(bo.p, go.p, bytes)
      ctx.tahPass(ge, go, kk)
      ctx.expPass(ge, go, kk, eps)
      var q = ctx.gradAll(use, lnk, lnkG, ge, go, kk, false)
      let m1 = sf*(q[0] + q[2])
      ctx.expPass(ge, go, kk, eps)
      q = ctx.gradAll(use, lnk, lnkG, ge, go, kk, false)
      let m2 = sf*(q[0] + q[2])
      var x = eps*(3*met - 4*m1 + m2)/(2*met - 4*m1 + 2*m2)
      x = max(0, x)
      x = min(2*eps, x)
      eps = x
      copyBytesD2D(ge.p, be.p, bytes)
      copyBytesD2D(go.p, bo.p, bytes)
      ctx.expPass(ge, go, kk, eps)
      ctx.projectPass(ge, go)
      r = ctx.gradAll(use, lnk, lnkG, ge, go, kk, true)
  # t = G
  let vl = ctx.vecLen
  let Vh = g.Vh
  var he = newSeq[float64](devNc*vl)
  var ho = newSeq[float64](devNc*vl)
  he.toHost(ge)
  ho.toHost(go)
  let pe = cast[ptr UncheckedArray[float64]](addr he[0])
  let po = cast[ptr UncheckedArray[float64]](addr ho[0])
  for s in 0..<ctx.sitePar.len:
    let h = ctx.siteHalf[s].int
    let src = if ctx.sitePar[s] == 0: pe else: po
    var m {.noinit.}: DColorMatrix
    for a in 0..<devNc:
      for b in 0..<devNc:
        let j = b*vl + (a*Vh + h)*2
        m[a, b] := newComplex(src[j], src[j+1])
    t{s} := m
  lnk.free
  for p in 0..1:
    for mu in 0..3: lnkG[p][mu].free
  ge.free
  go.free
  be.free
  bo.free
  kk.free
  result.seconds = epochTime() - t0
