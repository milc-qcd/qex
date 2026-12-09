## Corner-wall staggered spectroscopy on GPUs: sources, low-mode propagators and contractions.
##
## Sources. For source time t0, colour c and corner f (bits px, py, pz of f), the corner wall is 1 in
## colour c on the sites x of time slice t0 with (x mod 2) = (px, py, pz), 0 elsewhere (Coulomb
## gauge). A corner wall lies on one parity, (px + py + pz + t0) mod 2. G_f^c = (m + D)^-1 of it.
##
## Mesons (Golterman, Nucl. Phys. B 273 (1986) 663; observables/nlStagMeson.nim). A term of an
## operator has a shift set Delta in {x, y, z}, a sign pattern s = 15 - phase and a factor; with
## S_mu v(x) = v(x + mu) + v(x - mu) (no links), b = f xor Delta and base_f = (px, py, pz, t0),
##   C(t) = - sum_terms factor sum_{c, f} sum_{x_t = t} (-1)^{s.(x - base_f)} Re G_f^c(x)^H (S_Delta G_b^c)(x).
## The sign depends on x only through t and the corner class eta = x mod 2 of the spatial site, so
## the kernels form Q[f][Delta][t][eta] = sum_{x in (t, eta)} Re G_f^H S_Delta G_{f xor Delta} (summed
## over colours) and every operator is a combination of these on the host. The wall-sink versions
## sum each sink quark over a corner wall first: with W_f^c(t, eta) = sum_{x in (t, eta)} G_f^c(x),
## the sum of S_Delta G_b over the wall eta is 2^|Delta| W_b(t, eta xor Delta).
##
## Goldstone pion at sink momentum p = 2 pi n / L: C(p, t) = sum_{x_t = t} e^{i p.x} rho(x),
## rho(x) = - sum_{c, f} (-1)^{sum_mu (x - base_f)_mu} |G_f^c(x)|^2, so that C(0, t) = pi_05(t).
##
## Baryons at the cube origins (x, y, z even), as MILC's nl_spectrum.c (Golterman and Smit,
## Nucl. Phys. B 255 (1985) 328, eq. 6.3), from the corner sums G_E = sum_{f even} G_f (MILC's even
## wall) and G_q = sum_f G_f (its full wall):
##   nucleon  N(t) = sum_x Re det_{c, a} G_E^c(x)_a,  N_q(t) likewise with G_q,
##   Delta    D(t) = sum_x sum_{sigma in S_3} sgn(sigma) Re det_{j, a} (S_j G_q^{sigma(j)})(x)_a.
##
## Low modes. With eigenpairs (e_k, lambda_k^2) of H = -D_eo D_oe and o_k = D_oe e_k / lambda_k, the
## low-mode part of (m + D)^-1 b, with beta_e = <e_k, b_e>, beta_o = <o_k, b_o>, is
##   x_e = sum_k e_k (m beta_e + lambda_k beta_o) / (m^2 + lambda_k^2),
##   x_o = sum_k o_k (-lambda_k beta_e + m beta_o) / (m^2 + lambda_k^2) = D_oe y,
##   y = sum_k e_k (-lambda_k beta_e + m beta_o) / (lambda_k (m^2 + lambda_k^2)).
## For a corner wall, beta is the conjugated wall sum of e_k or o_k, so the wall sums of all modes
## (computed once) give the low-mode propagators of every source time without solves.
##
## Condensate. pbp = (m/V) Tr_e (m^2 - D_eo D_oe)^-1 = Tr (m + D)^-1 / (2V), the expectation of
## QEX alphashmc's MEASpbp pbpe and pbpo (Gaussian noise with <x^2> = 1 per real component):
##   pbp = (m/V) sum_k 1/(m^2 + lambda_k^2) + (1/V) E Re <b, x_e>,  b = (1 - V V^H) xi,
## xi complex Z2 noise on the even sites (E[xi xi^H] = 1) and x_e = m (m^2 - D_eo D_oe)^-1 b, the
## even part of the exact solution of (m + D) x = (b, 0).

import qex
import std/[math, bitops, tables, algorithm]
import devstag, devsolve, deveigen
import observables/nlStagMeson

const
  nCorner* = 8
  nvalBuf* {.intdefine: "specClassValues".} = 48   ## per-site values per reduction launch

type
  Props* = object
    ## The corner propagators of one colour: nCorner slots per parity.
    e*, o*: DevArray[float64]

  Contractor* = ref object
    ctx*: EoContext
    op*: DevStag[float64]
    props*: Props
    tmp: array[3, Props]
    cls: DevArray[float64]       ## nvalBuf per-site values in class order
    bar: array[2, DevArray[float64]]  ## cube-origin colour vectors for the baryons (two accumulators)
    mom: DevArray[float64]       ## e^{i 2 pi n_mu x_mu / L_mu}: [momentum][mu][x_mu < lmax] complex
    lmax: int
    coef: DevArray[float64]
    momenta*: seq[array[3, int]]
    V, V3b, Lt, Nt, Lc: int

  Accum* = object
    ## Sums of one source time, over colours, at global times T.
    t0*: int
    q*: seq[float64]             ## [f][Delta][T][eta]
    w*: seq[float64]             ## [c][f][T][eta][2 nc]
    gold*: seq[float64]          ## [p][re, im][T]
    bar*: seq[float64]           ## [nucleon, nucleon_q, delta][T]

  LowWalls* = object
    ## Wall sums of e_k and o_k: [k][c][T][eta] complex.
    we*, wo*: seq[float64]

# ----------------------------------------------------------------------------- operators and names

const mesonSelection* = [0, 1, 6, 7, 12, 13, 16, 17, 2, 3, 4, 5, 8, 9, 10, 11, 14, 15, 18, 19]
const mesonNames* = ["pi_05", "pi_5", "pi_i5", "pi_ij", "pi_i", "pi_i0", "pi_I", "pi_0",
                     "rho_i0", "rho_i", "rho_I", "rho_0", "rho_i5", "rho_ij", "rho_05", "rho_5",
                     "rho_i*", "rho_0i*", "rho_i5*", "rho_ij*"]
  ## as the CPU alphasspec: operator mesonSelection[n] of buildMesonOps() is named mesonNames[n]
const baryonNames* = ["nucleon", "nucleon_q", "delta"]

proc mesonOps*(): seq[seq[MesonTerm]] =
  let all = buildMesonOps()
  for n in mesonSelection: result.add all[n]

proc deltaMask(d: seq[int]): int =
  for mu in d: result = result or (1 shl mu)

# ----------------------------------------------------------------------------- kernels

template classSite(j: int; g, x, p, h: untyped) =
  ## The local site j of the class order (t, eta, k): k is the lexicographic index of x div 2 in
  ## the spatial block, eta = x mod 2 (bits x, y, z); x (coordinates), parity p and half index h.
  block:
    let hx0 = g.L[0] shr 1
    let hx1 = g.L[1] shr 1
    let v3b = hx0*hx1*(g.L[2] shr 1)
    let k = j mod v3b
    let r = j div v3b
    let eta = r and 7
    x[3] = r shr 3
    x[0] = 2*(k mod hx0) + (eta and 1)
    x[1] = 2*((k div hx0) mod hx1) + ((eta shr 1) and 1)
    x[2] = 2*(k div (hx0*hx1)) + ((eta shr 2) and 1)
    p = (x[0] + x[1] + x[2] + x[3]) and 1
    h = (x[0] + g.L[0]*(x[1] + g.L[1]*(x[2] + g.L[2]*x[3]))) shr 1

template siteProd(j: int; g, V, vl, dm, pe, po, se, so, buf: untyped) =
  ## buf[f][j] = Re G_f^H S_{f xor dm} at site j.
  var x {.noinit.}: array[4, int]
  var p, h: int
  classSite(j, g, x, p, h)
  for f in 0..<nCorner:
    let b = f xor dm
    var d = 0.0
    for c in 0..<devNc:
      let jf = f*vl + (c*g.Vh + h)*2
      let jb = b*vl + (c*g.Vh + h)*2
      if p == 0: d += pe[jf]*se[jb] + pe[jf+1]*se[jb+1]
      else: d += po[jf]*so[jb] + po[jf+1]*so[jb+1]
    buf[f*V + j] = d

template siteComp(j: int; g, V, vl, ve, vo, hasE, hasO, first, nv, buf: untyped) =
  ## buf[(i, c, re/im)][j] = component of vector first + i at site j (0 on a parity it lacks).
  var x {.noinit.}: array[4, int]
  var p, h: int
  classSite(j, g, x, p, h)
  let have = (p == 0 and hasE) or (p == 1 and hasO)
  for i in 0..<nv:
    for c in 0..<devNc:
      for r in 0..1:
        let js = (first + i)*vl + (c*g.Vh + h)*2 + r
        var v = 0.0
        if have:
          v = if p == 0: ve[js] else: vo[js]
        buf[((i*devNc + c)*2 + r)*V + j] = v

template siteGold(j: int; g, V, vl, origin, t0, pe, po, mom, lmax, ip0, np, buf: untyped) =
  ## buf[(i, re/im)][j] = e^{i p.x} rho(x) for the momenta ip0 + i.
  var x {.noinit.}: array[4, int]
  var p, h: int
  classSite(j, g, x, p, h)
  var gx {.noinit.}: array[4, int]
  for mu in 0..3: gx[mu] = origin[mu] + x[mu]
  var rho = 0.0
  for f in 0..<nCorner:
    var n2 = 0.0
    for c in 0..<devNc:
      for r in 0..1:
        let js = f*vl + (c*g.Vh + h)*2 + r
        let v = if p == 0: pe[js] else: po[js]
        n2 += v*v
    let e = gx[0] + gx[1] + gx[2] + gx[3] + (f and 1) + ((f shr 1) and 1) + ((f shr 2) and 1) + t0
    if (e and 1) == 0: rho -= n2
    else: rho += n2
  for i in 0..<np:
    # e^{i p.x} from the per-direction table mom[k][mu][x_mu] (no trigonometry on the device)
    let k = ip0 + i
    var er = rho
    var ei = 0.0
    for mu in 0..2:
      let jt = 2*((k*3 + mu)*lmax + gx[mu])
      let cr = mom[jt]
      let ci = mom[jt + 1]
      let nr = er*cr - ei*ci
      ei = er*ci + ei*cr
      er = nr
    buf[(2*i)*V + j] = er
    buf[(2*i + 1)*V + j] = ei

template siteCubeAcc(m: int; g, Lc, vl, pe, po, mask, bar, dst: untyped) =
  ## bar[dst][(c, re/im)][m] = sum of the corners in mask at the cube origin m = (t, k).
  let hx0 = g.L[0] shr 1
  let hx1 = g.L[1] shr 1
  let v3b = hx0*hx1*(g.L[2] shr 1)
  let k = m mod v3b
  let t = m div v3b
  let x0 = 2*(k mod hx0)
  let x1 = 2*((k div hx0) mod hx1)
  let x2 = 2*(k div (hx0*hx1))
  let p = t and 1
  let h = (x0 + g.L[0]*(x1 + g.L[1]*(x2 + g.L[2]*t))) shr 1
  for c in 0..<devNc:
    for r in 0..1:
      var s = 0.0
      for f in 0..<nCorner:
        if ((mask shr f) and 1) == 1:
          let js = f*vl + (c*g.Vh + h)*2 + r
          s += (if p == 0: pe[js] else: po[js])
      bar[((dst*devNc + c)*2 + r)*Lc + m] = s

template loadRow(row, bar, v, Lc, m: untyped) =
  for a in 0..2:
    row[2*a] = bar[((v*3 + a)*2)*Lc + m]
    row[2*a+1] = bar[((v*3 + a)*2 + 1)*Lc + m]

template reDet3(r0, r1, r2: untyped): untyped =
  ## Re det of the complex 3 x 3 matrix with rows r0, r1, r2.
  (block:
    var s = 0.0
    for a in 0..2:
      let b = (a + 1) mod 3
      let c = (a + 2) mod 3
      let xr = (r1[2*b]*r2[2*c] - r1[2*b+1]*r2[2*c+1]) - (r1[2*c]*r2[2*b] - r1[2*c+1]*r2[2*b+1])
      let xi = (r1[2*b]*r2[2*c+1] + r1[2*b+1]*r2[2*c]) - (r1[2*c]*r2[2*b+1] + r1[2*c+1]*r2[2*b])
      s += r0[2*a]*xr - r0[2*a+1]*xi
    s)

template deltaTerm(acc, bar, Lc, m, r0, r1, r2, c0, c1, c2, sg: untyped) =
  loadRow(r0, bar, 6 + c0, Lc, m)
  loadRow(r1, bar, 9 + c1, Lc, m)
  loadRow(r2, bar, 12 + c2, Lc, m)
  acc += sg*reDet3(r0, r1, r2)

template siteBaryon(m: int; Lc, bar, buf: untyped) =
  ## Rows of bar: G_E^c (0..2), G_q^c (3..5), S_j G_q^c (6 + 3 j + c).
  var r0 {.noinit.}, r1 {.noinit.}, r2 {.noinit.}: array[6, float64]
  loadRow(r0, bar, 0, Lc, m)
  loadRow(r1, bar, 1, Lc, m)
  loadRow(r2, bar, 2, Lc, m)
  buf[m] = reDet3(r0, r1, r2)
  loadRow(r0, bar, 3, Lc, m)
  loadRow(r1, bar, 4, Lc, m)
  loadRow(r2, bar, 5, Lc, m)
  buf[Lc + m] = reDet3(r0, r1, r2)
  var d = 0.0
  deltaTerm(d, bar, Lc, m, r0, r1, r2, 0, 1, 2, 1.0)
  deltaTerm(d, bar, Lc, m, r0, r1, r2, 1, 2, 0, 1.0)
  deltaTerm(d, bar, Lc, m, r0, r1, r2, 2, 0, 1, 1.0)
  deltaTerm(d, bar, Lc, m, r0, r1, r2, 1, 0, 2, -1.0)
  deltaTerm(d, bar, Lc, m, r0, r1, r2, 0, 2, 1, -1.0)
  deltaTerm(d, bar, Lc, m, r0, r1, r2, 2, 1, 0, -1.0)
  buf[2*Lc + m] = d

template siteShift(h: int; p, g, mu, gh, vin, xoff, nb, outv, ooff: untyped) =
  ## out[b] = v[b](x + mu) + v[b](x - mu) at the site of parity p (v of parity 1 - p; ghosts of
  ## depth 1 in direction mu).
  var x {.noinit.}: array[4, int]
  let i = siteCoords(g, h, p, x)
  let xm = x[mu]
  var acc {.noinit.}: array[batch, array[nq, float64]]
  var v {.noinit.}: array[nq, float64]
  let yf = xm + 1
  if yf < g.L[mu] or not g.split[mu]:
    let iy = if yf < g.L[mu]: i + g.st[mu] else: i + (1 - g.L[mu])*g.st[mu]
    let hy = iy shr 1
    for b in 0..<batch:
      if b < nb:
        loadVec(acc[b], vin, xoff[b], g.Vh, hy)
  else:
    let fh = faceHalf(g, x, mu)
    for b in 0..<batch:
      if b < nb:
        loadGhost(acc[b], gh[mu][1], b, 1, 0, g.Fh[mu], fh)
  let yb = xm - 1
  if yb >= 0 or not g.split[mu]:
    let iy = if yb >= 0: i - g.st[mu] else: i + (g.L[mu] - 1)*g.st[mu]
    let hy = iy shr 1
    for b in 0..<batch:
      if b < nb:
        loadVec(v, vin, xoff[b], g.Vh, hy)
        for q in 0..<nq: acc[b][q] += v[q]
  else:
    let fh = faceHalf(g, x, mu)
    for b in 0..<batch:
      if b < nb:
        loadGhost(v, gh[mu][0], b, 1, 0, g.Fh[mu], fh)
        for q in 0..<nq: acc[b][q] += v[q]
  for b in 0..<batch:
    if b < nb:
      for q in 0..<nq:
        outv[ooff[b] + ((q shr 1)*g.Vh + h)*2 + (q and 1)] = acc[b][q]

template siteWall(h: int; p, g, origin, t0, c, f0, nb, outv, ooff: untyped) =
  ## out[b] = the corner wall of corner f0 + b, colour c, at global time t0 (parity p part).
  var x {.noinit.}: array[4, int]
  discard siteCoords(g, h, p, x)
  for b in 0..<batch:
    if b < nb:
      let f = f0 + b
      let on = origin[3] + x[3] == t0 and (x[0] and 1) == (f and 1) and
               (x[1] and 1) == ((f shr 1) and 1) and (x[2] and 1) == ((f shr 2) and 1)
      for cc in 0..<devNc:
        outv[ooff[b] + (cc*g.Vh + h)*2] = (if on and cc == c: 1.0 else: 0.0)
        outv[ooff[b] + (cc*g.Vh + h)*2 + 1] = 0.0

# ----------------------------------------------------------------------------- setup

proc allMomenta*(n2max: int): seq[array[3, int]] =
  ## Integer momenta n with |n|^2 <= n2max, ordered by |n|^2, then lexicographically.
  let r = int(sqrt(float(n2max))) + 1
  for a in -r..r:
    for b in -r..r:
      for c in -r..r:
        if a*a + b*b + c*c <= n2max: result.add [a, b, c]
  result.sort(proc(x, y: array[3, int]): int =
    let nx = x[0]*x[0] + x[1]*x[1] + x[2]*x[2]
    let ny = y[0]*y[0] + y[1]*y[1] + y[2]*y[2]
    if nx != ny: return cmp(nx, ny)
    for mu in 0..2:
      if x[mu] != y[mu]: return cmp(x[mu], y[mu])
    0)

proc newProps(ctx: EoContext): Props =
  Props(e: newVecs[float64](ctx, nCorner), o: newVecs[float64](ctx, nCorner))

proc free(p: var Props) =
  p.e.free
  p.o.free

proc newContractor*(ctx: EoContext; op: DevStag[float64]; momenta: seq[array[3, int]]): Contractor =
  let g = ctx.geom
  for mu in 0..3:
    if g.L[mu] mod 2 != 0: qexError "local extents must be even"
  result = Contractor(ctx: ctx, op: op, momenta: momenta)
  result.V = g.V
  result.V3b = (g.L[0] div 2)*(g.L[1] div 2)*(g.L[2] div 2)
  result.Lt = g.L[3]
  result.Nt = ctx.physGeom[3]
  result.Lc = result.Lt*result.V3b
  result.props = newProps(ctx)
  for i in 0..2: result.tmp[i] = newProps(ctx)
  result.cls = newDevArray[float64](nvalBuf*g.V)
  when devNc == 3:
    for i in 0..1: result.bar[i] = newDevArray[float64](15*nq*result.Lc)
  if momenta.len > 0:
    let lmax = max([ctx.physGeom[0], ctx.physGeom[1], ctx.physGeom[2]])
    result.lmax = lmax
    var m = newSeq[float64](2*3*lmax*momenta.len)
    for i, n in momenta:
      for mu in 0..2:
        for x in 0..<ctx.physGeom[mu]:
          let ph = 2.0*PI*float(n[mu]*x)/float(ctx.physGeom[mu])
          m[2*((i*3 + mu)*lmax + x)] = cos(ph)
          m[2*((i*3 + mu)*lmax + x) + 1] = sin(ph)
    result.mom = newDevArray[float64](m.len)
    result.mom.toDevice m

proc free*(cc: Contractor) =
  cc.props.free
  for i in 0..2: cc.tmp[i].free
  cc.cls.free
  for i in 0..1: cc.bar[i].free
  cc.mom.free
  cc.coef.free

proc newAccum*(cc: Contractor; t0: int): Accum =
  let nt = cc.Nt
  result.t0 = t0
  result.q = newSeq[float64](nCorner*8*nt*8)
  result.w = newSeq[float64](devNc*nCorner*nt*8*nq)
  result.gold = newSeq[float64](cc.momenta.len*2*nt)
  result.bar = newSeq[float64](3*nt)

# ----------------------------------------------------------------------------- building blocks

proc wallSources*(cc: Contractor; be, bo: DevArray[float64]; boff: array[batch, int]; f0, nb, c, t0: int) =
  ## Slots boff of (be, bo) = the corner walls f0 ..< f0 + nb, colour c, time t0.
  let ctx = cc.ctx
  let g = ctx.geom
  let origin = ctx.origin
  devFor(g.Vh, h):
    siteWall(h, 0, g, origin, t0, c, f0, nb, be, boff)
  devFor(g.Vh, h):
    siteWall(h, 1, g, origin, t0, c, f0, nb, bo, boff)

proc shift(cc: Contractor; src, dst: Props; mu: int) =
  ## dst = S_mu src for the corner propagators (both parities).
  let ctx = cc.ctx
  let g = ctx.geom
  for pp in 0..1:
    let p = pp
    let vin = if p == 0: src.o else: src.e
    let outv = if p == 0: dst.e else: dst.o
    var k0 = 0
    while k0 < nCorner:
      let nb = min(batch, nCorner - k0)
      let off = ctx.slots(k0, nb)
      let gh = ctx.exchange(vin, off, nb, 1 - p, 1, mu)
      devFor(g.Vh, h):
        siteShift(h, p, g, mu, gh, vin, off, nb, outv, off)
      k0 += nb

proc classSums(cc: Contractor; nval, segLen: int): seq[float64] =
  ## Segment sums of the first nval per-site values of cls (segments of segLen consecutive sites).
  segmentSums(cc.cls, 0, nval*(cc.V div segLen), segLen)

proc addQ(cc: Contractor; acc: var Accum; dm: int; s: Props) =
  ## acc.q[f][dm] += class sums of Re G_f^H s_{f xor dm}.
  let g = cc.ctx.geom
  let V = cc.V
  let vl = cc.ctx.vecLen
  let pe = cc.props.e
  let po = cc.props.o
  let se = s.e
  let so = s.o
  let buf = cc.cls
  devFor(V, j):
    siteProd(j, g, V, vl, dm, pe, po, se, so, buf)
  let r = cc.classSums(nCorner, cc.V3b)
  let nt = cc.Nt
  let tOff = cc.ctx.origin[3]
  for f in 0..<nCorner:
    for t in 0..<cc.Lt:
      for eta in 0..7:
        acc.q[((f*8 + dm)*nt + tOff + t)*8 + eta] += r[(f*cc.Lt + t)*8 + eta]

proc addWalls(cc: Contractor; acc: var Accum; c: int) =
  ## acc.w[c] += wall sums of the corner propagators.
  let g = cc.ctx.geom
  let V = cc.V
  let vl = cc.ctx.vecLen
  let pe = cc.props.e
  let po = cc.props.o
  let buf = cc.cls
  let per = max(1, nvalBuf div nq)
  let nt = cc.Nt
  let tOff = cc.ctx.origin[3]
  var f0 = 0
  while f0 < nCorner:
    let nv = min(per, nCorner - f0)
    devFor(V, j):
      siteComp(j, g, V, vl, pe, po, true, true, f0, nv, buf)
    let r = cc.classSums(nv*nq, cc.V3b)
    for i in 0..<nv:
      for q in 0..<nq:
        for t in 0..<cc.Lt:
          for eta in 0..7:
            acc.w[(((c*nCorner + f0 + i)*nt + tOff + t)*8 + eta)*nq + q] += r[((i*nq + q)*cc.Lt + t)*8 + eta]
    f0 += nv

proc addGold(cc: Contractor; acc: var Accum) =
  ## acc.gold += momentum projections of rho.
  if cc.momenta.len == 0: return
  let g = cc.ctx.geom
  let V = cc.V
  let vl = cc.ctx.vecLen
  let pe = cc.props.e
  let po = cc.props.o
  let buf = cc.cls
  let mom = cc.mom
  let lmax = cc.lmax
  let origin = cc.ctx.origin
  let t0 = acc.t0
  let nt = cc.Nt
  let tOff = cc.ctx.origin[3]
  let per = max(1, nvalBuf div 2)
  var ip0 = 0
  while ip0 < cc.momenta.len:
    let np = min(per, cc.momenta.len - ip0)
    devFor(V, j):
      siteGold(j, g, V, vl, origin, t0, pe, po, mom, lmax, ip0, np, buf)
    let r = cc.classSums(2*np, 8*cc.V3b)
    for i in 0..<np:
      for ri in 0..1:
        for t in 0..<cc.Lt:
          acc.gold[((ip0 + i)*2 + ri)*nt + tOff + t] += r[(i*2 + ri)*cc.Lt + t]
    ip0 += np

proc cubeAcc(cc: Contractor; s: Props; mask, dst, slot: int) =
  when devNc == 3:
    let g = cc.ctx.geom
    let Lc = cc.Lc
    let vl = cc.ctx.vecLen
    let pe = s.e
    let po = s.o
    let bar = cc.bar[slot]
    devFor(Lc, m):
      siteCubeAcc(m, g, Lc, vl, pe, po, mask, bar, dst)

proc addBaryons(cc: Contractor; acc: var Accum; slot: int) =
  when devNc == 3:
    let Lc = cc.Lc
    let bar = cc.bar[slot]
    let buf = cc.cls
    devFor(Lc, m):
      siteBaryon(m, Lc, bar, buf)
    let r = segmentSums(cc.cls, 0, 3*cc.Lt, cc.V3b)
    let nt = cc.Nt
    let tOff = cc.ctx.origin[3]
    for i in 0..2:
      for t in 0..<cc.Lt:
        acc.bar[i*nt + tOff + t] += r[i*cc.Lt + t]

# ----------------------------------------------------------------------------- contraction driver

proc contractColour*(cc: Contractor; acc: var Accum; c: int; slot = 0) =
  ## Adds the contractions of the corner propagators of colour c (in cc.props) to acc. Colours
  ## must come in the order 0 ..< nc; the baryons are formed after the last, from the baryon
  ## buffer `slot` (0 or 1: two accumulators may take colours alternately).
  let G = cc.props
  var evenMask = 0
  for f in 0..<nCorner:
    if countSetBits(f) mod 2 == 0: evenMask = evenMask or (1 shl f)
  cc.addGold(acc)
  cc.addWalls(acc, c)
  cc.cubeAcc(G, evenMask, c, slot)
  cc.cubeAcc(G, 255, 3 + c, slot)
  cc.addQ(acc, 0, G)
  let A = cc.tmp[0]
  let B = cc.tmp[1]
  let C = cc.tmp[2]
  cc.shift(G, A, 0)            # S_x
  cc.addQ(acc, 1, A)
  cc.cubeAcc(A, 255, 6 + c, slot)
  cc.shift(A, B, 1)            # S_y S_x
  cc.addQ(acc, 3, B)
  cc.shift(B, C, 2)            # S_z S_y S_x
  cc.addQ(acc, 7, C)
  cc.shift(A, B, 2)            # S_z S_x
  cc.addQ(acc, 5, B)
  cc.shift(G, A, 1)            # S_y
  cc.addQ(acc, 2, A)
  cc.cubeAcc(A, 255, 9 + c, slot)
  cc.shift(A, B, 2)            # S_z S_y
  cc.addQ(acc, 6, B)
  cc.shift(G, A, 2)            # S_z
  cc.addQ(acc, 4, A)
  cc.cubeAcc(A, 255, 12 + c, slot)
  if c == devNc - 1:
    cc.addBaryons(acc, slot)

proc finish*(cc: Contractor; acc: var Accum) =
  ## Sums over ranks.
  var all = acc.q & acc.w & acc.gold & acc.bar
  cc.ctx.comm.sumAll(all)
  var k = 0
  for i in 0..<acc.q.len: acc.q[i] = all[k + i]
  k += acc.q.len
  for i in 0..<acc.w.len: acc.w[i] = all[k + i]
  k += acc.w.len
  for i in 0..<acc.gold.len: acc.gold[i] = all[k + i]
  k += acc.gold.len
  for i in 0..<acc.bar.len: acc.bar[i] = all[k + i]

# ----------------------------------------------------------------------------- correlators

type Correlators* = object
  ## Of one source time, at sink times t0 + dt (dt = 0 ..< Nt); baryons carry the sign of the
  ## antiperiodic wrap.
  t0*: int
  point*, wall*: seq[seq[float64]]        ## [meson][dt]: point sink, corner-wall sink
  baryon*: seq[seq[float64]]              ## [nucleon, nucleon_q, delta][dt]
  goldRe*, goldIm*: seq[seq[float64]]     ## [momentum][dt]

proc correlators*(acc: Accum; nt: int; ops: seq[seq[MesonTerm]]; antiperiodic = true): Correlators =
  let t0 = acc.t0
  result.t0 = t0
  let nm = ops.len
  var point = newSeq[seq[float64]](nm)
  var wall = newSeq[seq[float64]](nm)
  for n in 0..<nm:
    point[n] = newSeq[float64](nt)
    wall[n] = newSeq[float64](nt)
    for term in ops[n]:
      let dm = deltaMask(term.delta)
      let s = 15 - term.phase
      let fac = float(term.factor)
      let wfac = fac*float(1 shl term.delta.len)
      for f in 0..<nCorner:
        let b = f xor dm
        for t in 0..<nt:
          let st = if (s and 8) != 0: t - t0 else: 0
          for eta in 0..7:
            let e = countSetBits(s and eta and 7) + countSetBits(s and f and 7) + st
            let sg = if (e and 1) == 0: 1.0 else: -1.0
            point[n][t] -= fac*sg*acc.q[((f*8 + dm)*nt + t)*8 + eta]
            var d = 0.0
            for c in 0..<devNc:
              let i1 = (((c*nCorner + f)*nt + t)*8 + eta)*nq
              let i2 = (((c*nCorner + b)*nt + t)*8 + (eta xor dm))*nq
              for q in 0..<nq: d += acc.w[i1 + q]*acc.w[i2 + q]
            wall[n][t] -= wfac*sg*d
  template rel(v: seq[float64]; wrapSign: bool): seq[float64] =
    (block:
      var r = newSeq[float64](nt)
      for dt in 0..<nt:
        let t = (t0 + dt) mod nt
        r[dt] = v[t]
        if wrapSign and antiperiodic and t0 + dt >= nt: r[dt] = -r[dt]
      r)
  for n in 0..<nm:
    result.point.add rel(point[n], false)
    result.wall.add rel(wall[n], false)
  for i in 0..2:
    result.baryon.add rel(acc.bar[i*nt ..< (i + 1)*nt], true)
  let np = acc.gold.len div (2*nt)
  for i in 0..<np:
    result.goldRe.add rel(acc.gold[(2*i)*nt ..< (2*i + 1)*nt], false)
    result.goldIm.add rel(acc.gold[(2*i + 1)*nt ..< (2*i + 2)*nt], false)

# ----------------------------------------------------------------------------- low modes

proc lowWalls*(cc: Contractor; lm: LowModes): LowWalls =
  ## Wall sums of every e_k and o_k = D_oe e_k / lambda_k.
  let ctx = cc.ctx
  let g = ctx.geom
  let V = cc.V
  let vl = ctx.vecLen
  let nt = cc.Nt
  let tOff = ctx.origin[3]
  let nev = lm.nev
  result.we = newSeq[float64](2*nev*devNc*nt*8)
  result.wo = newSeq[float64](2*nev*devNc*nt*8)
  let buf = cc.cls
  let per = min(nCorner, max(1, nvalBuf div nq))
  let ve = lm.vec
  let tmpO = cc.tmp[0].o
  var k0 = 0
  while k0 < nev:
    let nv = min(per, nev - k0)
    # even modes
    devFor(V, j):
      siteComp(j, g, V, vl, ve, ve, true, false, k0, nv, buf)
    let r = cc.classSums(nv*nq, cc.V3b)
    # odd partners D_oe e_k (scaled below)
    var b0 = 0
    while b0 < nv:
      let nb = min(batch, nv - b0)
      cc.op.apply(1, 1.0, ve, ctx.slots(k0 + b0, nb), nb, tmpO, ctx.slots(b0, nb))
      b0 += nb
    devFor(V, j):
      siteComp(j, g, V, vl, tmpO, tmpO, false, true, 0, nv, buf)
    let ro = cc.classSums(nv*nq, cc.V3b)
    for i in 0..<nv:
      let k = k0 + i
      let il = 1.0/sqrt(lm.lambda2[k])
      for c in 0..<devNc:
        for t in 0..<cc.Lt:
          for eta in 0..7:
            for ri in 0..1:
              let src = ((((i*devNc + c)*2 + ri)*cc.Lt + t)*8 + eta)
              let dst = 2*(((k*devNc + c)*nt + tOff + t)*8 + eta) + ri
              result.we[dst] = r[src]
              result.wo[dst] = il*ro[src]
    k0 += nv
  ctx.comm.sumAll(result.we)
  ctx.comm.sumAll(result.wo)

proc lowProps*(cc: Contractor; lm: LowModes; lw: LowWalls; mass: float64; t0, c: int) =
  ## cc.props = low-mode parts of the corner propagators of colour c from time t0.
  let ctx = cc.ctx
  let nev = lm.nev
  let nt = cc.Nt
  let n = ctx.vecLen div 2
  var ce = newSeq[float64](2*nev*nCorner)
  var cy = newSeq[float64](2*nev*nCorner)
  let m = mass
  for f in 0..<nCorner:
    let pw = (countSetBits(f) + t0) and 1
    for k in 0..<nev:
      let l2 = lm.lambda2[k]
      let lam = sqrt(l2)
      let den = m*m + l2
      let idx = 2*(((k*devNc + c)*nt + t0)*8 + f)
      var ber, bei, bor, boi: float64
      if pw == 0:
        ber = lw.we[idx]
        bei = -lw.we[idx + 1]
      else:
        bor = lw.wo[idx]
        boi = -lw.wo[idx + 1]
      let j = 2*(f*nev + k)
      ce[j] = (m*ber + lam*bor)/den
      ce[j + 1] = (m*bei + lam*boi)/den
      cy[j] = (-lam*ber + m*bor)/(lam*den)
      cy[j + 1] = (-lam*bei + m*boi)/(lam*den)
  if cc.coef.n < 2*nev*nCorner:
    cc.coef.free
    cc.coef = newDevArray[float64](2*nev*nCorner)
  cc.coef.toDevice(ce)
  zgemm(false, false, n, nCorner, nev, (1.0, 0.0), lm.vec.p, n, cc.coef.p, nev, (0.0, 0.0), cc.props.e.p, n)
  cc.coef.toDevice(cy)
  let y = cc.tmp[0].e
  zgemm(false, false, n, nCorner, nev, (1.0, 0.0), lm.vec.p, n, cc.coef.p, nev, (0.0, 0.0), y.p, n)
  var k0 = 0
  while k0 < nCorner:
    let nb = min(batch, nCorner - k0)
    cc.op.apply(1, 1.0, y, ctx.slots(k0, nb), nb, cc.props.o, ctx.slots(k0, nb))
    k0 += nb

proc solvedProps*(cc: Contractor; solver: Solver; be, bo: DevArray[float64]; c, t0: int; tol: float64;
                  exact: bool; guess = false; stats: var SolveStats) =
  ## cc.props = solutions for the corner walls of colour c at t0 (be, bo: nCorner slots of work
  ## space); with guess, starting from the current cc.props.
  let ctx = cc.ctx
  var k0 = 0
  while k0 < nCorner:
    let nb = min(batch, nCorner - k0)
    let off = ctx.slots(k0, nb)
    cc.wallSources(be, bo, off, k0, nb, c, t0)
    let st = solver.solve(nb, be, bo, cc.props.e, cc.props.o, off, off, tol, exact, guess)
    stats.iterations.add st.iterations
    stats.relres.add st.relres
    stats.reliable += st.reliable
    stats.seconds += st.seconds
    k0 += nb

proc condensate*(cc: Contractor; solver: Solver; lm: LowModes; nNoise: int; seed: uint64;
                 mass, vol, tol: float64; be, bo: DevArray[float64]; stats: var SolveStats):
                 tuple[low: float64, high: seq[float64]] =
  ## The condensate's low-mode part and one high-mode estimate per noise source (see the module
  ## notes); vol is the global volume, be and bo give batch slots of work space. The last batch
  ## leaves its projected noise in be and its solutions in cc.props.
  let ctx = cc.ctx
  if lm != nil:
    for k in 0..<lm.nev: result.low += mass/(mass*mass + lm.lambda2[k])
    result.low /= vol
  let n = ctx.vecLen div 2
  var k0 = 0
  while k0 < nNoise:
    let nb = min(batch, nNoise - k0)
    let off = ctx.slots(0, nb)
    ctx.fillRandom(be, 0, nb, 0, seed xor uint64(k0 + 1), 1)
    bo.zero(0, nb*ctx.vecLen)
    if lm != nil:
      # b = (1 - V V^H) xi
      var coef = newDevArray[float64](2*lm.nev*nb)
      zgemm(true, false, lm.nev, nb, n, (1.0, 0.0), lm.vec.p, n, be.p, n, (0.0, 0.0), coef.p, lm.nev)
      var c = newSeq[float64](2*lm.nev*nb)
      c.toHost(coef)
      ctx.comm.sumAll(c)
      coef.toDevice(c)
      zgemm(false, false, n, nb, lm.nev, (-1.0, 0.0), lm.vec.p, n, coef.p, lm.nev, (1.0, 0.0), be.p, n)
      coef.free
    let st = solver.solve(nb, be, bo, cc.props.e, cc.props.o, off, off, tol, true)
    stats.iterations.add st.iterations
    stats.relres.add st.relres
    stats.reliable += st.reliable
    stats.seconds += st.seconds
    let d = ctx.dots(nb, be, off, cc.props.e, off)
    for b in 0..<nb: result.high.add d[2*b]/vol
    k0 += nb
