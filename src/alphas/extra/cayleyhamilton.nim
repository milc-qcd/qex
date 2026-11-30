import base
import maths/[complexNumbers, matrixConcept, matrixFunctions]
import maths/[types, matinv, matexp, projUderiv]
export matinv
export matexp
getOptimPragmas()

proc eigs3(e0,e1,e2,shift: var auto; tr,p2,det: auto; eps: float) {.alwaysInline.} =
  ## Eigenvalues of the 3x3 positive Hermitian matrix Q with trace tr,
  ## tr(Q^2) = p2 and det(Q) = det. If the smallest eigenvalue is below eps,
  ## all three are raised by shift = eps - min eigenvalue (else shift = 0),
  ## i.e. these are the eigenvalues of Q + shift. Callers that build a matrix
  ## function from them must apply it to Q + shift, not to Q.
  mixin sin,cos,acos
  var veps {.noinit.}: type(e0)
  var vzero {.noinit.}: type(e0)
  let tr3 = (1.0/3.0)*tr
  let p23 = (1.0/3.0)*p2
  let tr32 = tr3*tr3
  let q = abs(0.5*(p23-tr32))
  let r = 0.25*tr3*(5*tr32-p2) - 0.5*det
  let sq = sqrt(q)
  let sq3 = q*sq
  let isq3 = 1.0/sq3
  var minv,maxv {.noinit.}: type(isq3)
  maxv := 3e38
  minv := -3e38
  let isq3c = min(maxv, max(minv,isq3))
  let rsq3c = r * isq3c
  maxv := 1
  minv := -1
  let rsq3 = min(maxv, max(minv,rsq3c))
  let t = (1.0/3.0)*acos(rsq3)
  let st = sin(t)
  let ct = cos(t)
  let sqc = sq*ct
  let sqs = 1.73205080756887729352*sq*st
  let ll = tr3 + sqc
  e0 = tr3 - 2*sqc
  e1 = ll + sqs
  e2 = ll - sqs

  # 02/19/2026: implement cutoff in eigenvalue
  # 03/02/2026: implement per-site cutoff in eigenvalue
  e0 = abs(e0)
  e1 = abs(e1)
  e2 = abs(e2)
  veps := eps
  vzero := 0.0
  let emin = min(e0, min(e1, e2))
  shift = max(veps - emin, vzero)
  e0 += shift
  e1 += shift
  e2 += shift

template rsqrtPHM2(r:typed; x:typed) =
  let x00 = x[0,0].re
  let x11 = x[1,1].re
  let x01r = 0.5*(x[0,1].re+x[1,0].re)
  let x01i = 0.5*(x[0,1].im-x[1,0].im)
  let det = abs(x00*x11 - x01r*x01r - x01i*x01i)
  let tr = x00 + x11
  let sdet = sqrt(det)
  let trsdet = tr + sdet
  let c1 = 1/(sdet*sqrt(trsdet+sdet))
  let c0 = trsdet*c1
  r := c0 - c1*x

proc rsqrtPHM3f(c0,c1,c2:var auto; tr,p2,det:auto; eps:float) {.alwaysInline.} =
  ## Coefficients with (Q + s)^{-1/2} = c0 + c1 Q + c2 Q^2, where s is the
  ## eigenvalue shift from eigs3 (s = 0 unless the smallest eigenvalue of Q
  ## is below eps, in which case the result is the regulated inverse root).
  var l0,l1,l2,s {.noInit.}: type(tr)
  eigs3(l0,l1,l2,s,tr,p2,det,eps)
  let sl0 = sqrt(l0)
  let sl1 = sqrt(l1)
  let sl2 = sqrt(l2)
  let u = sl0 + sl1 + sl2
  let w = sl0 * sl1 * sl2
  let d = w*(sl0+sl1)*(sl0+sl2)*(sl1+sl2)
  let di = 1/d
  # Cayley-Hamilton coefficients of (Q + s)^{-1/2} as a polynomial in Q + s;
  # l0,l1,l2 are the eigenvalues of Q + s and its trace is tr + 3 s
  let c0s = (w*u*u+l0*sl0*(l1+l2)+l1*sl1*(l0+l2)+l2*sl2*(l0+l1))*di
  let c1s = -((tr + 3.0*s)*u+w)*di
  let c2s = u*di
  # Re-expand as a polynomial in Q, since rsqrtPHM3 applies it to Q itself:
  # c0s + c1s (Q+s) + c2s (Q+s)^2 = (c0s + s c1s + s^2 c2s) + (c1s + 2 s c2s) Q + c2s Q^2
  # (for s = 0 this reduces exactly to the unregulated coefficients)
  c0 = c0s + s*(c1s + s*c2s)
  c1 = c1s + 2.0*s*c2s
  c2 = c2s

template rsqrtPHM3(r:typed; x:typed; eps:typed) =
  let tr = trace(x).re
  let x2 = x*x
  let p2 = trace(x2).re
  let det = determinant(x).re
  var c0,c1,c2:type(tr)
  rsqrtPHM3f(c0, c1, c2, tr, p2, det, eps)
  r := c0 + c1*x + c2*x2

template rsqrtPHMN(r:typed; x:typed) =
  mixin simdMax
  let xi = 1/x
  let xi2 = xi.norm2
  let xit = trace(xi).re
  let ds = xit/xi2

  var e = (0.5*ds)*xi - 0.5
  var s = 1 + e

  let estop = epsilon(ds.simdMax)^2
  let maxit = 20
  var nit = 0
  while true:
    inc nit
    let si = 1/s
    let t = e * (si * e)
    e := -0.5 * t
    s += e
    let enorm = e.norm2.simdMax
    if nit>=maxit or enorm<estop: break
  let sds = 1/sqrt(ds)
  r := sds*s

template rsqrtPHM(r:typed; x:typed; eps:typed) =
  mixin rsqrt, nrows
  assert(r.nrows == x.nrows)
  assert(r.ncols == x.ncols)
  assert(r.nrows == r.ncols)
  when r.nrows==1:
    let t = rsqrt(x[0,0].re)
    r := t
  elif r.nrows == 2: rsqrtPHM2(r, x)
  elif r.nrows == 3: rsqrtPHM3(r, x, eps)
  else: rsqrtPHMN(r, x)

proc projectUrsqrtCayleyHamilton(
    r: var Mat1; 
    x: Mat2, 
    eps = 1e-20
  ) {.alwaysInline.} =
  let xa = x.adj
  var t = xa * x
  rsqrtPHM(r, t, eps)

# x (x'x)^{-1/2}
proc projectUCayleyHamilton*(r: var Mat1; x: Mat2, eps = 1e-20) {.inline.} =
  var t2{.noInit.}: evalType(x)
  projectUrsqrtCayleyHamilton(t2, x, eps = eps)
  mul(r, x, t2)

template projectUflops*(nc: int): int =
  nc*nc*(2*(6*nc+2*(nc-1))) + 250 

template projectUCayleyHamilton*(r: var Mat1, eps = 1e-20) =
  var t{.noInit.}: evalType(r)
  t := r
  r.projectUCayleyHamilton t, eps

proc projectUderivCayleyHamilton*(
    r: var Mat1, 
    u: Mat2, 
    x: Mat3, 
    chain: Mat4, 
    eps = 1e-20
  ) =
  var y, z, t1, t2: Mat1
  projectUrsqrtCayleyHamilton(z, x, eps = eps)
  inverse(y, z)
  r := chain * z
  t1 := u.adj * r
  sylsolve(t2, y, t1)
  t1 := t2 + t2.adj
  r -= x * t1

proc projectUderivCayleyHamilton*(r: var Mat1, x: Mat2, c: Mat3) =
  var u {.noInit.}: type(r)
  projectUCayleyHamilton(u, x)
  projectUderivCayleyHamilton(r, u, x, c)