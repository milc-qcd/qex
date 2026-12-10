## Small dense linear algebra in double precision: Householder QR, one-sided
## Jacobi SVD, cyclic Jacobi symmetric eigensolver and Cholesky. Sizes here are
## at most a few thousand rows by about a hundred columns.

import std/[fenv]
import std/[math]

type
  Matrix* = object
    ## Row-major dense matrix.
    rows*, cols*: int
    data*: seq[float64]

proc newMatrix*(rows, cols: int): Matrix =
  Matrix(rows: rows, cols: cols, data: newSeq[float64](rows*cols))

template `[]`*(a: Matrix; i, j: int): float64 = a.data[i*a.cols + j]

template `[]=`*(a: var Matrix; i, j: int; value: float64) =
  a.data[i*a.cols + j] = value

proc transpose*(a: Matrix): Matrix =
  result = newMatrix(a.cols, a.rows)
  for i in 0..<a.rows:
    for j in 0..<a.cols: result[j, i] = a[i, j]

proc `*`*(a, b: Matrix): Matrix =
  doAssert a.cols == b.rows
  result = newMatrix(a.rows, b.cols)
  for i in 0..<a.rows:
    for k in 0..<a.cols:
      let aik = a[i, k]
      if aik == 0.0: continue
      for j in 0..<b.cols: result[i, j] = result[i, j] + aik*b[k, j]

proc triangularFactor*(a: Matrix): Matrix =
  ## R of the Householder factorization a = QR, for rows >= cols. The right
  ## singular vectors of a are those of R.
  doAssert a.rows >= a.cols
  var w = a
  let m = w.rows
  let n = w.cols
  var v = newSeq[float64](m)
  for k in 0..<n:
    var scale = 0.0
    for i in k..<m: scale = max(scale, abs(w[i, k]))
    if scale == 0.0: continue
    var norm = 0.0
    for i in k..<m:
      v[i] = w[i, k]/scale
      norm += v[i]*v[i]
    norm = sqrt(norm)
    let alpha = if v[k] > 0.0: -norm else: norm
    v[k] -= alpha
    var vnorm2 = 0.0
    for i in k..<m: vnorm2 += v[i]*v[i]
    if vnorm2 == 0.0: continue
    for j in k..<n:
      var s = 0.0
      for i in k..<m: s += v[i]*w[i, j]
      s = 2.0*s/vnorm2
      for i in k..<m: w[i, j] = w[i, j] - s*v[i]
  result = newMatrix(n, n)
  for i in 0..<n:
    for j in i..<n: result[i, j] = w[i, j]

proc jacobiSvd*(a: Matrix): tuple[values: seq[float64]; right: Matrix] =
  ## One-sided (Hestenes) Jacobi SVD of a square or tall matrix. Returns the
  ## singular values and the right singular vectors as the columns of `right`.
  ## Column scaling does not affect its accuracy, which is why it is used for
  ## the Cauchy-type matrices of the barycentric least-squares problems.
  var g = a
  let m = g.rows
  let n = g.cols
  var v = newMatrix(n, n)
  for i in 0..<n: v[i, i] = 1.0
  const maxSweeps = 80
  for sweep in 0..<maxSweeps:
    var rotated = false
    for p in 0..<n-1:
      for q in p+1..<n:
        var alpha, beta, gamma = 0.0
        for i in 0..<m:
          let gp = g[i, p]
          let gq = g[i, q]
          alpha += gp*gp
          beta += gq*gq
          gamma += gp*gq
        if gamma == 0.0: continue
        if abs(gamma) <= 4.0*epsilon(float64)*sqrt(alpha*beta): continue
        rotated = true
        let zeta = (beta - alpha)/(2.0*gamma)
        let t = (if zeta >= 0.0: 1.0 else: -1.0)/(abs(zeta) + sqrt(1.0 + zeta*zeta))
        let c = 1.0/sqrt(1.0 + t*t)
        let s = c*t
        for i in 0..<m:
          let gp = g[i, p]
          let gq = g[i, q]
          g[i, p] = c*gp - s*gq
          g[i, q] = s*gp + c*gq
        for i in 0..<n:
          let vp = v[i, p]
          let vq = v[i, q]
          v[i, p] = c*vp - s*vq
          v[i, q] = s*vp + c*vq
    if not rotated: break
  result.values = newSeq[float64](n)
  for j in 0..<n:
    var s = 0.0
    for i in 0..<m: s += g[i, j]*g[i, j]
    result.values[j] = sqrt(s)
  result.right = v

proc smallestRightSingularVector*(a: Matrix): seq[float64] =
  ## Unit vector v minimizing ||a v||.
  let r = if a.rows > a.cols: triangularFactor(a) else: a
  let svd = jacobiSvd(r)
  var j = 0
  for k in 1..<svd.values.len:
    if svd.values[k] < svd.values[j]: j = k
  result = newSeq[float64](a.cols)
  for i in 0..<a.cols: result[i] = svd.right[i, j]

proc symmetricEigen*(a: Matrix): tuple[values: seq[float64]; vectors: Matrix] =
  ## Cyclic Jacobi eigensolver for a symmetric matrix. Eigenvectors are the
  ## columns of `vectors`.
  doAssert a.rows == a.cols
  let n = a.rows
  var w = a
  var v = newMatrix(n, n)
  for i in 0..<n: v[i, i] = 1.0
  const maxSweeps = 100
  for sweep in 0..<maxSweeps:
    var off = 0.0
    var diag = 0.0
    for i in 0..<n:
      diag += w[i, i]*w[i, i]
      for j in i+1..<n: off += w[i, j]*w[i, j]
    if off <= (epsilon(float64)*epsilon(float64))*diag*1e-4 or off == 0.0: break
    for p in 0..<n-1:
      for q in p+1..<n:
        let apq = w[p, q]
        if apq == 0.0: continue
        let theta = (w[q, q] - w[p, p])/(2.0*apq)
        let t = (if theta >= 0.0: 1.0 else: -1.0)/(abs(theta) + sqrt(1.0 + theta*theta))
        let c = 1.0/sqrt(1.0 + t*t)
        let s = t*c
        for k in 0..<n:
          let wkp = w[k, p]
          let wkq = w[k, q]
          w[k, p] = c*wkp - s*wkq
          w[k, q] = s*wkp + c*wkq
        for k in 0..<n:
          let wpk = w[p, k]
          let wqk = w[q, k]
          w[p, k] = c*wpk - s*wqk
          w[q, k] = s*wpk + c*wqk
        for k in 0..<n:
          let vkp = v[k, p]
          let vkq = v[k, q]
          v[k, p] = c*vkp - s*vkq
          v[k, q] = s*vkp + c*vkq
  result.values = newSeq[float64](n)
  for i in 0..<n: result.values[i] = w[i, i]
  result.vectors = v

proc cholesky*(a: Matrix): Matrix =
  ## Lower-triangular L with a = L L^T. Raises ValueError if a is not
  ## numerically positive definite.
  doAssert a.rows == a.cols
  let n = a.rows
  result = newMatrix(n, n)
  for j in 0..<n:
    var s = a[j, j]
    for k in 0..<j: s -= result[j, k]*result[j, k]
    if not (s > 0.0): raise newException(ValueError, "matrix is not positive definite")
    let d = sqrt(s)
    result[j, j] = d
    for i in j+1..<n:
      var t = a[i, j]
      for k in 0..<j: t -= result[i, k]*result[j, k]
      result[i, j] = t/d

proc symmetricDefiniteEigen*(
    a, b: Matrix
  ): tuple[values: seq[float64]; vectors: Matrix] =
  ## Solves a y = lambda b y with a symmetric and b symmetric positive
  ## definite, through b = L L^T and the symmetric matrix L^-1 a L^-T.
  let n = a.rows
  let l = cholesky(b)
  # c = L^-1 a
  var c = newMatrix(n, n)
  for j in 0..<n:
    for i in 0..<n:
      var t = a[i, j]
      for k in 0..<i: t -= l[i, k]*c[k, j]
      c[i, j] = t/l[i, i]
  # m = c L^-T = (L^-1 c^T)^T; c is L^-1 a, so m = L^-1 a L^-T
  var m = newMatrix(n, n)
  for i in 0..<n:
    for j in 0..<n:
      var t = c[i, j]
      for k in 0..<j: t -= m[i, k]*l[j, k]
      m[i, j] = t/l[j, j]
  for i in 0..<n:
    for j in i+1..<n:
      let s = 0.5*(m[i, j] + m[j, i])
      m[i, j] = s
      m[j, i] = s
  let eig = symmetricEigen(m)
  # y = L^-T z
  var y = newMatrix(n, n)
  for col in 0..<n:
    for i in countdown(n-1, 0):
      var t = eig.vectors[i, col]
      for k in i+1..<n: t -= l[k, i]*y[k, col]
      y[i, col] = t/l[i, i]
  result.values = eig.values
  result.vectors = y

proc solveLinear*(a: Matrix; rhs: seq[float64]): seq[float64] =
  ## Gaussian elimination with column equilibration and partial pivoting.
  ## Raises ValueError for a numerically singular matrix.
  doAssert a.rows == a.cols and rhs.len == a.rows
  let n = a.rows
  var m = a
  var colScale = newSeq[float64](n)
  for j in 0..<n:
    var s = 0.0
    for i in 0..<n: s = max(s, abs(m[i, j]))
    if s == 0.0: raise newException(ValueError, "zero column")
    colScale[j] = s
    for i in 0..<n: m[i, j] = m[i, j]/s
  var b = rhs
  for k in 0..<n:
    var p = k
    for i in k+1..<n:
      if abs(m[i, k]) > abs(m[p, k]): p = i
    if m[p, k] == 0.0: raise newException(ValueError, "singular matrix")
    if p != k:
      for j in 0..<n: swap(m.data[k*n + j], m.data[p*n + j])
      swap(b[k], b[p])
    for i in k+1..<n:
      let factor = m[i, k]/m[k, k]
      if factor == 0.0: continue
      for j in k..<n: m[i, j] = m[i, j] - factor*m[k, j]
      b[i] -= factor*b[k]
  result = newSeq[float64](n)
  for i in countdown(n-1, 0):
    var t = b[i]
    for j in i+1..<n: t -= m[i, j]*result[j]
    result[i] = t/m[i, i]
  for j in 0..<n: result[j] /= colScale[j]
