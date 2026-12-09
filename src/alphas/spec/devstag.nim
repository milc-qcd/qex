## Even-odd staggered / HISQ operator on GPUs: one GPU per MPI rank, many ranks per node, many nodes.
##
## The sites are split by parity (so the even-even Schur complement used by the solver and the
## eigensolver touches each site once), and the precision is a type parameter (float64 and float32
## operators share one context, so a mixed-precision solver needs one set of halo buffers).
##
## Operator. QEX's staggered D (physics/stagD: D(r, x, m) gives r = m x + D x):
##
##   D x(n) = (1/2) sum_mu [ F_mu(n) x(n+mu) - F_mu(n-mu)^dag x(n-mu)
##                         + N_mu(n) x(n+3mu) - N_mu(n-3mu)^dag x(n-3mu) ],
##
## with the fermion links F (HISQ: fat links) and the Naik links N (HISQ only), the staggered
## phases and boundary signs already in them. Both hops change the parity, so D maps even sites to
## odd ones (D_oe) and odd to even (D_eo); D is anti-Hermitian, D_oe^dag = -D_eo.
##
## Ranks and halos (as devdirac). The lattice is split over the ranks as QEX's layout splits it;
## each rank's GPU holds the sites of its QEX rank. Ranks are grouped into nodes by host name; rank
## r of a node drives GPU r of the node. Halos (depth 3 for HISQ, 1 for one-link staggered and for
## link-free shifts) go to neighbours on the same node by CUDA/HIP inter-process memory and to other
## nodes by MPI (pinned host staging, or device memory with GPU-aware MPI); ghost buffers are double
## buffered. Every local extent must be even (so local and global parity agree) and at least 4
## with Naik links (so a three-hop wraps at most once).
##
## Data layout (complex numbers as interleaved (re, im) pairs of T; h = half index, see below):
##   vectors      [slot][colour][h]                one parity; a slot is Nc Vh complex numbers,
##                                                 a BLAS column of length Nc Vh
##   links F, N   [parity][mu][a Nc + b][h]        colour matrix row a, column b
##   ghost links  [e][layer j < k][face half fh]   per output parity and mu, links of x - k mu
##   ghosts       [slot][colour][layer][face half] per mu and side
## Sites are numbered lexicographically, x fastest, i = sum_mu x_mu st_mu; the site of parity p
## with i >> 1 = h is the half index h of parity p (one site of each parity in every pair 2h, 2h+1,
## since L_0 is even). Faces of mu are numbered lexicographically in the other three directions,
## and a face site of given parity has face half index f >> 1. With t slowest, the sites of one
## parity in local time slice t are the half indices t V3h ..< (t+1) V3h.
##
## Sources go through the kernels in batches of up to `batch` (-d:specBatch=N, default 4), so each
## link read serves every source of the batch.

import qex
import comms/mpi
import std/strutils
import devfield
export devfield

const
  devNc* {.intdefine: "nc".} = getDefaultNc()   ## colours, as QEX's -d:nc
  batch* {.intdefine: "specBatch".} = 4          ## sources per kernel launch
  ncc* = devNc*devNc
  nq* = 2*devNc            ## reals per colour vector
  nm* = 2*devNc*devNc      ## reals per colour matrix

type
  EoGeom* = object
    ## Local block of one rank, as kernels see it.
    L*, st*, Fh*: array[4, int]        ## extents, site strides, face sites of one parity per layer
    fst*: array[4, array[4, int]]      ## fst[mu][nu]: stride of x_nu in the face index of mu
    split*: array[4, bool]             ## direction mu is split over ranks
    V*, Vh*, V3h*, depth*: int         ## local volume, half volume, half time-slice volume, halo depth

  Ghosts*[T] = array[4, array[2, DevArray[T]]]   ## [mu][0: from the -mu neighbour, 1: from +mu]

  DevComm* = object
    world*, node*: MPI_Comm
    rank*, size*, nodeRank*, nodeSize*, nodeId*, device*: int

  Neighbour = object
    rank: int                          ## world rank
    onNode, ipcSend, ipcRecv: bool     ## same node; we write its ghost by IPC; it writes ours
    remote: array[2, DevArray[float64]]  ## its ghost buffer (per buffer parity) that we write

  EoContext* = ref object
    ## Geometry, neighbours and halo buffers, shared by the operators of every precision.
    comm*: DevComm
    geom*: EoGeom
    origin*, rankGeom*, physGeom*: array[4, int]
    nbr: array[4, array[2, Neighbour]]
    ghost: array[2, Ghosts[float64]]   ## [buffer parity], raw storage
    sendBuf: array[4, array[2, DevArray[float64]]]
    hostSend, hostRecv: array[4, array[2, HostArray[float64]]]
    ghostWords: array[4, int]          ## float64 words per ghost buffer of mu
    gpuAwareMpi*, nodeBarrier*: bool
    count: int                         ## halo exchanges so far (selects the buffer parity)
    sitePar*: seq[int8]                ## QEX local site -> parity
    siteHalf*: seq[int32]              ## QEX local site -> half index
    red*: DevArray[float64]            ## per-site partial sums, [slot][h], batch slots

  DevStag*[T] = ref object
    ## The operator in precision T.
    ctx*: EoContext
    fat*, lng*: DevArray[T]            ## F and N (lng empty unless hisq)
    fatG*, lngG*: array[2, array[4, DevArray[T]]]  ## ghost links [output parity][mu]
    hisq*: bool

template toGpu*(x: EoGeom): untyped = x
template getGpu*(x: EoGeom, g: EoGeom): untyped = g
template fromGpu*(x: EoGeom, g: EoGeom) = discard

proc mpiCheck*(code: cint, what: string) =
  if code != 0: qexError "MPI " & what & " failed: " & $code

proc view*[T](x: DevArray[float64]): DevArray[T] =
  ## The words of x as an array of T.
  DevArray[T](p: cast[ptr UncheckedArray[T]](x.p), n: x.n * sizeof(float64) div sizeof(T))

# ----------------------------------------------------------------------------- communicators

proc MPI_Get_processor_name(name: cstring, len: ptr cint): cint {.importc, header: "mpi.h".}

proc newDevComm*(ranksPerNode = 0): DevComm =
  ## World and node communicators; selects this rank's GPU. The ranks of a node are those with the
  ## same host name (MPI_COMM_TYPE_SHARED is not used: under some launchers, e.g. srun with PMIx,
  ## MPI does not learn which ranks share a node and puts every rank on a node of its own).
  ## ranksPerNode > 0 splits each node into groups of that many consecutive ranks (to run the
  ## inter-node code path on one machine); the GPU is still chosen by the rank within the host.
  result.world = MPI_COMM_WORLD
  var r, s: cint
  mpiCheck(MPI_Comm_rank(MPI_COMM_WORLD, addr r), "Comm_rank")
  mpiCheck(MPI_Comm_size(MPI_COMM_WORLD, addr s), "Comm_size")
  result.rank = r
  result.size = s
  const width = 256
  var name = newString(1024)
  var nlen: cint
  mpiCheck(MPI_Get_processor_name(name.cstring, addr nlen), "Get_processor_name")
  var mine = newString(width)
  for i in 0..<min(nlen.int, width - 1): mine[i] = name[i]
  var all = newString(width*s.int)
  mpiCheck(MPI_Allgather(addr mine[0], width, MPI_CHAR, addr all[0], width, MPI_CHAR, MPI_COMM_WORLD), "Allgather")
  var host = r.int   # lowest world rank on this host
  for q in 0..<s.int:
    if all[q*width ..< (q+1)*width] == mine:
      host = q
      break
  var hostComm: MPI_Comm
  mpiCheck(MPI_Comm_split(MPI_COMM_WORLD, cint host, r, addr hostComm), "Comm_split")
  var sr: cint
  mpiCheck(MPI_Comm_rank(hostComm, addr sr), "Comm_rank")
  let ndev = gpuDeviceCount()
  if ndev < 1: qexError "no GPU visible to rank " & $r
  result.device = sr.int mod ndev
  gpuSelect(result.device)
  if ranksPerNode > 0:
    mpiCheck(MPI_Comm_split(hostComm, cint(sr.int div ranksPerNode), sr, addr result.node), "Comm_split")
  else:
    result.node = hostComm
  var nr, ns: cint
  mpiCheck(MPI_Comm_rank(result.node, addr nr), "Comm_rank")
  mpiCheck(MPI_Comm_size(result.node, addr ns), "Comm_size")
  result.nodeRank = nr
  result.nodeSize = ns
  var leader: cint
  mpiCheck(MPI_Allreduce(addr r, addr leader, 1, MPI_INT, MPI_MIN, result.node), "Allreduce")
  result.nodeId = leader

proc allgatherInts(c: DevComm, mine: openArray[int]): seq[seq[int]] =
  var send = newSeq[cint](mine.len)
  for i, v in mine: send[i] = cint v
  var recv = newSeq[cint](mine.len * c.size)
  mpiCheck(MPI_Allgather(addr send[0], cint mine.len, MPI_INT, addr recv[0], cint mine.len, MPI_INT, c.world), "Allgather")
  result = newSeq[seq[int]](c.size)
  for r in 0..<c.size:
    for i in 0..<mine.len: result[r].add recv[r*mine.len + i].int

proc sumAll*(c: DevComm, x: var seq[float64]) =
  ## Sum over all ranks, in place.
  if x.len == 0: return
  var r = newSeq[float64](x.len)
  mpiCheck(MPI_Allreduce(addr x[0], addr r[0], cint x.len, MPI_DOUBLE, MPI_SUM, c.world), "Allreduce")
  x = r

proc maxAll*(c: DevComm, x: float64): float64 =
  var a = x
  mpiCheck(MPI_Allreduce(addr a, addr result, 1, MPI_DOUBLE, MPI_MAX, c.world), "Allreduce")

proc bcast*(c: DevComm, x: var seq[float64]) =
  ## x from rank 0 to every rank (same length everywhere).
  if x.len == 0: return
  mpiCheck(MPI_Bcast(addr x[0], cint x.len, MPI_DOUBLE, 0, c.world), "Bcast")

proc maxAllInt(c: DevComm, comm: MPI_Comm, x: int): int =
  var a = cint x
  var r: cint
  mpiCheck(MPI_Allreduce(addr a, addr r, 1, MPI_INT, MPI_MAX, comm), "Allreduce")
  r.int

# ----------------------------------------------------------------------------- kernel building blocks
#
# Kernel bodies call these templates with every runtime value as an argument (devfield: values
# used only inside a template are not captured); the module constants stay compile time, so the
# batch and colour loops unroll and the accumulators live in registers.

template siteCoords*(g, h, p, x: untyped): untyped =
  ## Local coordinates of the site of parity p with half index h; returns its lexicographic index.
  (block:
    var r = 2*h
    x[0] = r mod g.L[0]
    r = r div g.L[0]
    x[1] = r mod g.L[1]
    r = r div g.L[1]
    x[2] = r mod g.L[2]
    x[3] = r div g.L[2]
    let fix = (p + x[1] + x[2] + x[3]) and 1
    x[0] += fix
    2*h + fix)

template faceHalf*(g, x, mu: untyped): untyped =
  ## Face half index of the site x in the faces of mu.
  (block:
    var f = 0
    for nu in 0..3:
      if nu != mu: f += x[nu]*g.fst[mu][nu]
    f shr 1)

template faceSite*(g, mu, xm, fh, s: untyped): untyped =
  ## Half index of the site of parity s in layer x_mu = xm with face half index fh.
  (block:
    var f = 2*fh
    var x {.noinit.}: array[4, int]
    x[mu] = xm
    var first = -1
    var q = xm
    for nu in 0..3:
      if nu != mu:
        x[nu] = f mod g.L[nu]
        f = f div g.L[nu]
        q += x[nu]
        if first < 0: first = nu
    x[first] += (q + s) and 1
    var i = 0
    for nu in 0..3: i += x[nu]*g.st[nu]
    i shr 1)

template mulAdd*(acc, u, v: untyped) =
  ## acc += u v
  for a in 0..<devNc:
    var re = acc[2*a]
    var im = acc[2*a+1]
    for b in 0..<devNc:
      let ur = u[2*(a*devNc+b)]
      let ui = u[2*(a*devNc+b)+1]
      re += ur*v[2*b] - ui*v[2*b+1]
      im += ur*v[2*b+1] + ui*v[2*b]
    acc[2*a] = re
    acc[2*a+1] = im

template adjMulSub*(acc, u, v: untyped) =
  ## acc -= u^dag v
  for a in 0..<devNc:
    var re = acc[2*a]
    var im = acc[2*a+1]
    for b in 0..<devNc:
      let ur = u[2*(b*devNc+a)]
      let ui = u[2*(b*devNc+a)+1]
      re -= ur*v[2*b] + ui*v[2*b+1]
      im -= ur*v[2*b+1] - ui*v[2*b]
    acc[2*a] = re
    acc[2*a+1] = im

template loadVec*(v, src, off, Vh, h: untyped) =
  for c in 0..<devNc:
    let j = off + (c*Vh + h)*2
    v[2*c] = src[j]
    v[2*c+1] = src[j+1]

template loadGhost*(v, gh, b, d, layer, F, fh: untyped) =
  for c in 0..<devNc:
    let j = (((b*devNc + c)*d + layer)*F + fh)*2
    v[2*c] = gh[j]
    v[2*c+1] = gh[j+1]

template hopInto(acc, g, x, i, h, p, gh, vin, xoff, nb, mu: untyped; k: static int; lnk, lnkG: untyped) =
  ## acc[b] += L_mu(x) v(x + k mu) - L_mu(x - k mu)^dag v(x - k mu), L = lnk, at the site x of
  ## parity p (half index h, lexicographic i); v of parity 1 - p, ghosts of depth g.depth.
  block:
    let xm = x[mu]
    let s = 1 - p
    var u {.noinit.}: array[nm, typeof(acc[0][0])]
    var v {.noinit.}: array[nq, typeof(acc[0][0])]
    for e in 0..<ncc:
      let li = (((p*4 + mu)*ncc + e)*g.Vh + h)*2
      u[2*e] = lnk[li]
      u[2*e+1] = lnk[li+1]
    let yf = xm + k
    if yf < g.L[mu] or not g.split[mu]:
      let iy = if yf < g.L[mu]: i + k*g.st[mu] else: i + (k - g.L[mu])*g.st[mu]
      let hy = iy shr 1
      for b in 0..<batch:
        if b < nb:
          loadVec(v, vin, xoff[b], g.Vh, hy)
          mulAdd(acc[b], u, v)
    else:
      let fh = faceHalf(g, x, mu)
      for b in 0..<batch:
        if b < nb:
          loadGhost(v, gh[mu][1], b, g.depth, yf - g.L[mu], g.Fh[mu], fh)
          mulAdd(acc[b], u, v)
    let yb = xm - k
    if yb >= 0 or not g.split[mu]:
      let iy = if yb >= 0: i - k*g.st[mu] else: i + (g.L[mu] - k)*g.st[mu]
      let hy = iy shr 1
      for e in 0..<ncc:
        let li = (((s*4 + mu)*ncc + e)*g.Vh + hy)*2
        u[2*e] = lnk[li]
        u[2*e+1] = lnk[li+1]
      for b in 0..<batch:
        if b < nb:
          loadVec(v, vin, xoff[b], g.Vh, hy)
          adjMulSub(acc[b], u, v)
    else:
      let fh = faceHalf(g, x, mu)
      for e in 0..<ncc:
        let li = ((e*k + xm)*g.Fh[mu] + fh)*2
        u[2*e] = lnkG[li]
        u[2*e+1] = lnkG[li+1]
      for b in 0..<batch:
        if b < nb:
          loadGhost(v, gh[mu][0], b, g.depth, yb + g.depth, g.Fh[mu], fh)
          adjMulSub(acc[b], u, v)

template siteOp(h: int; p, g, fat, lng, fatG, lngG, hisq, gh, vin, xoff, nb, cD, y1, y1off, c1, y2, y2off, c2,
                outv, ooff, red, dot: untyped) =
  ## out[b] = cD D v[b] + c1 y1[b] + c2 y2[b] at the site of parity p, half index h (c1, c2 = 0:
  ## y1, y2 not read). dot = 1: red[b][h] = Re<y1[b], out[b]> at the site; dot = 2: |out[b]|^2.
  var x {.noinit.}: array[4, int]
  let i = siteCoords(g, h, p, x)
  var acc {.noinit.}: array[batch, array[nq, typeof(cD)]]
  for b in 0..<batch:
    for q in 0..<nq: acc[b][q] = typeof(cD)(0)
  for mu in 0..3:
    hopInto(acc, g, x, i, h, p, gh, vin, xoff, nb, mu, 1, fat, fatG[mu])
    if hisq:
      hopInto(acc, g, x, i, h, p, gh, vin, xoff, nb, mu, 3, lng, lngG[mu])
  let half = typeof(cD)(0.5)*cD
  for b in 0..<batch:
    if b < nb:
      var d = 0.0
      for c in 0..<devNc:
        for r in 0..1:
          var o = half*acc[b][2*c+r]
          let j1 = y1off[b] + (c*g.Vh + h)*2 + r
          if c1 != typeof(cD)(0): o += c1*y1[j1]
          if c2 != typeof(cD)(0): o += c2*y2[y2off[b] + (c*g.Vh + h)*2 + r]
          outv[ooff[b] + (c*g.Vh + h)*2 + r] = o
          if dot == 1: d += float64(y1[j1])*float64(o)
          elif dot == 2: d += float64(o)*float64(o)
      if dot != 0: red[b*g.Vh + h] = d

template sitePack(t: int; g, mu, dir, s, d, v, xoff, nb, dst: untyped) =
  ## Halo element t (layer t div Fh, face half t mod Fh) of the parity-s vectors v: dir 0 sends
  ## the layers x_mu = 0 ..< d to the -mu neighbour, dir 1 the layers L - d ..< L to +mu.
  let F = g.Fh[mu]
  let j = t div F
  let fh = t mod F
  let xm = if dir == 0: j else: g.L[mu] - d + j
  let hs = faceSite(g, mu, xm, fh, s)
  for b in 0..<batch:
    if b < nb:
      for c in 0..<devNc:
        let si = xoff[b] + (c*g.Vh + hs)*2
        let di = (((b*devNc + c)*d + j)*F + fh)*2
        dst[di] = v[si]
        dst[di+1] = v[si+1]

# ----------------------------------------------------------------------------- setup

proc newEoContext*(comm: DevComm; lo: Layout; depth: int; ipc = true; gpuAwareMpi = false): EoContext =
  ## Geometry and halo buffers for QEX layout lo; depth = the largest halo depth used (3 for HISQ).
  if lo.nDim != 4: qexError "the GPU spectrum needs four dimensions"
  if lo.nranks != comm.size:
    qexError "QEX layout has " & $lo.nranks & " ranks, MPI world " & $comm.size
  result = EoContext(comm: comm, gpuAwareMpi: gpuAwareMpi)
  var g: EoGeom
  g.depth = depth
  g.V = 1
  for mu in 0..3:
    g.L[mu] = lo.localGeom[mu]
    result.rankGeom[mu] = lo.rankGeom[mu]
    result.physGeom[mu] = lo.physGeom[mu]
    g.split[mu] = lo.rankGeom[mu] > 1
    g.st[mu] = g.V
    g.V *= g.L[mu]
    if (g.L[mu] and 1) != 0:
      qexError "local extent " & $g.L[mu] & " in direction " & $mu & " is odd"
    if g.L[mu] < max(2, depth + (depth and 1)):
      qexError "local extent " & $g.L[mu] & " in direction " & $mu & " is below " & $(depth + (depth and 1))
  g.Vh = g.V div 2
  g.V3h = g.L[0]*g.L[1]*g.L[2] div 2
  for mu in 0..3:
    g.Fh[mu] = g.V div g.L[mu] div 2
    var s = 1
    for nu in 0..3:
      if nu != mu:
        g.fst[mu][nu] = s
        s *= g.L[nu]
  if g.V > high(int32): qexError "local volume too large for one GPU"
  result.geom = g

  # QEX local site -> (parity, half index), and this rank's origin
  if lo.nSites != g.V: qexError "QEX local sites " & $lo.nSites & " != local volume " & $g.V
  result.sitePar = newSeq[int8](lo.nSites)
  result.siteHalf = newSeq[int32](lo.nSites)
  var mn = [high(int), high(int), high(int), high(int)]
  for s in 0..<lo.nSites:
    var c: array[4, cint]
    lo.coord(c, s)
    for mu in 0..3: mn[mu] = min(mn[mu], c[mu].int)
  result.origin = mn
  for s in 0..<lo.nSites:
    var c: array[4, cint]
    lo.coord(c, s)
    var i = 0
    var p = 0
    for mu in 0..3:
      i += (c[mu].int - mn[mu])*g.st[mu]
      p += c[mu].int
    result.sitePar[s] = int8(p and 1)
    result.siteHalf[s] = int32(i shr 1)
  for mu in 0..3:
    if (mn[mu] and 1) != 0: qexError "rank origin " & $mn & " has an odd coordinate"

  # neighbours from everybody's origin and node
  let all = comm.allgatherInts([mn[0], mn[1], mn[2], mn[3], comm.nodeId])
  let geom = lo.physGeom
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      var want = mn
      want[mu] = (mn[mu] + (if dir == 1: g.L[mu] else: geom[mu] - g.L[mu])) mod geom[mu]
      var found = -1
      for r in 0..<comm.size:
        if all[r][0..3] == @want: found = r
      if found < 0: qexError "no neighbour in direction " & $mu & " " & $dir
      result.nbr[mu][dir].rank = found
      result.nbr[mu][dir].onNode = all[found][4] == comm.nodeId

  # ghost buffers (sized for float64), MPI buffers
  for mu in 0..3:
    result.ghostWords[mu] = batch*nq*depth*g.Fh[mu]
  for bp in 0..1:
    for mu in 0..3:
      if g.split[mu]:
        for gi in 0..1: result.ghost[bp][mu][gi] = newDevArray[float64](result.ghostWords[mu])
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      result.sendBuf[mu][dir] = newDevArray[float64](result.ghostWords[mu])

  # inter-process memory with the neighbours on this node
  let tagHandle = 1000
  let tagFlag = 2000
  var reqs: seq[MPI_Request]
  var handles: array[4, array[2, array[2, IpcHandle]]]       # [mu][dir][buffer parity] received
  var mine: array[4, array[2, array[2, IpcHandle]]]          # [mu][ghost][buffer parity] sent
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      let n = result.nbr[mu][dir]
      if not (ipc and n.onNode): continue
      var req: MPI_Request
      # the neighbour in direction dir writes our ghost dir; we write its ghost 1 - dir
      for bp in 0..1: mine[mu][dir][bp] = ipcHandle(result.ghost[bp][mu][dir])
      mpiCheck(MPI_Isend(addr mine[mu][dir], cint sizeof(mine[mu][dir]), MPI_BYTE, cint n.rank,
                         cint(tagHandle + 2*mu + dir), comm.world, addr req), "Isend")
      reqs.add req
      mpiCheck(MPI_Irecv(addr handles[mu][dir], cint sizeof(handles[mu][dir]), MPI_BYTE, cint n.rank,
                         cint(tagHandle + 2*mu + 1 - dir), comm.world, addr req), "Irecv")
      reqs.add req
  if reqs.len > 0:
    mpiCheck(MPI_Waitall(cint reqs.len, addr reqs[0], MPI_STATUSES_IGNORE), "Waitall")
  reqs.setLen 0
  var okSend, okRecv: array[4, array[2, cint]]
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      if not (ipc and result.nbr[mu][dir].onNode): continue
      var ok = true
      for bp in 0..1:
        var okp: bool
        result.nbr[mu][dir].remote[bp] = ipcOpen[float64](handles[mu][dir][bp], result.ghostWords[mu], okp)
        ok = ok and okp
      okSend[mu][dir] = cint ok
      var req: MPI_Request
      mpiCheck(MPI_Isend(addr okSend[mu][dir], 1, MPI_INT, cint result.nbr[mu][dir].rank,
                         cint(tagFlag + 2*mu + dir), comm.world, addr req), "Isend")
      reqs.add req
      mpiCheck(MPI_Irecv(addr okRecv[mu][dir], 1, MPI_INT, cint result.nbr[mu][dir].rank,
                         cint(tagFlag + 2*mu + 1 - dir), comm.world, addr req), "Irecv")
      reqs.add req
  if reqs.len > 0:
    mpiCheck(MPI_Waitall(cint reqs.len, addr reqs[0], MPI_STATUSES_IGNORE), "Waitall")
  var anyIpc = 0
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      if not (ipc and result.nbr[mu][dir].onNode): continue
      result.nbr[mu][dir].ipcSend = okSend[mu][dir] != 0
      result.nbr[mu][dir].ipcRecv = okRecv[mu][dir] != 0
      if result.nbr[mu][dir].ipcSend or result.nbr[mu][dir].ipcRecv: anyIpc = 1
      if not result.nbr[mu][dir].ipcSend:
        for bp in 0..1: result.nbr[mu][dir].remote[bp].ipcClose
  result.nodeBarrier = comm.maxAllInt(comm.node, anyIpc) != 0

  if not gpuAwareMpi:
    for mu in 0..3:
      if not g.split[mu]: continue
      for dir in 0..1:
        if not result.nbr[mu][dir].ipcSend: result.hostSend[mu][dir] = newHostArray[float64](result.ghostWords[mu])
        if not result.nbr[mu][dir].ipcRecv: result.hostRecv[mu][dir] = newHostArray[float64](result.ghostWords[mu])
  result.red = newDevArray[float64](batch*g.Vh)

proc free*(ctx: EoContext) =
  ## Unmaps the neighbours' memory and frees the halo buffers (collective over the world).
  mpiCheck(MPI_Barrier(ctx.comm.world), "Barrier")
  for mu in 0..3:
    for dir in 0..1:
      for bp in 0..1: ctx.nbr[mu][dir].remote[bp].ipcClose
  mpiCheck(MPI_Barrier(ctx.comm.world), "Barrier")
  for bp in 0..1:
    for mu in 0..3:
      for gi in 0..1: ctx.ghost[bp][mu][gi].free
  for mu in 0..3:
    for dir in 0..1:
      ctx.sendBuf[mu][dir].free
      ctx.hostSend[mu][dir].free
      ctx.hostRecv[mu][dir].free
  ctx.red.free

proc describe*(ctx: EoContext): string =
  ## One line per rank: node, GPU, block, halo paths.
  let g = ctx.geom
  var paths: seq[string]
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      let n = ctx.nbr[mu][dir]
      let how = if n.ipcSend and n.ipcRecv: "ipc" elif n.onNode: "node-mpi" else: "mpi"
      paths.add $mu & (if dir == 0: "-" else: "+") & ":" & $n.rank & "/" & how
  "rank " & $ctx.comm.rank & " node " & $ctx.comm.nodeId & "." & $ctx.comm.nodeRank & " gpu " &
    $ctx.comm.device & " origin " & $ctx.origin & " block " & $g.L & " halos " & paths.join(" ")

proc describeAll*(ctx: EoContext): seq[string] =
  ## describe() of every rank, in rank order, on every rank.
  const width = 1024
  var mine = newString(width)
  let d = ctx.describe()
  for i in 0..<min(d.len, width - 1): mine[i] = d[i]
  var all = newString(width*ctx.comm.size)
  mpiCheck(MPI_Allgather(addr mine[0], width, MPI_CHAR, addr all[0], width, MPI_CHAR, ctx.comm.world), "Allgather")
  for r in 0..<ctx.comm.size:
    result.add $cast[cstring](addr all[r*width])

# ----------------------------------------------------------------------------- halo exchange

proc pack[T](ctx: EoContext; mu, dir, s, d: int; v: DevArray[T]; xoff: array[batch, int]; nb: int;
             dst: DevArray[T]) =
  let g = ctx.geom
  devFor(d*g.Fh[mu], t):
    sitePack(t, g, mu, dir, s, d, v, xoff, nb, dst)

proc exchange*[T](ctx: EoContext; v: DevArray[T]; xoff: array[batch, int]; nb, s, d: int; only = -1): Ghosts[T] =
  ## Fills the ghosts (depth d) of the parity-s vectors v[xoff[b]], b < nb, and returns them; with
  ## only >= 0, those of direction `only` alone (every rank must pass the same value).
  let bp = ctx.count and 1
  inc ctx.count
  let g = ctx.geom
  if d > g.depth: qexError "halo depth " & $d & " exceeds the context's " & $g.depth
  var reqs: seq[MPI_Request]
  var staged: seq[(int, int, int)]
  for mu in 0..3:
    if not g.split[mu] or (only >= 0 and mu != only): continue
    let bytes = nb*nq*d*g.Fh[mu]*sizeof(T)
    for gi in 0..1:
      let n = ctx.nbr[mu][gi]
      if n.ipcRecv: continue
      let buf = if ctx.gpuAwareMpi: pointer(ctx.ghost[bp][mu][gi].p) else: pointer(ctx.hostRecv[mu][gi].p)
      var req: MPI_Request
      mpiCheck(MPI_Irecv(buf, cint bytes, MPI_BYTE, cint n.rank, cint(2*mu + gi), ctx.comm.world, addr req), "Irecv")
      reqs.add req
      if not ctx.gpuAwareMpi: staged.add (mu, gi, bytes)
  for mu in 0..3:
    if not g.split[mu] or (only >= 0 and mu != only): continue
    for dir in 0..1:
      let n = ctx.nbr[mu][dir]
      let dst = if n.ipcSend: view[T](n.remote[bp]) else: view[T](ctx.sendBuf[mu][dir])
      ctx.pack(mu, dir, s, d, v, xoff, nb, dst)
  devSync()
  for mu in 0..3:
    if not g.split[mu] or (only >= 0 and mu != only): continue
    let bytes = nb*nq*d*g.Fh[mu]*sizeof(T)
    for dir in 0..1:
      let n = ctx.nbr[mu][dir]
      if n.ipcSend: continue
      var buf = pointer(ctx.sendBuf[mu][dir].p)
      if not ctx.gpuAwareMpi:
        copyBytesD2H(ctx.hostSend[mu][dir].p, ctx.sendBuf[mu][dir].p, bytes)
        buf = ctx.hostSend[mu][dir].p
      var req: MPI_Request
      # what we send down lands in the neighbour's ghost 1, what we send up in its ghost 0
      mpiCheck(MPI_Isend(buf, cint bytes, MPI_BYTE, cint n.rank, cint(2*mu + 1 - dir), ctx.comm.world, addr req), "Isend")
      reqs.add req
  if reqs.len > 0:
    mpiCheck(MPI_Waitall(cint reqs.len, addr reqs[0], MPI_STATUSES_IGNORE), "Waitall")
  for (mu, gi, bytes) in staged:
    copyBytesH2D(ctx.ghost[bp][mu][gi].p, ctx.hostRecv[mu][gi].p, bytes)
  if ctx.nodeBarrier:
    mpiCheck(MPI_Barrier(ctx.comm.node), "Barrier")
  for mu in 0..3:
    for gi in 0..1:
      if g.split[mu] and (only < 0 or mu == only): result[mu][gi] = view[T](ctx.ghost[bp][mu][gi])

# ----------------------------------------------------------------------------- vectors

proc vecLen*(ctx: EoContext): int = nq*ctx.geom.Vh
  ## reals per vector (one parity)

proc slots*(ctx: EoContext; first, nb: int): array[batch, int] =
  ## Offsets of the vectors first ..< first + nb of a block (consecutive slots).
  for b in 0..<min(nb, batch): result[b] = (first + b)*ctx.vecLen

proc newVecs*[T](ctx: EoContext; n: int): DevArray[T] =
  ## n vectors of one parity, zeroed.
  result = newDevArray[T](n*ctx.vecLen)
  result.zero

proc uploadVector*[T, F](ctx: EoContext; even, odd: DevArray[T]; k: int; src: F) =
  ## Slot k of even and odd = the QEX colour vector field src.
  let Vh = ctx.geom.Vh
  var be = newSeq[T](nq*Vh)
  var bo = newSeq[T](nq*Vh)
  let pe = cast[ptr UncheckedArray[T]](addr be[0])
  let po = cast[ptr UncheckedArray[T]](addr bo[0])
  let par = cast[ptr UncheckedArray[int8]](addr ctx.sitePar[0])
  let hal = cast[ptr UncheckedArray[int32]](addr ctx.siteHalf[0])
  threads:
    for s in src.sites:
      let h = hal[s].int
      let dst = if par[s] == 0: pe else: po
      var v {.noinit.}: DColorVector
      v := src{s}
      for c in 0..<devNc:
        dst[(c*Vh + h)*2] = T(v[c].re)
        dst[(c*Vh + h)*2 + 1] = T(v[c].im)
  even.toDevice(be, k*nq*Vh)
  odd.toDevice(bo, k*nq*Vh)

proc downloadVector*[T, F](ctx: EoContext; even, odd: DevArray[T]; k: int; dst: F) =
  ## The QEX colour vector field dst = slot k of even and odd (single threaded, since a site write
  ## can touch a SIMD block that other sites share).
  let Vh = ctx.geom.Vh
  var be = newSeq[T](nq*Vh)
  var bo = newSeq[T](nq*Vh)
  be.toHost(even, k*nq*Vh)
  bo.toHost(odd, k*nq*Vh)
  for s in 0..<ctx.sitePar.len:
    let h = ctx.siteHalf[s].int
    var v {.noinit.}: DColorVector
    for c in 0..<devNc:
      if ctx.sitePar[s] == 0:
        v[c] := newComplex(float64(be[(c*Vh + h)*2]), float64(be[(c*Vh + h)*2 + 1]))
      else:
        v[c] := newComplex(float64(bo[(c*Vh + h)*2]), float64(bo[(c*Vh + h)*2 + 1]))
    dst{s} := v

# ----------------------------------------------------------------------------- operator setup

proc uploadField*[G](ctx: EoContext; T: typedesc; src: seq[G]): DevArray[T] =
  ## [p][mu][e][h] from the QEX matrix fields src[mu].
  let Vh = ctx.geom.Vh
  var buf = newSeq[T](2*4*ncc*2*Vh)
  let bp = cast[ptr UncheckedArray[T]](addr buf[0])
  let par = cast[ptr UncheckedArray[int8]](addr ctx.sitePar[0])
  let hal = cast[ptr UncheckedArray[int32]](addr ctx.siteHalf[0])
  for mu in 0..3:
    let f = src[mu]
    threads:
      for s in f.sites:
        let h = hal[s].int
        let p = par[s].int
        var m {.noinit.}: DColorMatrix
        m := f{s}
        for a in 0..<devNc:
          for b in 0..<devNc:
            let j = (((p*4 + mu)*ncc + a*devNc + b)*Vh + h)*2
            bp[j] = T(m[a,b].re)
            bp[j+1] = T(m[a,b].im)
  result = newDevArray[T](buf.len)
  result.toDevice buf

proc uploadGhostLinks*[G](ctx: EoContext; T: typedesc; src: seq[G]; k: int): array[2, array[4, DevArray[T]]] =
  ## For each split mu and output parity p: [e][j][fh] = src_mu(x - k mu) at the local sites x of
  ## parity p with x_mu = j < k (face half index fh): the links the backward hops take from the -mu
  ## neighbour.
  let g = ctx.geom
  var t = src[0].newOneOf()
  let par = cast[ptr UncheckedArray[int8]](addr ctx.sitePar[0])
  let hal = cast[ptr UncheckedArray[int32]](addr ctx.siteHalf[0])
  for mu in 0..3:
    if not g.split[mu]: continue
    let sm = src[mu]
    threads:
      shift(t, mu, -k, sm)
    let F = g.Fh[mu]
    var buf = [newSeq[T](ncc*k*F*2), newSeq[T](ncc*k*F*2)]
    let b0 = cast[ptr UncheckedArray[T]](addr buf[0][0])
    let b1 = cast[ptr UncheckedArray[T]](addr buf[1][0])
    threads:
      for s in t.sites:
        let p = par[s].int
        var x {.noinit.}: array[4, int]
        discard siteCoords(g, hal[s].int, p, x)
        let j = x[mu]
        if j < k:
          let fh = faceHalf(g, x, mu)
          let dst = if p == 0: b0 else: b1
          var m {.noinit.}: DColorMatrix
          m := t{s}
          for a in 0..<devNc:
            for b in 0..<devNc:
              let e = a*devNc + b
              dst[((e*k + j)*F + fh)*2] = T(m[a,b].re)
              dst[((e*k + j)*F + fh)*2 + 1] = T(m[a,b].im)
    for p in 0..1:
      result[p][mu] = newDevArray[T](buf[p].len)
      result[p][mu].toDevice buf[p]

proc newDevStag*[G](ctx: EoContext; T: typedesc; fl, ll: seq[G]): DevStag[T] =
  ## The operator in precision T from the QEX fermion links fl (phases and boundary signs in) and
  ## Naik links ll (empty for one-link staggered).
  result = DevStag[T](ctx: ctx, hisq: ll.len > 0)
  if result.hisq and ctx.geom.depth < 3: qexError "Naik links need a context of halo depth 3"
  if ctx.geom.depth != (if result.hisq: 3 else: 1):
    qexError "the operator's halo depth must equal the context's"
  result.fat = uploadField(ctx, T, fl)
  result.fatG = uploadGhostLinks(ctx, T, fl, 1)
  if result.hisq:
    result.lng = uploadField(ctx, T, ll)
    result.lngG = uploadGhostLinks(ctx, T, ll, 3)

proc free*[T](op: DevStag[T]) =
  op.fat.free
  op.lng.free
  for p in 0..1:
    for mu in 0..3:
      op.fatG[p][mu].free
      op.lngG[p][mu].free

# ----------------------------------------------------------------------------- operator application

proc apply*[T](op: DevStag[T]; p: int; cD: T; vin: DevArray[T]; xoff: array[batch, int]; nb: int;
               outv: DevArray[T]; ooff: array[batch, int];
               y1: DevArray[T]; y1off: array[batch, int]; c1: T;
               y2: DevArray[T]; y2off: array[batch, int]; c2: T; dot: int) =
  ## out = cD D_{p,1-p} v + c1 y1 + c2 y2 on parity p, for the nb vectors at the given offsets;
  ## dot = 1 or 2 leaves Re<y1, out> or |out|^2 per site in ctx.red ([b][h]).
  let ctx = op.ctx
  let gh = ctx.exchange(vin, xoff, nb, 1 - p, ctx.geom.depth)
  let g = ctx.geom
  let fat = op.fat
  let lng = op.lng
  let fatG = op.fatG[p]
  let lngG = op.lngG[p]
  let hisq = op.hisq
  let red = ctx.red
  devFor(g.Vh, h):
    siteOp(h, p, g, fat, lng, fatG, lngG, hisq, gh, vin, xoff, nb, cD, y1, y1off, c1, y2, y2off, c2,
           outv, ooff, red, dot)

proc reduceSlots*(ctx: EoContext; nb: int): seq[float64] =
  ## Sums over all sites of all ranks of ctx.red's first nb slots.
  result = segmentSums(ctx.red, 0, nb, ctx.geom.Vh)
  ctx.comm.sumAll(result)

proc apply*[T](op: DevStag[T]; p: int; cD: T; vin: DevArray[T]; xoff: array[batch, int]; nb: int;
               outv: DevArray[T]; ooff: array[batch, int]) =
  ## out = cD D_{p,1-p} v on parity p.
  var none: DevArray[T]
  var zoff: array[batch, int]
  op.apply(p, cD, vin, xoff, nb, outv, ooff, none, zoff, T(0), none, zoff, T(0), 0)
