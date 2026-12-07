## Device gauge observables on the final thin links of a completed RK step.
## Only compact Polyakov-line segments and scalar reductions cross host memory.
import qex, gaugeflowgpu
import std/[json, math]
export gaugeflowgpu

type GaugeMeasurementsGpu*[G,E,F,P] = ref object
  gauge*: G
  exchanges: seq[E]
  clover: seq[F]
  paths: seq[DevicePaths]
  lineSites: seq[seq[int32]]
  lineLocal, lineRecv, lineProduct: seq[seq[P]]
  nextRank, previousRank: array[4,int]
  sums: GpuSum[array[5,float]]
  lineSum: GpuSum[array[2,float]]
  closed: bool

proc newGaugeMeasurementsGpu*(gauge: GaugeFlowGpu): auto =
  let lo = gauge.thin[0].field.l
  let hl = gauge.thin[0].layout
  type E = typeof(newDeviceHaloExchange(gauge.thin[0], default(HaloMap[typeof(lo)])))
  type P = evalType(gauge.thin[0].field{0})
  var w: GaugeMeasurementsGpu[typeof(gauge),E,typeof(gauge.thin[0].field),P]
  new w
  w.gauge = gauge
  var offsets: array[4,seq[array[4,int32]]]
  for mu in 1..<4:
    for nu in 0..<mu:
      let base = @[-int32(mu+1),-int32(nu+1),int32(mu+1),int32(nu+1)]
      var paths: seq[GaugePath]
      for start in 0..<4:
        var steps: seq[int32]
        var position: array[4,int32]
        for k in 0..<4:
          let step = base[(start+k) mod 4]
          steps.add step
          let axis = abs(step).int-1
          if step < 0: dec position[axis]
          if position notin offsets[axis]: offsets[axis].add position
          if step > 0: inc position[axis]
        paths.add path(steps,0.25)
      w.paths.add devicePaths(paths)
      let f = gauge.thin[0].field.newOneOf
      f.resident()
      w.clover.add f
  shallow(w.clover)
  for mu in 0..<4:
    w.exchanges.add newDeviceHaloExchange(gauge.thin[mu],hl.makeHaloMap(getDefaultComm(),offsets[mu]))
    let length = lo.localGeom[mu]
    let count = lo.nSites div length
    var indices = newSeq[int32](lo.nSites)
    for i in 0..<lo.nSites:
      var plane, stride: int
      stride = 1
      for nu in 0..<4:
        if nu != mu:
          plane += (lo.coords[nu][i].int mod lo.localGeom[nu])*stride
          stride *= lo.localGeom[nu]
      indices[plane*length + lo.coords[mu][i].int mod length] = i.int32
    shallow(indices)
    indices.gpuFlagsExcl {gmCpuWrite,gmGpuWrite}
    indices.gpuFlagsIncl {gmCpuWriteOnce}
    w.lineSites.add indices
    var local, incoming, product: seq[P]
    local = newSeq[P](count)
    incoming = newSeq[P](count)
    product = newSeq[P](count)
    shallow(local); shallow(incoming); shallow(product)
    # The local segments are downloaded once, then relayed around the rank ring.
    local.gpuFlagsExcl {gmCpuWrite,gmGpuRead}
    incoming.gpuFlagsExcl {gmCpuWrite,gmGpuWrite}
    product.gpuFlagsExcl {gmCpuRead,gmCpuWrite}
    w.lineLocal.add local
    w.lineRecv.add incoming
    w.lineProduct.add product
    var origin: array[4,int]
    for nu in 0..<4:
      origin[nu] = (lo.coords[nu][0].int div lo.localGeom[nu])*lo.localGeom[nu]
    let coordinate = origin[mu]
    origin[mu] = (coordinate+length) mod lo.physGeom[mu]
    w.nextRank[mu] = lo.rankIndex(origin).rank
    origin[mu] = (coordinate-length+lo.physGeom[mu]) mod lo.physGeom[mu]
    w.previousRank[mu] = lo.rankIndex(origin).rank
  w.sums = newGpuSum[array[5,float]](lo.nSites)
  w.lineSum = newGpuSum[array[2,float]](lo.nSites)
  result = w

proc measurePolyakovGpu(w: GaugeMeasurementsGpu; mu: int): array[2,float] =
  let lo = w.gauge.thin[0].field.l
  let length = lo.localGeom[mu]
  let count = lo.nSites div length
  var link = w.gauge.thin[mu].field
  var indices = w.lineSites[mu]
  var local = w.lineLocal[mu]
  var incoming = w.lineRecv[mu]
  var product = w.lineProduct[mu]
  local.gpuFlagsIncl {gmCpuRead,gmGpuWrite}
  local.gpuFlagsExcl {gmCpuWrite,gmGpuRead}
  product.gpuFlagsIncl {gmGpuWrite}
  onFlowGpu(count):
    for i in gpuRange(count):
      var line {.noinit.}: typeof(load1(link[scalarSite(0)]))
      line := 1
      for k in 0..<length:
        let next = line*link[scalarSite(indices[i*length+k])]
        line := next
      local[i] := line
      product[i] := line
  let comm = getDefaultComm()
  for step in 1..<lo.rankGeom[mu]:
    comm.pushRecv(w.nextRank[mu],addr incoming[0],count*sizeof(incoming[0]))
    comm.pushSend(w.previousRank[mu],addr local[0],count*sizeof(local[0]))
    comm.waitRecvs(1)
    comm.waitSends(1)
    incoming.gpuFlagsExcl {gmCpuRead,gmGpuWrite,gmCpuWrite}
    # The buffers swap roles: a former output-only buffer must allow uploads.
    incoming.gpuFlagsIncl {gmCpuWriteOnce,gmGpuRead}
    onFlowGpu(count):
      for i in gpuRange(count):
        let next = product[i]*incoming[i]
        product[i] := next
    swap(local,incoming)
  var gs = w.lineSum
  onFlowGpu(count):
    var value: array[2,float]
    for i in gpuRange(count):
      let tr = product[i].trace
      value[0] += tr.re
      value[1] += tr.im
    gs.reduce(value)
  result = gs.value
  comm.allReduce(addr result[0],2)
  # Each physical transverse line occurs once per rank along mu; trace is cyclic.
  let normalization = 1.0 / (3.0 * float(lo.physVol div length))
  for k in 0..<2: result[k] *= normalization

proc measure*(w: GaugeMeasurementsGpu; tau: float; loop = 1): JsonNode =
  doAssert not w.closed
  if loop != 1:
    qexError "GPU gauge measurements currently require loops=1; use --measurements=cpu for improved clover loops"
  let lo = w.gauge.thin[0].field.l
  let n = lo.nSites
  for mu in 0..<4: w.exchanges[mu].exchange(w.gauge.thin[mu])
  for k in 0..<6: evaluatePaths(w.clover[k],w.gauge.thin,w.paths[k])
  var f = w.clover
  var gs = w.sums
  for k in 0..<6: f[k].gpuFlagsIncl {gmGpuWrite}
  onFlowGpu(n):
    var value: array[5,float]
    for i in gpuRange(n):
      let s = scalarSite(i)
      for k in 0..<6:
        let sector = if k < 3: 0 else: 1
        var field = load1(f[k][s])
        value[sector] += field.trace.re
        field.projectTAH()
        f[k][s] := field
        value[2+sector] += redot(field.adj,field).simdSum
      value[4] += redot(f[0][s].adj,f[5][s]).simdSum -
                  redot(f[1][s].adj,f[4][s]).simdSum +
                  redot(f[2][s].adj,f[3][s]).simdSum
    gs.reduce(value)
  var values = gs.value
  getDefaultComm().allReduce(addr values[0],5)
  let volume = lo.physVol.float
  let ss = values[0]/(3.0*volume)
  let st = values[1]/(3.0*volume)
  let es = -values[2]/volume
  let et = -values[3]/volume
  let q = -values[4]/(4.0*PI*PI)
  var poly: array[4,array[2,float]]
  for mu in 0..<4:
    let line = w.measurePolyakovGpu(mu)
    poly[mu][0] = line[0]
    poly[mu][1] = line[1]
  result = %* {
    "flow-time":tau,"plaquette":0.5*(ss+st),"clover":es+et,
    "t2E-plaquette":6.0*tau*tau*(6.0-ss-st),"t2E-clover":tau*tau*(es+et),
    "t2E-spacelike-plaquette":6.0*tau*tau*(3.0-ss),
    "t2E-timelike-plaquette":6.0*tau*tau*(3.0-st),
    "t2E-spacelike-clover":tau*tau*es,"t2E-timelike-clover":tau*tau*et,
    "topological-charge":q,
    "Re(spacelike-Polyakov-loop)":poly[0][0]+poly[1][0]+poly[2][0],
    "Im(spacelike-Polyakov-loop)":poly[0][1]+poly[1][1]+poly[2][1],
    "Re(timelike-Polyakov-loop)":3.0*poly[3][0],
    "Im(timelike-Polyakov-loop)":3.0*poly[3][1]}

proc free*(w: GaugeMeasurementsGpu) =
  if w.closed: return
  for ex in w.exchanges: ex.free()
  for f in w.clover: freeGpuMem(addr f[0])
  if w.clover.len > 0: freeGpuMem(unsafeAddr w.clover[0])
  for paths in w.paths: paths.free()
  for indices in w.lineSites: freeGpuMem(unsafeAddr indices[0])
  for collection in [w.lineLocal,w.lineRecv,w.lineProduct]:
    for buffer in collection: freeGpuMem(unsafeAddr buffer[0])
  w.sums.freeGpuSum()
  w.lineSum.freeGpuSum()
  w.closed = true
