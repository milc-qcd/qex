include ../../src/alphas/hisqflowutils
import gaugemeasuregpu
qexInit()
let lo = newLayout(intSeqParam("lat", @[4,4,4,8]))
var g = lo.newGauge()
var rngState = newRNGField(RngMilc6,lo,271828.uint64)
threads: g.random rngState
let action = GaugeActionCoeffs(plaq:1.0)
let w = newGaugeFlowGpu(g,action)
let observer = newGaugeMeasurementsGpu(w)
for iteration in 0..<3:
  let tau = 0.01*iteration.float
  let actual = observer.measure(tau)
  let expected = g.flowMeasurements(1,tau)
  for key,value in expected:
    let error = abs(actual[key].getFloat()-value.getFloat())
    echo "CHECK gauge measurement ", iteration, " ", key, ": ", error
    doAssert error <= 1e-11 + 1e-10*abs(value.getFloat())
  for includeNaik in [true,false]:
    w.smear(includeNaik)
    var su = lo.newGauge()
    var sul = lo.newGauge()
    # CPU smearing leaves long links untouched when the Naik term is disabled.
    threads:
      for mu in 0..<4: sul[mu] := 0
    let hc = newHisq(0.0,if includeNaik: 1.0 else: 0.0)
    g.rephase()
    discard hc.smearGetForce(g,su,sul)
    g.rephase()
    var fu = lo.newGauge()
    var ful = lo.newGauge()
    w.downloadLinks(fu,ful)
    for mu in 0..<4:
      threads:
        fu[mu] -= su[mu]
        ful[mu] -= sul[mu]
    let error = sqrt((fu.norm2+ful.norm2)/max(1.0,su.norm2+sul.norm2))
    echo "CHECK measurement links includeNaik=", includeNaik, ": ", error, " fat_diff2=", fu.norm2, " long_diff2=", ful.norm2
    doAssert error < 1e-11
  for stage in 0..<3:
    w.gaugeForce()
    w.advance(stage,0.01)
  w.downloadGauge(g)
observer.free()
observer.free()
w.free()
doAssert dumpGpuMem().startsWith("GpuMem items: 0 "), dumpGpuMem()
echo "PASS: all 14 gauge observables and both measurement-link variants"
qexFinalize()
