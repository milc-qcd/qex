## GPU gauge fixing (devgfix) against QEX's getGaugeFixTransform on a random gauge field (links near
## the identity by default), for Coulomb (directions 0, 1, 2) and Landau (0 ..< 4) gauge: the fixed
## links' link trace, the final gradient, the transformation's unitarity, and the transformations
## themselves. The iterations agree with QEX's to rounding until the gradient falls below gstop; the
## line search that follows (QEX's gfLineMin) takes its step from a second difference of three
## nearly equal link traces, so the summation order (GPU or CPU, threads, ranks) moves those steps:
## the two transformations then agree to the precision of the maximum they converge to, ~sqrt(gstop)
## (1e-11 .. 2e-7 seen for gstop 1e-8 .. 1e-14), and the iteration counts can differ by a few.
##
## Usage: tgfix [--lat=8,8,8,16] [--seed=N] [--warm=0.3 (0: Haar random links)] [--gstop=1e-10]
##        [--orf=1.75] [--ipc=0] [--ranks-per-node=N] [--rank-geom=2,1,1,1 [--simd-geom=...]]
## Run with any number of MPI ranks; every check prints PASS/FAIL.

import qex
import gauge/gaugefix
import std/[strutils, parseopt, sequtils, times]
import devstag, devgfix

var failures = 0

proc report(name: string; err, tol: float) =
  let ok = err <= tol
  if not ok: inc failures
  echo (if ok: "PASS " else: "FAIL "), name, ": ", err.formatFloat(ffScientific, 3), " (tolerance ",
    tol.formatFloat(ffScientific, 1), ")"

qexInit()
var lat = @[8, 8, 8, 16]
var seed = 23
var ipc = true
var rpn = 0
var warmth = 0.3
var gstop = 1e-10
var orf = 1.75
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
    of "gstop": gstop = cmd.val.parseFloat
    of "orf": orf = cmd.val.parseFloat
    of "rank-geom": rgeom = cmd.val.split(',').mapIt(it.parseInt)
    of "simd-geom": sgeom = cmd.val.split(',').mapIt(it.parseInt)
    else: discard
  of cmdArgument: discard
  of cmdEnd: break

let lo = if sgeom.len == 4: newLayout(lat, VLEN, rgeom, sgeom)
         elif rgeom.len == 4: newLayout(lat, rgeom)
         else: newLayout(lat)
var u = lo.newGauge
var rng = lo.newRNGField(RngMilc6, seed.uint64)
if warmth > 0:
  u.warm(warmth, rng)
else:
  threads:
    u.random(rng)

let comm = newDevComm(rpn)
let ctx = newEoContext(comm, lo, 3, ipc)   # depth 3, as alphasspec's context
for line in ctx.describeAll():
  echo "GPU ", line

for (name, dirs) in [("Coulomb", @[0, 1, 2]), ("Landau", @[0, 1, 2, 3])]:
  echo "---- ", name, " gauge, gstop ", gstop, ", orf ", orf
  var tq = lo.ColorMatrix()
  threads: tq := 1
  let t0 = epochTime()
  getGaugeFixTransform(tq, u, dirs, gstop, orf, verb = 0)
  let tQex = epochTime() - t0
  var tg = lo.ColorMatrix()
  let st = ctx.gaugeFix(u, dirs, gstop, orf, tg)
  echo "QEX ", tQex.formatFloat(ffDecimal, 3), " s; GPU ", st.iterations, " iterations, ",
    st.seconds.formatFloat(ffDecimal, 3), " s"
  var d, n, du: float
  var e = lo.ColorMatrix()
  var w = lo.ColorMatrix()
  threads:
    e := tg - tq
    w := tg.adj*tg
    threadBarrier()
    w -= 1
    threadBarrier()
    let n0 = tq.norm2
    let d0 = e.norm2
    let du0 = w.norm2
    threadMaster:
      (d, n, du) = (d0, n0, du0)
  report(name & ": |t (GPU) - t (QEX)| / |t|, tolerance 10 sqrt(gstop)", sqrt(d/n), 10.0*sqrt(gstop))
  report(name & ": |t^dag t - 1| / |t| (GPU)", sqrt(du/n), 1e-13)
  var fq = lo.newGauge
  fq.gaugeTransform(u, tq)
  let lq = fq.linkTrace(dirs)
  report(name & ": link trace |GPU - QEX(t_QEX)| / QEX(t_QEX)", abs(st.linkTrace - lq)/abs(lq), 1e-12)
  report(name & ": final grad (GPU) <= gstop", st.grad/gstop, 1.0)

if failures > 0: echo "FAILED ", failures, " checks"
else: echo "ALL PASSED"
qexFinalize()
