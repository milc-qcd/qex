## HISQ-smeared staggered spectrum with Coulomb-gauge corner-wall sources
## Author: Xiao-Yong Jin
## Author: Curtis Taylor Peterson
##
## Sources: for each source time, 8 corner walls (sites of the time slice with x mod 2 = the corner)
## times nc colours, in Coulomb gauge. Measured per source time (spec/devspec.nim has the formulas):
##   point      the 20 time-local meson operators of Golterman (observables/nlStagMeson.nim), point
##              sink summed over the time slice: every taste of the pion and of the vector
##   wall       the same operators with both sink quarks summed over corner walls (with point: F_pi)
##   baryon     nucleon (even-site wall), nucleon_q (full wall) and Delta (Golterman-Smit) at the
##              cube origins, as MILC's nl_spectrum.c; the antiperiodic wrap sign is applied
##   goldstone  pi_05 with the sink projected to the momenta 2 pi n / L, |n|^2 <= goldstone-momenta
##              (complex; with zero-momentum sources the p != 0 parts average to zero but carry
##              the correlation with Fourier modes of other observables)
## Correlators are stored at sink times t0 + dt, dt = 0 ..< Nt.
##
## Estimator (GPU path). With the lowest nev eigenpairs of -D_eo D_oe (Chebyshev-filtered subspace
## iteration):
##   low     low-mode part of the propagators at every source time (no solves): C_LL(t0)
##   sloppy  float32 deflated solves to sloppy-tolerance at the source times S: C_S(t0)
##   exact   solves to exact-tolerance at the source times E (a subset of S): C_E(t0)
## and the all-mode-averaged correlator
##   C = mean_{all t0} C_LL + mean_{t0 in S} (C_S - C_LL) + mean_{t0 in E} (C_E - C_S),
## unbiased for any eigenvector accuracy and sloppy tolerance (these set only its variance). S is
## spaced evenly by Nt / |S| from an offset drawn per configuration (from the seed and the file
## name) unless spectrum.source-time fixes it. The output keeps the pieces per source time: C_LL at
## every t0 for the Goldstone momenta, at the times S for the rest, and its mean over all t0.
## Without eigenvectors there is no low piece and C = mean_S C_S + mean_E (C_E - C_S).
##
## Condensate: pbp = (m/V) Tr_e (m^2 - D_eo D_oe)^-1 = Tr (m + D)^-1 / (2V) (the normalization of
## the HMC's MEASpbp pbpe and pbpo) = the low-mode sum (exact) + complex Z2 noise on the even sites
## projected off the low modes (exact solves). The eigenvalues are in the output (Banks-Casher).
##
## Usage: alphasspec --json=input.json --configuration=a.lat[,b.lat,...] --output=out.json
##          [--device=gpu|cpu] [--ipc=0] [--gpu-aware-mpi=1] [--ranks-per-node=N]
## One rank per GPU (rank r of a node drives its GPU r; halos by IPC within a node, MPI between
## nodes). With several configurations, out.json becomes out_<configuration name>.json; an output
## that is a directory (or ends in /) gets spec_<configuration name>.json. Without
## --configuration a random gauge field is measured (tests). --device=cpu runs the original CPU
## code: exact solves at one source time, point mesons only.
##
## Input (all keys optional except lattice-geometry and spectrum.mass):
##   lattice-geometry, rank-geometry, simd-geometry
##   action: lepage (0), naik (1), unitary-projection {method, eps, maxiters}, as the HMC
##   solver: exact-tolerance (|b - M x| / |b|; default sqrt(minimum-squared-residual) = 1e-10),
##           sloppy-tolerance (1e-4), maximum-iterations (10000), verbosity (1)
##   coulomb-gauge-fix: eps (1e-8), relax (1.75): QEX's getGaugeFixTransform (on the GPU in the GPU
##                      path: spec/devgfix.nim)
##   spectrum: mass, source-time (fixed offset), sloppy-sources (4), exact-sources (1),
##             goldstone-momenta (1), seed (1)
##   deflation: eigenvectors (0: none), guard (max(16, nev/4)), chebyshev-degree ([20, 20000]:
##              the range of the adaptive filter degree),
##              tolerance (1e-10, of |H v - theta v| relative to the bound on |H|),
##              maximum-iterations (100)
##   condensate: sources (8; 0: no condensate)

import qex
import gauge/[gaugefix, hisqsmear]
import physics/[stagSolve]
import maths/[matproject]
import observables/[nlStagMeson]

import std/[os, times, tables]
import std/[parseopt, strutils, strformat]
import std/[json, sequtils]
import std/[math]

const gpuBackend {.strdefine: "gpu".} = ""   # -d:gpu=hip|cuda (spec/build.py)
when gpuBackend != "":
  import spec/[devfield, devstag, devsolve, deveigen, devspec, devgfix]

const
  DefaultCoulombGaugeFixEpsilon = 1e-8
  DefaultCoulombGaugeFixRelax = 1.75

const
  DefaultConjugateGradientTolerance = 1e-20
  DefaultConjugateGradientMaximumIterations = 10000
  DefaultConjugateGradientVerbosty = 1

const Corners = 8

let
  defaultInputs = %* {
    "lattice-geometry": [8,8,8,16], # lattice geometry
    #"rank-geometry": [1,1,2,2], # MPI rank geometry -- if not specified, guessed
    #"simd-geometry": [2,2,1,2], # SIMD (local) geometry -- if not specified, guessed
    "solver": {
      "minimum-squared-residual": DefaultConjugateGradientTolerance,
      "maximum-iterations": DefaultConjugateGradientMaximumIterations,
      "verbosity": DefaultConjugateGradientVerbosty
    },
    "coulomb-gauge-fix": { # specify gauge fixing information
      "eps": DefaultCoulombGaugeFixEpsilon, # stopping criterion for gauge fixing
      "relax": DefaultCoulombGaugeFixRelax # gauge fixing relaxation factor
    },
    "spectrum": {
      "mass": 0.1,
      "source-time": 0
    }
  }

# rephases links
proc rephase[U](u: seq[U]) =
  threads:
    u.setBC()
    threadBarrier()
    u.stagPhase()

# Reads command line information
proc readCMD: JsonNode =
  var cmd = initOptParser()
  result = parseJson("{}")
  while true:
    cmd.next()
    case cmd.kind:
      of cmdShortOption,cmdLongOption,cmdArgument:
        try: result[cmd.key] = %* parseInt(cmd.val)
        except ValueError:
          try: result[cmd.key] = %* parseFloat(cmd.val)
          except ValueError: result[cmd.key] = %* cmd.val
      of cmdEnd: break

# gets float or integer sequence from JsonNode object
proc getSeq[T](input: JsonNode, t: typedesc[T]): seq[T] =
  result = newSeq[T]()
  for elem in input.getElems():
    let telem = elem.getFloat().T
    result.add telem

# reads JSON file
proc readJSON(fn: string): JsonNode = fn.parseFile

# reads gauge configuration
proc readGauge[U](u: seq[U]; config: string) =
  if fileExists(config):
    if 0 != u.loadGauge(config): qexError "unable to read " & config
    else: discard
  else: qexError config & " does not exist"

# constructs lattice layout
proc newLayout(info: JsonNode): auto =
  let latLayout = info["lattice-geometry"].getSeq(int)
  result = case info.hasKey("rank-geometry")
    of true:
      case info.hasKey("simd-geometry"):
        of true:
          let rgeom = info["rank-geometry"].getSeq(int)
          let sgeom = info["simd-geometry"].getSeq(int)
          newLayout(latLayout, VLEN, rgeom, sgeom)
        of false: newLayout(latLayout, info["rank-geometry"].getSeq(int))
    of false: newLayout(latLayout)
  assert(latLayout.len == 4)

# value of key in section, or the default
proc opt(info: JsonNode; section, key: string; default: JsonNode): JsonNode =
  if info.hasKey(section) and info[section].hasKey(key): info[section][key] else: default

# the HISQ smearing of the ensemble (keys as the HMC's "action" section; the force cutoff "delta"
# concerns only the HMC force)
proc hisqOf(info: JsonNode): auto =
  let lepage = info.opt("action", "lepage", %0.0).getFloat()
  let naik = info.opt("action", "naik", %1.0).getFloat()
  var projection = CayleyHamilton
  var eps = epsilon(float64)
  var maxiters = 100
  if info.hasKey("action") and info["action"].hasKey("unitary-projection"):
    let up = info["action"]["unitary-projection"]
    if up.hasKey("method"):
      projection = case up["method"].getStr()
        of "cayley-hamilton": CayleyHamilton
        of "newton": Newton
        of "halley": Halley
        else:
          qexError "invalid unitary-projection method " & up["method"].getStr()
          CayleyHamilton
    if up.hasKey("eps"): eps = up["eps"].getFloat()
    if up.hasKey("maxiters"): maxiters = up["maxiters"].getInt()
  newHISQ(lepage, naik, reunitMethod = projection, reunitEps = eps, reunitMaxiters = maxiters)

# FNV-1a: a hash of a file name that does not change between Nim versions
proc fnv(s: string): uint64 =
  result = 0xcbf29ce484222325'u64
  for ch in s:
    result = (result xor uint64(ord(ch))) * 0x100000001b3'u64

# reads (or draws) and reunitarizes a configuration
proc loadConfiguration[G](config: string; g: G) =
  if config == "":
    g.random
  else:
    g.readGauge(config)
  threads:
    block:
      let d = g.checkSU
      echo "unitary deviation avg: ", d.avg, "  max: ", d.max
    threadBarrier()
    g.projectSU
    threadBarrier()
    block:
      let d = g.checkSU
      echo "new unitary deviation avg: ", d.avg, "  max: ", d.max
  g.echoPlaq

proc gaugeFixOptions(info: JsonNode): (float, float) =
  (info.opt("coulomb-gauge-fix", "eps", %DefaultCoulombGaugeFixEpsilon).getFloat(),
   info.opt("coulomb-gauge-fix", "relax", %DefaultCoulombGaugeFixRelax).getFloat())

# applies the gauge transformation tmat, rephases and smears
proc transformSmear[G](lo: auto; info: JsonNode; g, sg, sgl: G; tmat: auto; meta: JsonNode) =
  var fg = lo.newGauge
  fg.gaugeTransform(g, tmat)
  threads:
    for mu in 0..<g.len: g[mu] := fg[mu]
  g.rephase()
  let t1 = epochTime()
  discard info.hisqOf.smearGetForce(g, sg, sgl)
  meta["smearing-seconds"] = %(epochTime() - t1)

# reads, reunitarizes, Coulomb gauge fixes (QEX, CPU), rephases and smears a configuration
proc prepare[G](lo: auto; info: JsonNode; config: string; g, sg, sgl: G; meta: JsonNode) =
  loadConfiguration(config, g)
  let t0 = epochTime()
  var tmat = lo.ColorMatrix()
  threads: tmat := 1
  let (gfstop, gforf) = gaugeFixOptions(info)
  getGaugeFixTransform(tmat, g, @[0, 1, 2], gfstop, gforf, verb = 0)
  meta["coulomb-gauge-fix"] = %* {"eps": gfstop, "relax": gforf, "device": "cpu", "seconds": epochTime() - t0}
  echo "Coulomb gauge fixing (CPU): ", (epochTime() - t0).formatFloat(ffDecimal, 2), " s"
  transformSmear(lo, info, g, sg, sgl, tmat, meta)

#[ CPU path: the original program ]#

proc runCpu(info: JsonNode; lo: auto; configs: seq[string]; outputs: seq[string]) =
  let
    r2req = info.opt("solver", "minimum-squared-residual", %DefaultConjugateGradientTolerance).getFloat()
    maxits = info.opt("solver", "maximum-iterations", %DefaultConjugateGradientMaximumIterations).getInt()
    mass = info["spectrum"]["mass"].getFloat()
    srcT = info.opt("spectrum", "source-time", %0).getInt()
    nt = info["lattice-geometry"].getSeq(int)[^1]
    mesonOps = buildMesonOps()
    selection = [0, 1, 6, 7, 12, 13, 16, 17, 2, 3, 4, 5, 8, 9, 10, 11, 14, 15, 18, 19]
    names = ["pi_05", "pi_5", "pi_i5", "pi_ij", "pi_i", "pi_i0", "pi_I", "pi_0",
             "rho_i0", "rho_i", "rho_I", "rho_0", "rho_i5", "rho_ij", "rho_05", "rho_5",
             "rho_i*", "rho_0i*", "rho_i5*", "rho_ij*"]
  for ic, config in configs:
    var meta = newJObject()
    var g = lo.newGauge()
    var sg = lo.newGauge()
    var sgl = lo.newGauge()
    prepare(lo, info, config, g, sg, sgl, meta)
    let stag = newStag3(sg, sgl)
    var sp = initSolverParams()
    sp.r2req = r2req
    sp.maxits = maxits
    var
      props: array[Corners, typeof(lo.ColorVector)]
      corrs = newSeq[seq[float]](selection.len)
    for corner in 0..<Corners: props[corner] = lo.ColorVector()
    for n in 0..<selection.len: corrs[n].newSeq(nt)
    const colors = g[0][0].nrows
    for color in 0..<colors:
      for corner in 0..<Corners:
        var src = lo.ColorVector()
        threads:
          let cc = lo.coords
          src := 0
          threadBarrier()
          for i in src.sites:
            if cc[3][i] == srcT and
              (cc[0][i] and 1) == px(corner) and
              (cc[1][i] and 1) == py(corner) and
              (cc[2][i] and 1) == pz(corner):
              src{i}[color] := 1.0
        threads: props[corner] := 0
        stag.solve(props[corner], src, mass, sp)
      for n in 0..<selection.len:
        for term in mesonOps[selection[n]]:
          for forward in 0..<Corners:
            let
              backward = shiftIdx(forward, term.delta)
              base = [px(forward), py(forward), pz(forward), srcT]
            var tmp = lo.ColorVector()
            shiftAndRephase(tmp, props[backward], term.delta, 15 - term.phase, base)
            let corr = dotByTimeslice(props[forward], tmp)
            for t in 0..<nt: corrs[n][t] -= term.factor.float * corr[t]
    if outputs[ic] != "":
      var point = newJObject()
      for n in 0..<selection.len:
        var rel = newSeq[float](nt)
        for dt in 0..<nt: rel[dt] = corrs[n][(srcT + dt) mod nt]
        point[names[n]] = %[rel]
      var res = %* {"program": "alphasspec (CPU)", "configuration": config,
                    "lattice": info["lattice-geometry"], "mass": mass}
      for k, v in meta: res[k] = v
      res["exact"] = %* {"t0": [srcT], "point": point}
      if myRank == 0: writeFile(outputs[ic], $res)

#[ GPU path ]#

when gpuBackend != "":
  proc corrJson(cs: seq[Correlators]; goldstone = true): JsonNode =
    ## {t0: [...], point: {name: [t0][dt]}, wall: {...}, baryon: {...}, goldstone: {re, im: [t0][p][dt]}}
    result = newJObject()
    result["t0"] = %(cs.mapIt(it.t0))
    var point = newJObject()
    var wall = newJObject()
    for n, name in mesonNames:
      point[name] = %(cs.mapIt(it.point[n]))
      wall[name] = %(cs.mapIt(it.wall[n]))
    result["point"] = point
    result["wall"] = wall
    var bar = newJObject()
    if cs.len > 0 and cs[0].baryon.len == 3:
      for i, name in baryonNames: bar[name] = %(cs.mapIt(it.baryon[i]))
    result["baryon"] = bar
    if goldstone:
      result["goldstone"] = %* {"re": cs.mapIt(it.goldRe), "im": cs.mapIt(it.goldIm)}

  proc statsJson(st: SolveStats; tol: float): JsonNode =
    %* {"tolerance": tol, "solves": st.iterations.len, "iterations": st.iterations.foldl(a + b, 0),
        "max-iterations": (if st.iterations.len > 0: max(st.iterations) else: 0),
        "max-relres": (if st.relres.len > 0: max(st.relres) else: 0.0), "seconds": st.seconds}

  proc runGpu(info, cmd: JsonNode; lo: auto; configs: seq[string]; outputs: seq[string]) =
    let
      lat = info["lattice-geometry"].getSeq(int)
      nt = lat[^1]
      mass = info["spectrum"]["mass"].getFloat()
      legacyR2 = info.opt("solver", "minimum-squared-residual", %DefaultConjugateGradientTolerance).getFloat()
      exactTol = info.opt("solver", "exact-tolerance", %sqrt(legacyR2)).getFloat()
      sloppyTol = info.opt("solver", "sloppy-tolerance", %1e-4).getFloat()
      maxits = info.opt("solver", "maximum-iterations", %DefaultConjugateGradientMaximumIterations).getInt()
      verbosity = info.opt("solver", "verbosity", %DefaultConjugateGradientVerbosty).getInt()
      nS = info.opt("spectrum", "sloppy-sources", %4).getInt()
      nE = info.opt("spectrum", "exact-sources", %1).getInt()
      n2max = info.opt("spectrum", "goldstone-momenta", %1).getInt()
      seed = info.opt("spectrum", "seed", %1).getInt()
      nev = info.opt("deflation", "eigenvectors", %0).getInt()
      guard = info.opt("deflation", "guard", %max(16, nev div 4)).getInt()
      degrees = info.opt("deflation", "chebyshev-degree", %[20, 20000]).getSeq(int)
      eigTol = info.opt("deflation", "tolerance", %1e-10).getFloat()
      eigIts = info.opt("deflation", "maximum-iterations", %100).getInt()
      nNoise = info.opt("condensate", "sources", %8).getInt()
      ipc = not cmd.hasKey("ipc") or cmd["ipc"].getInt() != 0
      gpuAwareMpi = cmd.hasKey("gpu-aware-mpi") and cmd["gpu-aware-mpi"].getInt() != 0
      rpn = if cmd.hasKey("ranks-per-node"): cmd["ranks-per-node"].getInt() else: 0
      vol = float(lat.foldl(a*b, 1))
    if nE > nS and nS > 0: qexError "exact-sources must not exceed sloppy-sources"
    if nS > nt or nE > nt: qexError "more source times than time slices"
    let comm = newDevComm(rpn)
    echo "GPU backend ", gpuBackend, ": ", comm.size, " ranks, rank 0 on GPU ", comm.device, " (",
      gpuName(comm.device), "), ", comm.nodeSize, " ranks on its node, IPC ", ipc, ", GPU-aware MPI ", gpuAwareMpi
    let ctx = newEoContext(comm, lo, 3, ipc, gpuAwareMpi)
    for line in ctx.describeAll(): echo "GPU ", line
    let momenta = allMomenta(n2max)
    let ops = mesonOps()
    for ic, config in configs:
      let tStart = epochTime()
      echo "configuration ", (if config == "": "(random)" else: config)
      var meta = newJObject()
      var g = lo.newGauge()
      var sg = lo.newGauge()
      var sgl = lo.newGauge()
      # Coulomb gauge fixing on the GPU (QEX's algorithm, spec/devgfix.nim)
      loadConfiguration(config, g)
      block:
        let t0 = epochTime()
        var tmat = lo.ColorMatrix()
        let (gfstop, gforf) = gaugeFixOptions(info)
        let st = ctx.gaugeFix(g, [0, 1, 2], gfstop, gforf, tmat)
        meta["coulomb-gauge-fix"] = %* {"eps": gfstop, "relax": gforf, "device": "gpu",
                                        "iterations": st.iterations, "link-trace": st.linkTrace,
                                        "grad": st.grad, "seconds": epochTime() - t0}
        echo "Coulomb gauge fixing (GPU): ", st.iterations, " iterations, grad ",
          st.grad.formatFloat(ffScientific, 3), ", ", (epochTime() - t0).formatFloat(ffDecimal, 2), " s"
        transformSmear(lo, info, g, sg, sgl, tmat, meta)
      let op64 = newDevStag(ctx, float64, sg, sgl)
      let op32 = newDevStag(ctx, float32, sg, sgl)
      # CHECK: the GPU operator against QEX's on a Gaussian vector
      block:
        let stag = newStag3(sg, sgl)
        var rng = lo.newRNGField(RngMilc6, 987654321'u64)
        var x = lo.ColorVector()
        var y = lo.ColorVector()
        var z = lo.ColorVector()
        threads: x.gaussian(rng)
        var xe = newVecs[float64](ctx, 1)
        var xo = newVecs[float64](ctx, 1)
        var ye = newVecs[float64](ctx, 1)
        var yo = newVecs[float64](ctx, 1)
        ctx.uploadVector(xe, xo, 0, x)
        op64.apply(0, 1.0, xo, ctx.slots(0, 1), 1, ye, ctx.slots(0, 1))
        op64.apply(1, 1.0, xe, ctx.slots(0, 1), 1, yo, ctx.slots(0, 1))
        ctx.downloadVector(ye, yo, 0, y)
        var d, n: float
        threads:
          stag.D(z, x, 0.0)
          threadBarrier()
          let n0 = z.norm2
          z -= y
          let d0 = z.norm2
          threadMaster:
            d = d0
            n = n0
        echo "CHECK |D x (GPU) - D x (QEX stagD)| / |D x| = ", (sqrt(d/n)).formatFloat(ffScientific, 3)
        meta["check-operator"] = %sqrt(d/n)
        xe.free
        xo.free
        ye.free
        yo.free
      let solver = newSolver(ctx, op64, op32, mass)
      solver.maxIterations = maxits
      solver.verbose = verbosity
      let cc = newContractor(ctx, op64, momenta)
      var wbe = newVecs[float64](ctx, Corners)
      var wbo = newVecs[float64](ctx, Corners)
      var res = %* {"program": "alphasspec (GPU, " & gpuBackend & ")", "configuration": config,
                    "lattice": lat, "ranks": comm.size, "mass": mass,
                    "action": {"lepage": info.opt("action", "lepage", %0.0), "naik": info.opt("action", "naik", %1.0)},
                    "boundary": "antiperiodic in time",
                    "momenta": momenta, "operators": mesonNames, "baryons": baryonNames}
      for k, v in meta: res[k] = v

      # low modes
      var lm: LowModes = nil
      if nev > 0:
        var ep = EigenParams(nev: nev, guard: guard, degree: degrees[0], maxDegree: degrees[^1], tol: eigTol,
                             maxIterations: eigIts, seed: uint64(seed) xor fnv(config), verbose: verbosity)
        var es: EigenStats
        lm = op64.lowModes(ep, es)
        echo "eigensolver: ", nev, " pairs, ", es.iterations, " iterations, ", es.matvecs, " matvecs, ",
          es.seconds.formatFloat(ffDecimal, 1), " s; lambda^2 ", lm.lambda2[0].formatFloat(ffScientific, 4), " .. ",
          lm.lambda2[^1].formatFloat(ffScientific, 4)
        res["eigen"] = %* {"count": nev, "lambda2": lm.lambda2, "residual": lm.residual, "upper-bound": es.upper,
                           "iterations": es.iterations, "matvecs": es.matvecs, "seconds": es.seconds,
                           "tolerance": eigTol}
        solver.lm = lm

      # condensate
      if nNoise > 0:
        let t0c = epochTime()
        var st: SolveStats
        let (low, high) = cc.condensate(solver, lm, nNoise,
          (uint64(seed)*0x9E3779B97F4A7C15'u64) xor fnv(config), mass, vol, exactTol, wbe, wbo, st)
        let mean = high.foldl(a + b, 0.0)/float(high.len)
        echo "condensate: pbp = ", (low + mean).formatFloat(ffScientific, 6), " (low modes ",
          low.formatFloat(ffScientific, 6), ", ", nNoise, " noise sources)"
        res["condensate"] = %* {"pbp": low + mean, "low": low, "high": high, "sources": nNoise,
                                "solver": statsJson(st, exactTol), "seconds": epochTime() - t0c}

      # source times
      let offset = if info.hasKey("spectrum") and info["spectrum"].hasKey("source-time"):
                     info["spectrum"]["source-time"].getInt() mod nt
                   else: int(((uint64(seed)*0x9E3779B97F4A7C15'u64) xor fnv(config)) mod uint64(nt))
      var tS, tE: seq[int]
      for i in 0..<nS: tS.add (offset + (i*nt) div nS) mod nt
      if nS > 0:
        for i in 0..<nE: tE.add tS[(i*nS) div nE]
      else:
        for i in 0..<nE: tE.add (offset + (i*nt) div nE) mod nt
      res["source-times"] = %* {"offset": offset, "sloppy": tS, "exact": tE}
      echo "source times: sloppy ", tS, ", exact ", tE

      # low-mode averaging: every source time
      if lm != nil:
        let t0l = epochTime()
        let lw = cc.lowWalls(lm)
        var gold: seq[Correlators]
        var atS: seq[Correlators]
        var mean: Correlators
        for t0 in 0..<nt:
          var acc = cc.newAccum(t0)
          for c in 0..<devNc:
            cc.lowProps(lm, lw, mass, t0, c)
            cc.contractColour(acc, c)
          cc.finish(acc)
          let cr = acc.correlators(nt, ops)
          if t0 == 0: mean = cr
          else:
            for n in 0..<cr.point.len:
              for dt in 0..<nt:
                mean.point[n][dt] += cr.point[n][dt]
                mean.wall[n][dt] += cr.wall[n][dt]
            for i in 0..<cr.baryon.len:
              for dt in 0..<nt: mean.baryon[i][dt] += cr.baryon[i][dt]
          gold.add Correlators(t0: t0, goldRe: cr.goldRe, goldIm: cr.goldIm)
          if t0 in tS: atS.add cr
        for n in 0..<mean.point.len:
          for dt in 0..<nt:
            mean.point[n][dt] /= float(nt)
            mean.wall[n][dt] /= float(nt)
        for i in 0..<mean.baryon.len:
          for dt in 0..<nt: mean.baryon[i][dt] /= float(nt)
        var meanJ = corrJson(@[mean], goldstone = false)
        meanJ.delete("t0")
        for part in ["point", "wall", "baryon"]:
          var flat = newJObject()
          for k, v in meanJ[part].pairs: flat[k] = v[0]
          meanJ[part] = flat
        var goldJ = newJObject()
        goldJ["t0"] = %(gold.mapIt(it.t0))
        goldJ["re"] = %(gold.mapIt(it.goldRe))
        goldJ["im"] = %(gold.mapIt(it.goldIm))
        res["low"] = %* {"mean": meanJ, "goldstone": goldJ, "at-sloppy-times": corrJson(atS, goldstone = false),
                         "seconds": epochTime() - t0l}
        echo "low modes: ", nt, " source times in ", (epochTime() - t0l).formatFloat(ffDecimal, 1), " s"

      # all-mode averaging: sloppy at S, exact at E
      block:
        var sl, ex: seq[Correlators]
        var stS, stE: SolveStats
        let all = if nS > 0: tS else: tE
        for t0 in all:
          let isE = t0 in tE
          var accS = cc.newAccum(t0)
          var accE = cc.newAccum(t0)
          for c in 0..<devNc:
            if nS > 0:
              cc.solvedProps(solver, wbe, wbo, c, t0, sloppyTol, false, false, stS)
              cc.contractColour(accS, c)
            if isE:
              cc.solvedProps(solver, wbe, wbo, c, t0, exactTol, true, nS > 0, stE)
              cc.contractColour(accE, c, 1)
          if nS > 0:
            cc.finish(accS)
            sl.add accS.correlators(nt, ops)
          if isE:
            cc.finish(accE)
            ex.add accE.correlators(nt, ops)
        if nS > 0:
          res["sloppy"] = corrJson(sl)
          res["sloppy"]["solver"] = statsJson(stS, sloppyTol)
          echo "sloppy solves: ", stS.iterations.len, ", ", stS.iterations.foldl(a + b, 0), " iterations, max relres ",
            max(stS.relres).formatFloat(ffScientific, 2), ", ", stS.seconds.formatFloat(ffDecimal, 1), " s"
        if nE > 0:
          res["exact"] = corrJson(ex)
          res["exact"]["solver"] = statsJson(stE, exactTol)
          echo "exact solves: ", stE.iterations.len, ", ", stE.iterations.foldl(a + b, 0), " iterations, max relres ",
            max(stE.relres).formatFloat(ffScientific, 2), ", ", stE.seconds.formatFloat(ffDecimal, 1), " s"

      res["seconds"] = %(epochTime() - tStart)
      res["device-memory-peak-rank0-bytes"] = %devBytesPeak
      if outputs[ic] != "" and comm.rank == 0:
        writeFile(outputs[ic], $res)
        echo "wrote ", outputs[ic]
      echo "configuration done in ", (epochTime() - tStart).formatFloat(ffDecimal, 1), " s"
      cc.free
      solver.free
      op64.free
      op32.free
      wbe.free
      wbo.free
      if lm != nil:
        lm.vec.free

when isMainModule:
  qexInit()
  echo "rank ", myRank, "/", nRanks
  threads: echo "thread ", threadNum, "/", numThreads

  let cmd = readCMD()
  let info = if cmd.hasKey("json"): readJSON(cmd["json"].getStr()) else: defaultInputs
  let lo = info.newLayout()
  let configs = if cmd.hasKey("configuration"): cmd["configuration"].getStr().split(',') else: @[""]
  var outputs: seq[string]
  let output = if cmd.hasKey("output"): cmd["output"].getStr() else: ""
  for config in configs:
    let cname = if config == "": "random" else: splitFile(config).name.replace(".", "p")
    if output == "": outputs.add ""
    elif output.endsWith("/") or dirExists(output): outputs.add output / ("spec_" & cname & ".json")
    elif configs.len == 1: outputs.add output
    else:
      let (dir, name, ext) = splitFile(output)
      outputs.add dir / (name & "_" & cname & (if ext == "": ".json" else: ext))
  let device = if cmd.hasKey("device"): cmd["device"].getStr() else: (if gpuBackend != "": "gpu" else: "cpu")
  if device notin ["cpu", "gpu"]: qexError "--device must be cpu or gpu"
  if device == "gpu":
    when gpuBackend != "":
      runGpu(info, cmd, lo, configs, outputs)
    else:
      qexError "built without GPU support (build with spec/build.py) or run with --device=cpu"
  else:
    runCpu(info, lo, configs, outputs)
  qexFinalize()
