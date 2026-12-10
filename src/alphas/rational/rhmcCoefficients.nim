## Writes RHMC partial-fraction coefficients for
##
##   f(x) = prod_i (x + shift_i)^(power_i)   on [lambdaMin, lambdaMax],
##
## and for 1/f at the same degree, in the key layout of QEX's
## RemezCoefficients: r(x) = f0 + sum_k alpha_k/(x + beta_k) approximates f,
## and if0, ialpha, ibeta approximate 1/f. x is the eigenvalue variable of
## whatever operator the caller's spectral bounds describe.

import std/[json]
import std/[math]
import std/[os]
import std/[strutils]

import rationalMinimax

const usage = """rhmcCoefficients: best rational approximations for RHMC, double precision

Usage:
  rhmcCoefficients --lambda-min A --lambda-max B --factor SHIFT:POWER
                   [--factor SHIFT:POWER ...] (--degree N | --tolerance E)
                   [--output FILE] [--trace]

  f(x) = prod (x + SHIFT)^POWER on [A, B], 0 < A < B; POWER as p/q or a decimal.
  --degree N      type (N, N) for both f and 1/f
  --tolerance E   smallest N for which both f and 1/f meet relative error E

Examples:
  one fourth root, x^(-1/4):          --factor 0:-1/4
  Hasenbusch ratio ((x + d)/x)^(1/4): --factor d:1/4 --factor 0:-1/4
"""

type Factor = object
  shift: float64
  power: float64
  text: string

proc die(message: string) {.noreturn.} =
  stderr.writeLine "rhmcCoefficients: ", message
  quit 2

proc parsePower(text: string): float64 =
  try:
    let parts = text.split('/')
    case parts.len
    of 1: parseFloat(parts[0])
    of 2: parseFloat(parts[0])/parseFloat(parts[1])
    else: die("bad power '" & text & "'")
  except ValueError:
    die("bad power '" & text & "'")

proc parseFactor(text: string): Factor =
  let colon = text.find(':')
  if colon < 0: die("--factor needs SHIFT:POWER, received '" & text & "'")
  try:
    result.shift = parseFloat(text[0..<colon])
  except ValueError:
    die("bad shift in '" & text & "'")
  result.power = parsePower(text[colon+1..^1])
  result.text = text[colon+1..^1]

proc fractionsJson(p: PartialFractions): tuple[c0: JsonNode; residues, shifts: JsonNode] =
  result.c0 = %p.constant
  result.residues = newJArray()
  result.shifts = newJArray()
  for k in 0..<p.residues.len:
    result.residues.add %p.residues[k]
    result.shifts.add %p.shifts[k]

proc main =
  var lo, hi = NaN
  var factors: seq[Factor]
  var degree = 0
  var tolerance = NaN
  var output = ""
  var options = defaultOptions()
  let args = commandLineParams()
  var i = 0
  proc next(name: string): string =
    inc i
    if i >= args.len: die(name & " needs a value")
    args[i]
  while i < args.len:
    let arg = args[i]
    try:
      case arg
      of "--lambda-min": lo = parseFloat(next(arg))
      of "--lambda-max": hi = parseFloat(next(arg))
      of "--factor": factors.add parseFactor(next(arg))
      of "--degree": degree = parseInt(next(arg))
      of "--tolerance": tolerance = parseFloat(next(arg))
      of "--output": output = next(arg)
      of "--trace": options.trace = true
      of "--help", "-h":
        echo usage
        quit 0
      else: die("unknown option '" & arg & "'\n" & usage)
    except ValueError:
      die("bad value for " & arg)
    inc i
  if lo.isNaN or hi.isNaN: die("--lambda-min and --lambda-max are required")
  if not (lo > 0.0 and hi > lo): die("need 0 < lambda-min < lambda-max")
  if factors.len == 0: die("at least one --factor is required")
  for fac in factors:
    if not (lo + fac.shift > 0.0): die("x + shift must stay positive on the interval")
  if (degree > 0) == (not tolerance.isNaN): die("give exactly one of --degree and --tolerance")

  let fs = factors
  let f: TargetFunction = proc(x: float64): float64 =
    result = 1.0
    for fac in fs: result *= pow(x + fac.shift, fac.power)
  let g: TargetFunction = proc(x: float64): float64 = 1.0/f(x)

  var forward, inverse: Approximation
  try:
    if degree > 0:
      forward = minimax(f, lo, hi, degree, options)
      inverse = minimax(g, lo, hi, degree, options)
    else:
      forward = minimaxForTolerance(f, lo, hi, tolerance, options = options)
      inverse = minimaxForTolerance(g, lo, hi, tolerance, options = options)
      degree = max(forward.degree, inverse.degree)
      if forward.degree < degree: forward = minimax(f, lo, hi, degree, options)
      if inverse.degree < degree: inverse = minimax(g, lo, hi, degree, options)
  except MinimaxError as err:
    die(err.msg)

  var description = ""
  for fac in factors:
    if description.len > 0: description.add " * "
    description.add "(x + " & $fac.shift & ")^(" & fac.text & ")"
  var factorList = newJArray()
  for fac in factors:
    factorList.add %*{"shift": fac.shift, "power": fac.power}
  let fw = fractionsJson(forward.fractions)
  let iv = fractionsJson(inverse.fractions)
  let doc = %*{
    "function": description,
    "form": "f(x) ~ f0 + sum_k alpha[k]/(x + beta[k]); 1/f(x) ~ if0 + sum_k ialpha[k]/(x + ibeta[k])",
    "factors": factorList,
    "lambdaMin": lo,
    "lambdaMax": hi,
    "degree": degree,
    "f0": fw.c0, "alpha": fw.residues, "beta": fw.shifts,
    "if0": iv.c0, "ialpha": iv.residues, "ibeta": iv.shifts,
    "maxRelativeError": forward.auditError,
    "bestPossibleErrorAtLeast": forward.levelledError,
    "inverseMaxRelativeError": inverse.auditError,
    "inverseBestPossibleErrorAtLeast": inverse.levelledError,
    "roundingFloor": forward.roundingFloor,
    "inverseRoundingFloor": inverse.roundingFloor,
    "method": "AAA-Lawson start, barycentric Remez, partial fractions fitted and levelled; double precision"
  }
  let text = doc.pretty & "\n"
  if output.len > 0: writeFile(output, text)
  else: stdout.write text
  stderr.writeLine "degree ", degree, ": max relative error ", forward.auditError,
    " (f), ", inverse.auditError, " (1/f)"

main()
