## Checks of the Hasenbusch chain and rational (RHMC) factors of alphas.nim
##
## Usage (8^3x16 is enough):
##   rhmctest --json:FILE [--ensemble:NAME --start:N] [--iterations:K]
## With "gauge-start": "read" the configuration NAME_N.lat is read.
## Prints, on the configuration:
##   1. rationalCheck: heatbath/action consistency, f^n against the exact
##      factor, and a power-method estimate of the largest eigenvalue of A(0)
## Forces are checked with alphashmc itself (dH against step size, and the
## reversibility check).

import qex
import alphas
import json

qexInit()

let prompt = readCMD()

var hmc = newAlphasHMC: # no integrator needed
  if start == "read":
    let fn = prompt["ensemble"].getStr() & "_" & $(hisq.traj0)
    hisq.readGauge(fn & ".lat")

echo hmc.describeFactors()

let iterations = (if prompt.hasKey("iterations"): prompt["iterations"].getInt() else: 200)

hmc.smear()
hmc.rationalCheck(iterations)

qexFinalize()
