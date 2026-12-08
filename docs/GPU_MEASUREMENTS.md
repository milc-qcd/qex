# Gauge measurements on the flow device

`hisqflow --measurements=gpu` uses device kernels for the plaquette, four
Polyakov loops, clover energy and topological charge, and for HISQ links used
by contractions. This is the default in `-d:hisqFlowGpu` builds.
`--measurements=cpu` retains the previous host measurement implementation.
Source generation, the Dirac operator, flow integration, and channel definitions
are unchanged. The CPU fallback build can exercise the same kernels on CPU.

The device observer currently implements `loops=1`. Use `--measurements=cpu`
for improved clover loops. CPU-only builds without `hisqFlowGpu` also retain the
host default. Numerical and timing results record `measurement-backend` and
`measurement_backend`, respectively.

The observer reads the final unphased thin links after each complete RK step.
It averages four cyclic plaquettes per plane and applies the same traceless
anti-Hermitian projection and normalization as `flowMeasurements`. Spatial
and temporal components remain separate. Polyakov lines use device segment
products, a ring of compact host-staged MPI messages in each direction, and
device matrix multiplication and trace reduction. Only transverse-plane
segments and final scalar reductions need host access for these observables.

Measurement HISQ links reuse the existing device smearing code. They are
recomputed at the final gauge field; the last RK-stage links would correspond
to the wrong flow time. Both the usual fat/Naik links and the no-Naik fat links
for legacy corner channels are constructed. Links are downloaded for existing
host contractions. Full gauge/spinor downloads after each step are also
retained. This change does not port the contractions or configuration I/O.

Timing uses the existing exclusive phases. Device kernels synchronize before
returning. `gauge_measurements` includes halo exchange, device computation,
Polyakov segment communication, and scalar MPI reductions.
`hisq_links_contractions` includes link construction and its download/copy.
`flow_setup` includes allocation and cleanup of the additional workspaces:
`4 * number_of_flow_intervals + 2` segments in GPU measurement mode, versus
`2 * number_of_flow_intervals` in CPU measurement mode. The instrumented total
includes these phases and the explicit source readback/solve verification;
MPI launch/finalization and the external Python numerical comparison are
outside it. The production harness records launcher elapsed time separately.

## Validation

Build and run `check_gpu_sum` on the target backend before the physics test.
It checks two- and five-component sums against exact formulas, with repeated
reductions and several workload sizes. The SYCL reduction must shuffle each
array component: passing a Nim array directly to `shift_group_left` produces
a C pointer shuffle and incorrect totals.

Build `check_gaugemeasure_gpu` with `scripts/build-hisq-sycl.sh CPU` and `SYCL`.
Run it on one rank, two ranks, and four ranks along a single lattice direction:

```bash
mpiexec -n 1 /path/to/check_gaugemeasure_gpu
mpiexec -n 2 /path/to/check_gaugemeasure_gpu -lat:8,8,8,8
mpiexec -n 4 /path/to/check_gaugemeasure_gpu -lat:8,8,8,8 -rankgeom:4,1,1,1
```

The test uses an interacting random SU(3) field and two evolved fields. It
compares all gauge observables and both measurement-link variants with the
host implementation, and checks explicit allocation cleanup. The no-Naik CPU
smear leaves its long-link destination untouched, so the test initializes
that destination to zero before comparing with the device's zero long links.

Also run the source and timing suites in `COLLABORATOR_GPU_TESTS.md` without
changing their numerical tolerances. For the small `8^4` two-rank cases use
`--solver=qex`: QUDA requires at least six local sites in a split direction.
QUDA is checked separately on one rank and in the full production replay.

For before/after timings use the same executable build flags, solver, inputs,
rank/thread geometry, node allocation, channel set and warmed QUDA cache.
Compare all channels, including the eight additional corner channels, between
the two GPU runs. Comparing those totals to the historical CPU corner total
still involves different measurement work. A run on Stampede3 H100s is a new
benchmark, not a reproduction of the Perlmutter A100 timing.
