## GPU runtime for the spectrum: device arrays, kernels, reductions, inter-process memory, dense
## linear algebra.
##
## The kernels are Nim code run through QEX's onGpu macro, so one source builds for AMD GPUs with
## hipcc (-d:gpu=hip, QEX backend/hipbe) and for NVIDIA GPUs with nvcc (-d:gpu=cuda, QEX
## backend/cudabe). Everything that differs between the two runtimes is in the C++ block emitted
## below: device memory, copies, pinned host memory, inter-process (IPC) memory handles, the
## segmented sum (hipCUB / CUB) and dense linear algebra (hipBLAS / cuBLAS, hipSOLVER / cuSOLVER).
## All kernels, copies, reductions and library calls use the default stream, so they run in
## program order; host-side copies (toHost, toDevice) wait for the kernels before them.
##
## A kernel body (devFor) may use only plain values of the enclosing proc: numbers, bools,
## DevArrays, fixed-size arrays and the plain objects that declare toGpu/getGpu/fromGpu below.
## Every such value must appear by name in the kernel body; values used only inside a template
## that the body calls are not captured.

import qex
import std/os

const gpu* {.strdefine.} = ""   ## -d:gpu=hip or -d:gpu=cuda

when gpu == "hip":
  {.emit: """/*INCLUDESECTION*/
#include <cstring>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#define PF_API(name) hip##name
#define PF_DEVICE_PROP hipDeviceProp_t
namespace pfcub = hipcub;
static inline int pfHostAlloc(void** p, size_t n) { return (int)hipHostMalloc(p, n, 0); }
static inline int pfHostFree(void* p) { return (int)hipHostFree(p); }
typedef hipDoubleComplex pfZ;
typedef hipblasHandle_t pfBlasHandle;
typedef hipsolverHandle_t pfSolverHandle;
#define PF_OP_N HIPBLAS_OP_N
#define PF_OP_C HIPBLAS_OP_C
#define PF_SIDE_RIGHT HIPBLAS_SIDE_RIGHT
#define PF_BLAS_UPPER HIPBLAS_FILL_MODE_UPPER
#define PF_DIAG_NON_UNIT HIPBLAS_DIAG_NON_UNIT
#define PF_SOLVER_UPPER HIPSOLVER_FILL_MODE_UPPER
#define PF_EIG_VECTOR HIPSOLVER_EIG_MODE_VECTOR
#define pfBlasCreate hipblasCreate
#define pfSolverCreate hipsolverCreate
#define pfZgemmLib hipblasZgemm
#define pfZtrsmLib hipblasZtrsm
#define pfZpotrfSize hipsolverZpotrf_bufferSize
#define pfZpotrfLib hipsolverZpotrf
#define pfZheevdSize hipsolverZheevd_bufferSize
#define pfZheevdLib hipsolverZheevd
""".}
  {.passL: "-lhipblas -lhipsolver".}
  import backend/[hip, hipbe]
  export hipbe
elif gpu == "cuda":
  {.emit: """/*INCLUDESECTION*/
#include <cstring>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cublas_v2.h>
#include <cusolverDn.h>
#define PF_API(name) cuda##name
#define PF_DEVICE_PROP cudaDeviceProp
namespace pfcub = cub;
static inline int pfHostAlloc(void** p, size_t n) { return (int)cudaMallocHost(p, n); }
static inline int pfHostFree(void* p) { return (int)cudaFreeHost(p); }
typedef cuDoubleComplex pfZ;
typedef cublasHandle_t pfBlasHandle;
typedef cusolverDnHandle_t pfSolverHandle;
#define PF_OP_N CUBLAS_OP_N
#define PF_OP_C CUBLAS_OP_C
#define PF_SIDE_RIGHT CUBLAS_SIDE_RIGHT
#define PF_BLAS_UPPER CUBLAS_FILL_MODE_UPPER
#define PF_DIAG_NON_UNIT CUBLAS_DIAG_NON_UNIT
#define PF_SOLVER_UPPER CUBLAS_FILL_MODE_UPPER
#define PF_EIG_VECTOR CUSOLVER_EIG_MODE_VECTOR
#define pfBlasCreate cublasCreate
#define pfSolverCreate cusolverDnCreate
#define pfZgemmLib cublasZgemm
#define pfZtrsmLib cublasZtrsm
#define pfZpotrfSize cusolverDnZpotrf_bufferSize
#define pfZpotrfLib cusolverDnZpotrf
#define pfZheevdSize cusolverDnZheevd_bufferSize
#define pfZheevdLib cusolverDnZheevd
""".}
  {.passL: "-lcublas -lcusolver".}
  import backend/[cuda, cudabe]
  export cudabe
else:
  {.error: "devfield needs -d:gpu=hip or -d:gpu=cuda".}

{.emit: """/*INCLUDESECTION*/
static inline int pfMalloc(void** p, size_t n) { return (int)PF_API(Malloc)(p, n); }
static inline int pfFree(void* p) { return (int)PF_API(Free)(p); }
static inline int pfMemset0(void* p, size_t n) { return (int)PF_API(Memset)(p, 0, n); }
static inline int pfCopyH2D(void* d, const void* s, size_t n) { return (int)PF_API(Memcpy)(d, s, n, PF_API(MemcpyHostToDevice)); }
static inline int pfCopyD2H(void* d, const void* s, size_t n) { return (int)PF_API(Memcpy)(d, s, n, PF_API(MemcpyDeviceToHost)); }
static inline int pfCopyD2D(void* d, const void* s, size_t n) { return (int)PF_API(Memcpy)(d, s, n, PF_API(MemcpyDeviceToDevice)); }
static inline int pfSync() { return (int)PF_API(DeviceSynchronize)(); }
static inline int pfLastError() { return (int)PF_API(GetLastError)(); }
static inline const char* pfErrorString(int e) { return PF_API(GetErrorString)((PF_API(Error_t))e); }
static inline int pfDeviceCount(int* n) { return (int)PF_API(GetDeviceCount)(n); }
static inline int pfSetDevice(int d) { return (int)PF_API(SetDevice)(d); }
static inline int pfDeviceName(int d, char* s, int n) {
  PF_DEVICE_PROP p; int e = (int)PF_API(GetDeviceProperties)(&p, d);
  strncpy(s, p.name, n - 1); s[n - 1] = 0; return e; }
static inline int pfPciBusId(int d, char* s, int n) { return (int)PF_API(DeviceGetPCIBusId)(s, n, d); }
static inline int pfIpcHandleBytes() { return (int)sizeof(PF_API(IpcMemHandle_t)); }
static inline int pfIpcGet(void* h, void* p) { return (int)PF_API(IpcGetMemHandle)((PF_API(IpcMemHandle_t)*)h, p); }
static inline int pfIpcOpen(void** p, const void* h) {
  PF_API(IpcMemHandle_t) hh; memcpy(&hh, h, sizeof(hh));
  return (int)PF_API(IpcOpenMemHandle)(p, hh, PF_API(IpcMemLazyEnablePeerAccess)); }
static inline int pfIpcClose(void* p) { return (int)PF_API(IpcCloseMemHandle)(p); }
static inline int pfSegSum(void* tmp, size_t* bytes, void* in, void* out, int nseg, void* off) {
  const double* x = (const double*)in; const int* o = (const int*)off;
  return (int)pfcub::DeviceSegmentedReduce::Sum(tmp, *bytes, x, (double*)out, nseg, o, o + 1); }
static pfBlasHandle pfBlas; static int pfBlasReady = 0;
static pfSolverHandle pfSolver; static int pfSolverReady = 0;
static inline int pfBlasInit() { if (!pfBlasReady) { int e = (int)pfBlasCreate(&pfBlas); if (e) return e; pfBlasReady = 1; } return 0; }
static inline int pfSolverInit() { if (!pfSolverReady) { int e = (int)pfSolverCreate(&pfSolver); if (e) return e; pfSolverReady = 1; } return 0; }
static inline int pfZgemm(int ca, int cb, int m, int n, int k, const double* alpha, const void* a, int lda,
                          const void* b, int ldb, const double* beta, void* c, int ldc) {
  return (int)pfZgemmLib(pfBlas, ca ? PF_OP_C : PF_OP_N, cb ? PF_OP_C : PF_OP_N, m, n, k, (const pfZ*)alpha,
                         (const pfZ*)a, lda, (const pfZ*)b, ldb, (const pfZ*)beta, (pfZ*)c, ldc); }
static inline int pfZtrsmRU(int m, int n, const void* r, int ldr, void* x, int ldx) {
  const double one[2] = {1.0, 0.0};
  return (int)pfZtrsmLib(pfBlas, PF_SIDE_RIGHT, PF_BLAS_UPPER, PF_OP_N, PF_DIAG_NON_UNIT, m, n,
                         (const pfZ*)one, (const pfZ*)r, ldr, (pfZ*)x, ldx); }
static inline int pfZpotrfWork(int n, void* a, int lda, int* lwork) {
  return (int)pfZpotrfSize(pfSolver, PF_SOLVER_UPPER, n, (pfZ*)a, lda, lwork); }
static inline int pfZpotrf(int n, void* a, int lda, void* work, int lwork, int* info) {
  return (int)pfZpotrfLib(pfSolver, PF_SOLVER_UPPER, n, (pfZ*)a, lda, (pfZ*)work, lwork, info); }
static inline int pfZheevdWork(int n, void* a, int lda, double* w, int* lwork) {
  return (int)pfZheevdSize(pfSolver, PF_EIG_VECTOR, PF_SOLVER_UPPER, n, (pfZ*)a, lda, w, lwork); }
static inline int pfZheevd(int n, void* a, int lda, double* w, void* work, int lwork, int* info) {
  return (int)pfZheevdLib(pfSolver, PF_EIG_VECTOR, PF_SOLVER_UPPER, n, (pfZ*)a, lda, w, (pfZ*)work, lwork, info); }
""".}

# Math for kernel bodies (pfmath.h, next to this file): std/math's procs compile to empty device
# functions that return 0 there.
const pfMathHeader = "\"" & currentSourcePath().parentDir() & "/pfmath.h\""
proc pfSqrt*(x: float64): float64 {.importc, header: pfMathHeader.}
proc pfAtan2*(y, x: float64): float64 {.importc, header: pfMathHeader.}
proc pfCos*(x: float64): float64 {.importc, header: pfMathHeader.}
proc pfSin*(x: float64): float64 {.importc, header: pfMathHeader.}
proc pfMalloc(p: ptr pointer, n: csize_t): cint {.importc, nodecl.}
proc pfFree(p: pointer): cint {.importc, nodecl.}
proc pfMemset0(p: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfCopyH2D(d, s: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfCopyD2H(d, s: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfCopyD2D(d, s: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfSync(): cint {.importc, nodecl.}
proc pfLastError(): cint {.importc, nodecl.}
proc pfErrorString(e: cint): cstring {.importc, nodecl.}
proc pfDeviceCount(n: ptr cint): cint {.importc, nodecl.}
proc pfSetDevice(d: cint): cint {.importc, nodecl.}
proc pfDeviceName(d: cint, s: cstring, n: cint): cint {.importc, nodecl.}
proc pfPciBusId(d: cint, s: cstring, n: cint): cint {.importc, nodecl.}
proc pfHostAlloc(p: ptr pointer, n: csize_t): cint {.importc, nodecl.}
proc pfHostFree(p: pointer): cint {.importc, nodecl.}
proc pfIpcHandleBytes(): cint {.importc, nodecl.}
proc pfIpcGet(h: pointer, p: pointer): cint {.importc, nodecl.}
proc pfIpcOpen(p: ptr pointer, h: pointer): cint {.importc, nodecl.}
proc pfIpcClose(p: pointer): cint {.importc, nodecl.}
proc pfSegSum(tmp: pointer, bytes: ptr csize_t, inp, outp: pointer, nseg: cint, off: pointer): cint {.importc, nodecl.}
proc pfBlasInit(): cint {.importc, nodecl.}
proc pfSolverInit(): cint {.importc, nodecl.}
proc pfZgemm(ca, cb, m, n, k: cint, alpha: ptr float64, a: pointer, lda: cint, b: pointer, ldb: cint,
             beta: ptr float64, c: pointer, ldc: cint): cint {.importc, nodecl.}
proc pfZtrsmRU(m, n: cint, r: pointer, ldr: cint, x: pointer, ldx: cint): cint {.importc, nodecl.}
proc pfZpotrfWork(n: cint, a: pointer, lda: cint, lwork: ptr cint): cint {.importc, nodecl.}
proc pfZpotrf(n: cint, a: pointer, lda: cint, work: pointer, lwork: cint, info: ptr cint): cint {.importc, nodecl.}
proc pfZheevdWork(n: cint, a: pointer, lda: cint, w: ptr float64, lwork: ptr cint): cint {.importc, nodecl.}
proc pfZheevd(n: cint, a: pointer, lda: cint, w: ptr float64, work: pointer, lwork: cint, info: ptr cint): cint {.importc, nodecl.}

proc check(code: cint, what: string) =
  if code != 0: qexError what & ": " & $pfErrorString(code)

proc checkLib(code: cint, what: string) =
  ## BLAS / SOLVER status codes (not runtime error codes).
  if code != 0: qexError what & " failed with status " & $code

# ----------------------------------------------------------------------------- devices

proc gpuDeviceCount*(): int =
  var n: cint
  check(pfDeviceCount(addr n), "device count")
  n.int

proc gpuSelect*(device: int) =
  check(pfSetDevice(device.cint), "set device " & $device)

proc gpuName*(device: int): string =
  var s = newString(256)
  check(pfDeviceName(device.cint, s.cstring, 256), "device properties")
  $s.cstring

proc gpuBusId*(device: int): string =
  var s = newString(64)
  check(pfPciBusId(device.cint, s.cstring, 64), "PCI bus id")
  $s.cstring

proc devSync*() = check(pfSync(), "device synchronize")

# ----------------------------------------------------------------------------- device arrays

type
  DevArray*[T] = object
    ## n elements of T in GPU memory. A plain value: copying it copies the pointer, not the data.
    p*: ptr UncheckedArray[T]
    n*: int
  DevPlain* = SomeNumber | bool | enum | array | DevArray | tuple
    ## Values a kernel may capture: passed to the kernel by value, never copied back.

template toGpu*(x: DevPlain): untyped = x
template getGpu*(x: DevPlain, g: DevPlain): untyped = g
template fromGpu*(x: DevPlain, g: DevPlain) = discard

template `[]`*[T](x: DevArray[T], i: SomeInteger): untyped = x.p[i]
template `[]=`*[T](x: DevArray[T], i: SomeInteger, v: T) = x.p[i] = v

var devBytes* = 0   ## bytes held by newDevArray on this rank
var devBytesPeak* = 0

proc newDevArray*[T](n: int): DevArray[T] =
  result.n = n
  if n > 0:
    var p: pointer
    check(pfMalloc(addr p, csize_t(n * sizeof(T))), "device allocation of " & $(n * sizeof(T)) & " bytes")
    result.p = cast[ptr UncheckedArray[T]](p)
    devBytes += n * sizeof(T)
    devBytesPeak = max(devBytesPeak, devBytes)

proc free*[T](x: var DevArray[T]) =
  if x.p != nil:
    check(pfFree(x.p), "device free")
    devBytes -= x.n * sizeof(T)
  x.p = nil
  x.n = 0

proc zero*[T](x: DevArray[T]) =
  if x.n > 0: check(pfMemset0(x.p, csize_t(x.n * sizeof(T))), "device memset")

proc zero*[T](x: DevArray[T], offset, n: int) =
  ## x[offset ..< offset + n] = 0
  doAssert offset + n <= x.n
  if n > 0: check(pfMemset0(addr x.p[offset], csize_t(n * sizeof(T))), "device memset")

proc toDevice*[T](dst: DevArray[T], src: openArray[T], offset = 0) =
  ## dst[offset ..< offset + src.len] = src.
  doAssert offset + src.len <= dst.n
  if src.len > 0:
    check(pfCopyH2D(addr dst.p[offset], unsafeAddr src[0], csize_t(src.len * sizeof(T))), "copy to device")

proc toHost*[T](dst: var openArray[T], src: DevArray[T], offset = 0) =
  ## dst = src[offset ..< offset + dst.len].
  doAssert offset + dst.len <= src.n
  if dst.len > 0:
    check(pfCopyD2H(addr dst[0], addr src.p[offset], csize_t(dst.len * sizeof(T))), "copy to host")

proc copyBytesD2H*(dst, src: pointer, bytes: int) =
  if bytes > 0: check(pfCopyD2H(dst, src, csize_t bytes), "copy to host")

proc copyBytesH2D*(dst, src: pointer, bytes: int) =
  if bytes > 0: check(pfCopyH2D(dst, src, csize_t bytes), "copy to device")

proc copyBytesD2D*(dst, src: pointer, bytes: int) =
  if bytes > 0: check(pfCopyD2D(dst, src, csize_t bytes), "device copy")

proc copyD2D*[T](dst: DevArray[T], doff: int, src: DevArray[T], soff, n: int) =
  ## dst[doff ..< doff + n] = src[soff ..< soff + n]
  doAssert doff + n <= dst.n and soff + n <= src.n
  if n > 0: check(pfCopyD2D(addr dst.p[doff], addr src.p[soff], csize_t(n * sizeof(T))), "device copy")

# ----------------------------------------------------------------------------- pinned host memory

type HostArray*[T] = object
  ## n elements of T in page-locked host memory (staging buffers for MPI).
  p*: ptr UncheckedArray[T]
  n*: int

proc newHostArray*[T](n: int): HostArray[T] =
  result.n = n
  if n > 0:
    var p: pointer
    check(pfHostAlloc(addr p, csize_t(n * sizeof(T))), "pinned host allocation")
    result.p = cast[ptr UncheckedArray[T]](p)

proc free*[T](x: var HostArray[T]) =
  if x.p != nil: check(pfHostFree(x.p), "pinned host free")
  x.p = nil
  x.n = 0

# ----------------------------------------------------------------------------- IPC memory handles

type IpcHandle* = array[64, uint8]

proc ipcHandle*[T](x: DevArray[T]): IpcHandle =
  ## Handle through which another process on the node can map x's allocation.
  doAssert pfIpcHandleBytes() == sizeof(IpcHandle)
  check(pfIpcGet(addr result, x.p), "IPC handle")

proc ipcOpen*[T](h: IpcHandle, n: int, ok: var bool): DevArray[T] =
  ## Maps another process's allocation (n elements); ok = false if the runtime refuses.
  var p: pointer
  var hh = h
  ok = pfIpcOpen(addr p, addr hh) == 0
  if ok:
    result.p = cast[ptr UncheckedArray[T]](p)
    result.n = n
  else:
    discard pfLastError()  # clear the sticky error

proc ipcClose*[T](x: var DevArray[T]) =
  if x.p != nil: check(pfIpcClose(x.p), "IPC close")
  x.p = nil
  x.n = 0

# ----------------------------------------------------------------------------- kernels

const devBlock* {.intdefine.} = 128   ## threads per block for devFor kernels

gpuBlockSizeRequest = devBlock

template devFor*(n: int, i: untyped, body: untyped) =
  ## Runs body for i in 0 ..< n on the GPU, one thread per i. Asynchronous: the launch returns at
  ## once; kernels, copies and reductions run in program order on the default stream.
  block:
    let devN {.inject.} = n
    if devN > 0:
      let devFin {.used.} = onGpuNowait(devN):
        let i = int(getBlockDim().x) * int(getBlockIdx().x) + int(getThreadIdx().x)
        if i < devN:
          body
      when defined(devCheck):  # debug builds (-d:devCheck): launch errors, then execution errors
        check(pfLastError(), "kernel launch")
        devSync()

# ----------------------------------------------------------------------------- reductions

var
  sumTemp: pointer = nil
  sumTempBytes: csize_t = 0
  sumOut = DevArray[float64]()
  sumOffsets = DevArray[cint]()
  sumShape = (-1, -1)

proc segmentSums*(x: DevArray[float64], start, nseg, len: int): seq[float64] =
  ## Sums of x[start + s*len ..< start + (s+1)*len] for s < nseg, on this rank's GPU.
  result = newSeq[float64](nseg)
  if nseg == 0: return
  doAssert start + nseg * len <= x.n
  if nseg * len > high(int32):
    qexError "segmentSums: " & $nseg & " segments of " & $len & " exceed 32-bit offsets"
  if sumShape != (nseg, len):
    if nseg + 1 > sumOffsets.n:
      sumOffsets.free
      sumOffsets = newDevArray[cint](nseg + 1)
      sumOut.free
      sumOut = newDevArray[float64](nseg)
    var off = newSeq[cint](nseg + 1)
    for s in 0..nseg: off[s] = cint(s * len)
    sumOffsets.toDevice off
    sumShape = (nseg, len)
  let inp = addr x.p[start]
  var need: csize_t = 0
  check(pfSegSum(nil, addr need, inp, sumOut.p, nseg.cint, sumOffsets.p), "segmented sum (size)")
  if need > sumTempBytes:
    if sumTemp != nil: check(pfFree(sumTemp), "device free")
    check(pfMalloc(addr sumTemp, need), "device allocation (reduction workspace)")
    sumTempBytes = need
  var tb = sumTempBytes
  check(pfSegSum(sumTemp, addr tb, inp, sumOut.p, nseg.cint, sumOffsets.p), "segmented sum")
  var r = newSeq[float64](sumOut.n)
  r.toHost sumOut
  for s in 0..<nseg: result[s] = r[s]

# ----------------------------------------------------------------------------- dense linear algebra
#
# Complex matrices are column-major arrays of interleaved (re, im) float64 pairs in device memory,
# addressed by a pointer to their first element and a leading dimension in complex elements, as
# BLAS and LAPACK take them. Spectrum vectors are such columns (see devstag.nim), so a block of
# vectors is a matrix whose leading dimension is the vector length.

proc blasReady() = checkLib(pfBlasInit(), "BLAS handle")
proc solverReady() = checkLib(pfSolverInit(), "SOLVER handle")

proc zgemm*(conjA, conjB: bool; m, n, k: int; alpha: (float64, float64); a: pointer; lda: int;
            b: pointer; ldb: int; beta: (float64, float64); c: pointer; ldc: int) =
  ## C = alpha op(A) op(B) + beta C, op = conjugate transpose when conjX, else identity.
  if m == 0 or n == 0: return
  blasReady()
  var al = [alpha[0], alpha[1]]
  var be = [beta[0], beta[1]]
  checkLib(pfZgemm(cint conjA, cint conjB, cint m, cint n, cint k, addr al[0], a, cint lda, b, cint ldb,
                   addr be[0], c, cint ldc), "zgemm")

proc ztrsmRightUpper*(m, n: int; r: pointer; ldr: int; x: pointer; ldx: int) =
  ## X = X R^-1 in place, R upper triangular n x n.
  if m == 0 or n == 0: return
  blasReady()
  checkLib(pfZtrsmRU(cint m, cint n, r, cint ldr, x, cint ldx), "ztrsm")

var
  lapackWork = DevArray[float64]()
  lapackInfo = DevArray[cint]()

proc lapackWorkspace(lwork: int) =
  if lapackInfo.n == 0: lapackInfo = newDevArray[cint](1)
  if 2*lwork > lapackWork.n:
    lapackWork.free
    lapackWork = newDevArray[float64](2*max(lwork, 1))

proc zpotrfUpper*(n: int; a: pointer; lda: int): int =
  ## Cholesky factor A = R^H R in place (upper triangle); returns LAPACK's info (0: success).
  solverReady()
  var lwork: cint
  checkLib(pfZpotrfWork(cint n, a, cint lda, addr lwork), "zpotrf workspace")
  lapackWorkspace(lwork.int)
  checkLib(pfZpotrf(cint n, a, cint lda, lapackWork.p, lwork, addr lapackInfo.p[0]), "zpotrf")
  var info = [cint 0]
  info.toHost lapackInfo
  info[0].int

proc zheevd*(n: int; a: pointer; lda: int; w: DevArray[float64]): int =
  ## Eigenvalues (ascending, into w) and eigenvectors (columns of A) of the Hermitian A (upper
  ## triangle referenced); returns LAPACK's info.
  solverReady()
  var lwork: cint
  checkLib(pfZheevdWork(cint n, a, cint lda, addr w.p[0], addr lwork), "zheevd workspace")
  lapackWorkspace(lwork.int)
  checkLib(pfZheevd(cint n, a, cint lda, addr w.p[0], lapackWork.p, lwork, addr lapackInfo.p[0]), "zheevd")
  var info = [cint 0]
  info.toHost lapackInfo
  info[0].int
