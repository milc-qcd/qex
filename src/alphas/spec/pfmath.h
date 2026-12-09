// Math for kernel bodies (devfield.nim): host and device versions of the double-precision functions.
#pragma once
#include <cmath>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
static __host__ __device__ inline double pfSqrt(double x) { return sqrt(x); }
static __host__ __device__ inline double pfAtan2(double y, double x) { return atan2(y, x); }
static __host__ __device__ inline double pfCos(double x) { return cos(x); }
static __host__ __device__ inline double pfSin(double x) { return sin(x); }
