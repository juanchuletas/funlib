# Add batched joint-matrix GEMM support

## Summary

This PR adds a CUDA batched GEMM path using SYCL `joint_matrix` operations for
the NVIDIA TF32 combination:

```text
TF32 × TF32 → FP32
tile: 16 × 16 × 8
```

The implementation targets the transposed-weight layout used by the model
pipeline:

```text
A: [batch, M, K]
B stored: [batch, N, K]
C: [batch, M, N]

C = A × Bᵀ
```

## Changes

- Added a batched `joint_matrix` kernel for 16×16×8 TF32 tiles.
- Added dispatch based on the runtime joint-matrix flag and supported tile
  dimensions.
- Preserved the existing tiled batched GEMM fallback.
- Kept the original backend-specific path for non-transposed `B` matrices.
- Added a CUDA benchmark comparing regular and joint batched GEMM.
- Added CPU-reference validation and maximum-error reporting to the benchmark.

## Dispatch behavior

```text
transpose_A = true
    existing scalar fallback

transpose_B = true and joint enabled and dimensions aligned
    batched joint-matrix kernel

transpose_B = true otherwise
    transposed tiled batched kernel

transpose_B = false
    existing backend-specific dispatch
```

The joint path requires:

```text
M % 16 == 0
N % 16 == 0
K % 8  == 0
```

## Benchmark

The benchmark uses:

```text
batch = 8
M = 128
K = 256
N = 512
```

It reports median kernel time, joint GFLOP/s, speedup, and maximum absolute
error against a CPU reference implementation.

## Validation

- The regular and joint paths are benchmarked through the public
  `gemm_batched()` API.
- Joint dispatch is enabled explicitly through
  `sycl_handler::enable_joint_matrix("cuda")`.
- The numerical check uses a tolerance of `1e-2` for the TF32 result.
- The implementation should be tested on the NVIDIA CUDA backend before merge.

## Limitations

- The first joint path supports the confirmed NVIDIA TF32 tile only.
- Non-aligned dimensions remain on the existing fallback path.
- Intel matrix combinations and additional data types are not yet dispatched.
