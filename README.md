# CUDA SGEMM Optimization

This project demonstrates the optimization of Single-Precision General Matrix Multiplication (SGEMM) using CUDA. It compares a Naive implementation against a Tiled implementation (Shared Memory blocking) and PyTorch's native CuBLAS implementation.

## Features

- **Naive SGEMM**: A basic global memory implementation.
- **Tiled SGEMM**: An optimized implementation using Shared Memory tiling to reduce global memory access latency.
- **PyTorch Integration**: Uses `torch.utils.cpp_extension` to load CUDA kernels directly into Python.
- **Benchmarking**: Compares execution time and verifies correctness against PyTorch's `torch.matmul`.

## Prerequisites

- NVIDIA GPU with CUDA support
- CUDA Toolkit installed (e.g., CUDA 12.x)
- Python 3.x
- PyTorch (with CUDA support)
- Ninja build system (optional, but recommended for faster JIT compilation)

## Project Structure

```
cuda_sgemm/
├── include/
│   └── sgemm.h          # Header file for CUDA kernel declarations
├── kernel/
│   ├── sgemm_kernel.cu  # CUDA kernel implementations (Naive & Tiled)
│   └── sgemm_ops.cpp    # C++ / PyTorch binding code
├── benchmark.py         # Main script to run benchmarks
├── setup.py             # Setup script for building the extension
└── .gitignore
```

## Usage

You can run the benchmark using PyTorch's JIT (Just-In-Time) compilation mode. This compiles the CUDA kernels on the fly.

```bash
python benchmark.py --jit
```

### Expected Output

The script will:
1.  Compile the CUDA extension.
2.  Run PyTorch's `matmul` as a baseline.
3.  Run the Naive CUDA implementation.
4.  Run the Tiled CUDA implementation.
5.  Verify results (check for correctness).
6.  Display execution times and speedup comparisons.

Example output:
```text
Matrix Size: 2048x2048 * 2048x2048
Compiling via JIT...
...
[PyTorch CuBLAS] Running...
  -> Time: 12.345 ms
[Naive CUDA] Running...
  -> Time: 150.123 ms
  -> Result Check: PASSED
[Tiled CUDA] Running...
  -> Time: 25.678 ms
  -> Result Check: PASSED

=== Summary ===
Naive vs Tiled Speedup: 5.85x
Tiled vs PyTorch Gap:   2.08x (Lower is better)
```

## Implementation Details

### Naive Kernel
Each thread computes one element of the output matrix $C$. It reads a row from $A$ and a column from $B$ directly from global memory for every computation, resulting in redundant memory accesses.

### Tiled Kernel
Uses **Shared Memory** to load blocks (tiles) of matrices $A$ and $B$. Threads within a block synchronize to load data into shared memory, then compute partial products using the fast shared memory. This significantly reduces global memory bandwidth pressure.

- **Block Size**: 32x32
