import torch
import time
import os
import argparse
from torch.utils.cpp_extension import load

def run_benchmark(custom_op, name, a, b, c):
    print(f"[{name}] Running...")
    
    # Warm up
    for _ in range(10):
        custom_op(a, b, c)
    torch.cuda.synchronize()

    # Timing
    t0 = time.time()
    n_loops = 100
    for _ in range(n_loops):
        custom_op(a, b, c)
    torch.cuda.synchronize()
    
    avg_time = (time.time() - t0) / n_loops * 1000 # ms
    print(f"  -> Time: {avg_time:.3f} ms")
    return avg_time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--jit', action='store_true', help="Use JIT compilation")
    args = parser.parse_args()

    # 设置矩阵大小 (M=K=N)
    M, N, K = 2048, 2048, 2048
    print(f"Matrix Size: {M}x{K} * {K}x{N}")

    device = torch.device("cuda")
    a = torch.randn(M, K, device=device)
    b = torch.randn(K, N, device=device)
    c_naive = torch.zeros(M, N, device=device)
    c_tiled = torch.zeros(M, N, device=device)

    # 1. 加载算子
    if args.jit:
        print("Compiling via JIT...")
        module = load(
            name="my_sgemm_jit",
            sources=["kernel/sgemm_ops.cpp", "kernel/sgemm_kernel.cu"],
            extra_include_paths=["include"],
            verbose=True
        )
        op_naive = module.sgemm_naive
        op_tiled = module.sgemm_tiled
    else:
        try:
            import my_sgemm
            op_naive = my_sgemm.sgemm_naive
            op_tiled = my_sgemm.sgemm_tiled
        except ImportError:
            print("Error: Module 'my_sgemm' not found. Run 'python setup.py install' first.")
            return

    # 2. 运行 PyTorch 原生算子 (作为基准)
    print("[PyTorch CuBLAS] Running...")
    for _ in range(10): torch.matmul(a, b) # Warmup
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(100):
        c_ref = torch.matmul(a, b)
    torch.cuda.synchronize()
    ref_time = (time.time() - t0) / 100 * 1000
    print(f"  -> Time: {ref_time:.3f} ms")

    # 3. 运行 Naive
    naive_time = run_benchmark(lambda a,b,c: op_naive(a,b,c), "Naive CUDA", a, b, c_naive)
    
    # 验证正确性
    if torch.allclose(c_naive, c_ref, atol=1e-2):
        print("  -> Result Check: PASSED")
    else:
        print(f"  -> Result Check: FAILED (Max diff: {(c_naive - c_ref).abs().max()})")

    # 4. 运行 Tiled
    tiled_time = run_benchmark(lambda a,b,c: op_tiled(a,b,c), "Tiled CUDA", a, b, c_tiled)
    
    # 验证正确性
    if torch.allclose(c_tiled, c_ref, atol=1e-2):
        print("  -> Result Check: PASSED")
    else:
        print(f"  -> Result Check: FAILED")

    # 5. 打印加速比
    print("\n=== Summary ===")
    print(f"Naive vs Tiled Speedup: {naive_time / tiled_time :.2f}x")
    print(f"Tiled vs PyTorch Gap:   {tiled_time / ref_time :.2f}x (Lower is better)")

if __name__ == "__main__":
    main()