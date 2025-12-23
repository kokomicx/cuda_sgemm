#include <torch/extension.h>
#include "sgemm.h"

// 封装函数：检查输入并调用 CUDA
void sgemm_naive(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
    // 简单的形状检查
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);
    
    launch_sgemm_naive(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M, N, K
    );
}

void sgemm_tiled(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    launch_sgemm_tiled(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M, N, K
    );
}

// 绑定模块
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sgemm_naive", &sgemm_naive, "SGEMM Naive Implementation");
    m.def("sgemm_tiled", &sgemm_tiled, "SGEMM Tiled Shared Memory Implementation");
}