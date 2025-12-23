#include<cuda_runtime.h>
#include<stdio.h>
#include"sgemm.h"

//=============
//Kernel 1 : Native  C(M, N) = A(M, K) * B(K, N)
//=============
__global__ void sgemm_naive(float* A, float* B, float* C, int M, int N, int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row < M && col < N)
    {
        float sum = 0.0f;
        for(int k = 0; k < K; k++)
        {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

//=============
//Kernel 2 : Tiled  C(M, N) = A(M, K) * B(K, N)
//=============
template<const int BLOCK_SIZE>
__global__ void sgemm_tiled(float* A, float* B, float* C, int M, int N, int K)
{
    //定义shared memory tile
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    //确定当前显存在结果矩阵C中的全局坐标
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;
    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;

    //确定当前线程在tile内局部坐标
    int tile_row = threadIdx.y;
    int tile_col = threadIdx.x;

    float sum = 0.0f;

    //循环遍历所有需要的tile
    for(int p = 0; p < K; p += BLOCK_SIZE)
    {
        // 阶段A 协同加载Global Mem -> Shared Mem
        // 加载 A 的子块到 As
        // A[row, p + tx]
        if(row < M && (p + tile_col) < K){
            As[tile_row][tile_col] = A[row * K + p + tile_col];
        }else{
            As[tile_row][tile_col] = 0.0f;
        }
        // 加载 B 的子块到 Bs
        // B[p + ty, col]
        if((p + tile_row) < K && col < N){
            Bs[tile_row][tile_col] = B[(p + tile_row) * N + col];
        }else{
            Bs[tile_row][tile_col] = 0.0f;
        }
        // 同步所有线程，确保所有数据加载完成
        __syncthreads();

        // 阶段B 在shared Mem上计算
        for(int k = 0; k < BLOCK_SIZE; k++)
        {
            sum += As[tile_row][k] * Bs[k][tile_col];
        }
        //同步，确保计算完毕，才能进行下一轮加载，避免数据被覆盖
        __syncthreads();
    }

    //写会global mem
    if(row < M && col < N){
        C[row * N + col] = sum;
    }
}

// HOST 启动函数 for tiled
void launch_sgemm_tiled(float* A, float* B, float* C, int M, int N, int K)
{
    // 定义grid和block尺寸
    const int BLOCK_SIZE = 32; // 必须与 Template 参数一致
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    // 调用kernel
    sgemm_tiled<BLOCK_SIZE><<<grid, block>>>(A, B, C, M, N, K);

    
}

// host for naive
void launch_sgemm_naive(float* A, float* B, float* C, int M, int N, int K)
{
    dim3 block(32, 32);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    sgemm_naive<<<grid, block>>>(A, B, C, M, N, K);

    
}
