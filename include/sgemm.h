#pragma once

//声明host端启动函数
void launch_sgemm_naive(float* A, float* B, float* C, int M, int N, int K);
void launch_sgemm_tiled(float* A, float* B, float* C, int M, int N, int K);
