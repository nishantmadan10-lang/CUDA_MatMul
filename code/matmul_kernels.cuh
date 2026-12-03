
#pragma once

#include <cuda_runtime.h>
#include <cstddef>

// BASIC IMPLEMENTATION
// Each GPU thread calculates one output element.
__global__ void matmul_basic(
    const float* a,
    const float* b,
    float* c,
    int n)
{
    const int row =
        blockIdx.y * blockDim.y + threadIdx.y;

    const int col =
        blockIdx.x * blockDim.x + threadIdx.x;

    // The grid may contain threads outside the matrix.
    if (row >= n || col >= n)
    {
        return;
    }

    float sum = 0.0f;

    for (int k = 0; k < n; ++k)
    {
        sum +=
            a[static_cast<std::size_t>(row) * n + k] *
            b[static_cast<std::size_t>(k) * n + col];
    }

    c[static_cast<std::size_t>(row) * n + col] = sum;
}


// TILED IMPLEMENTATION
// TILE is fixed at compile time.
// Launch this kernel with a TILE by TILE thread block.
template<int TILE>
__global__ void matmul_tiled(
    const float* a,
    const float* b,
    float* c,
    int n)
{
    // Shared by all threads in this block.
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];

    const int local_row = threadIdx.y;
    const int local_col = threadIdx.x;

    const int row =
        blockIdx.y * TILE + local_row;

    const int col =
        blockIdx.x * TILE + local_col;

    float sum = 0.0f;

    // Move along the shared multiplication dimension.
    for (int offset = 0; offset < n; offset += TILE)
    {
        const int a_col = offset + local_col;
        const int b_row = offset + local_row;

        // Each thread loads one value from each input.
        // Zero padding handles partial tiles at the edges.
        tile_a[local_row][local_col] =
            (row < n && a_col < n)
                ? a[static_cast<std::size_t>(row) * n + a_col]
                : 0.0f;

        tile_b[local_row][local_col] =
            (b_row < n && col < n)
                ? b[static_cast<std::size_t>(b_row) * n + col]
                : 0.0f;

        // Wait until every thread has finished loading.
        __syncthreads();

        for (int k = 0; k < TILE; ++k)
        {
            sum +=
                tile_a[local_row][k] *
                tile_b[k][local_col];
        }

        // Wait until every thread has finished reading
        // before overwriting shared memory next iteration.
        __syncthreads();
    }

    // Only valid threads write an output element.
    if (row < n && col < n)
    {
        c[static_cast<std::size_t>(row) * n + col] = sum;
    }
}
