#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "vgpu.h"

#define BLOCK_SIZE 8
#define RADIUS 3

__device__ int clamp(int x, int lo, int hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

KERNEL(stencil_1D, (const int *in, int *out, int n),
    __shared__ int sdata[BLOCK_SIZE + 2 * RADIUS];)
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = threadIdx.x + RADIUS;

    // sdata:     [ 0][ 1][ 2][ 3][ 4][ 5][ 6][ 7][ 8][ 9][10][11][12][13]
    // loaded by:   t0  t1  t2  t0  t1  t2  t3  t4  t5  t6  t7  t0  t1  t2

    // Load interior elements
    sdata[idx] = in[clamp(gid, 0, n - 1)];

    // Halos, loaded by the first RADIUS threads (clamped to the boundaries)
    if (threadIdx.x < RADIUS) {
        sdata[idx - RADIUS] = in[clamp(gid - RADIUS, 0, n - 1)];
        sdata[idx + BLOCK_SIZE] = in[clamp(gid + BLOCK_SIZE, 0, n - 1)];
    }

    __syncthreads();

    // Apply stencil
    int res = 0;
    for (int i = -RADIUS; i <= RADIUS; i++) {
        res += sdata[idx + i];
    }

    // Write back result
    if (gid < n) {
        out[gid] = res;
    }
END_KERNEL

KERNEL(stencil_1D_2, (const int *in, int *out, int n),
    __shared__ int sdata[BLOCK_SIZE + 2 * RADIUS];)
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int base = blockIdx.x * blockDim.x - RADIUS;

    // sdata:     [ 0][ 1][ 2][ 3][ 4][ 5][ 6][ 7][ 8][ 9][10][11][12][13]
    // loaded by:   t0  t1  t2  t3  t4  t5  t6  t7  t0  t1  t2  t3  t4  t5

    // Cooperative strided load
    for (int i = threadIdx.x; i < BLOCK_SIZE + 2 * RADIUS; i += blockDim.x) {
        sdata[i] = in[clamp(base + i, 0, n - 1)];
    }

    __syncthreads();

    // Apply stencil
    int res = 0;
    for (int i = 0; i <= 2 * RADIUS; i++) {
        res += sdata[threadIdx.x + i];
    }

    // Write back result
    if (gid < n) {
        out[gid] = res;
    }
END_KERNEL

int main(void) {
    int *a, *b, *d_a, *d_b;
    int n = 1 << 5;

    a = (int *)malloc(n * sizeof(int));
    b = (int *)malloc(n * sizeof(int));

    CHECK(cudaMalloc((void **)&d_a, n * sizeof(int)));
    CHECK(cudaMalloc((void **)&d_b, n * sizeof(int)));

    for (int i = 0; i < n; i++) {
        a[i] = 1;
        b[i] = -1;
    }

    CHECK(cudaMemcpy(d_a, a, n * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, a, n * sizeof(int), cudaMemcpyHostToDevice));

    stencil_1D(/* <<< */ dim3(ceil_div(n, BLOCK_SIZE)), dim3(BLOCK_SIZE) /* >>> */, d_a, d_b, n);

    CHECK(cudaMemcpy(b, d_b, n * sizeof(int), cudaMemcpyDeviceToHost));

    for (int i = 0; i < 5; i++) {
        printf("b[%d] = %d\n", i, b[i]);
    }

    puts("...");

    for (int i = n - 5; i < n; i++) {
        printf("b[%d] = %d\n", i, b[i]);
    }

    stencil_1D_2(/* <<< */ dim3(ceil_div(n, BLOCK_SIZE)), dim3(BLOCK_SIZE) /* >>> */, d_b, d_a, n);

    CHECK(cudaMemcpy(a, d_a, n * sizeof(int), cudaMemcpyDeviceToHost));

    for (int i = 0; i < 5; i++) {
        printf("a[%d] = %d\n", i, a[i]);
    }

    puts("...");

    for (int i = n - 5; i < n; i++) {
        printf("a[%d] = %d\n", i, a[i]);
    }

    CHECK(cudaFree(d_a));
    CHECK(cudaFree(d_b));

    free(a);
    free(b);

    return 0;
}

// CHECK: b[0] = 7
// CHECK: b[1] = 7
// CHECK: b[2] = 7
// CHECK: b[3] = 7
// CHECK: b[4] = 7
// ...
// CHECK: b[27] = 7
// CHECK: b[28] = 7
// CHECK: b[29] = 7
// CHECK: b[30] = 7
// CHECK: b[31] = 7

// CHECK: a[0] = 49
// CHECK: a[1] = 49
// CHECK: a[2] = 49
// CHECK: a[3] = 49
// CHECK: a[4] = 49
// ...
// CHECK: a[27] = 49
// CHECK: a[28] = 49
// CHECK: a[29] = 49
// CHECK: a[30] = 49
// CHECK: a[31] = 49
