#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "vgpu.h"

#define BLOCK_SIZE 8
#define RADIUS 3

KERNEL(stencil_1D, (const int *in, int *out, int n),
    __shared__ int sdata[BLOCK_SIZE + 2 * RADIUS];)
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = threadIdx.x + RADIUS;

    // BLOCK_SIZE = 8, RADIUS = 3:
    //
    //              left halo                                   right halo
    //              |   |   |                                   |   |   |
    //              v   v   v                                   v   v   v
    // sdata:     [ 0][ 1][ 2][ 3][ 4][ 5][ 6][ 7][ 8][ 9][10][11][12][13]
    // loaded by:   t0  t1  t2  t0  t1  t2  t3  t4  t5  t6  t7  t0  t1  t2

    // Load interior elements
    sdata[idx] = (gid < n) ? in[gid] : 0;

    // Halos, loaded by the first RADIUS threads (zero padded)
    if (threadIdx.x < RADIUS) {
        sdata[idx - RADIUS] = (gid - RADIUS >= 0) ? in[gid - RADIUS] : 0;
        sdata[idx + BLOCK_SIZE] = (gid + BLOCK_SIZE < n) ? in[gid + BLOCK_SIZE] : 0;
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

    // BLOCK_SIZE = 8, RADIUS = 3:
    //
    //              left halo                                   right halo
    //              |   |   |                                   |   |   |
    //              v   v   v                                   v   v   v
    // sdata:     [ 0][ 1][ 2][ 3][ 4][ 5][ 6][ 7][ 8][ 9][10][11][12][13]
    // loaded by:   t0  t1  t2  t3  t4  t5  t6  t7  t0  t1  t2  t3  t4  t5

    // Cooperative strided load (zero padded)
    for (int i = threadIdx.x; i < BLOCK_SIZE + 2 * RADIUS; i += blockDim.x) {
        int g = base + i;
        sdata[i] = (0 <= g && g < n) ? in[g] : 0;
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

// CHECK: b[0] = 4
// CHECK: b[1] = 5
// CHECK: b[2] = 6
// CHECK: b[3] = 7
// CHECK: b[4] = 7
// ...
// CHECK: b[27] = 7
// CHECK: b[28] = 7
// CHECK: b[29] = 6
// CHECK: b[30] = 5
// CHECK: b[31] = 4

// CHECK: a[0] = 22
// CHECK: a[1] = 29
// CHECK: a[2] = 36
// CHECK: a[3] = 43
// CHECK: a[4] = 46
// ...
// CHECK: a[27] = 46
// CHECK: a[28] = 43
// CHECK: a[29] = 36
// CHECK: a[30] = 29
// CHECK: a[31] = 22
