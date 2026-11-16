#include "hip/hip_runtime.h"
#include <stdio.h>
#include "vgpu.h"

#define N 8

__global__ void init() {
    __shared__ int sdata[N];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    for (int i = tid; i < N; i += blockDim.x) {
        sdata[i] = 0;
    }

    __syncthreads();

    if (idx < N) {
        sdata[idx] = idx + 1;
    }

    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < N; i++) {
            printf("Block %d: %d\n", blockIdx.x, sdata[i]);
        }
    }
}

int main(void) {
    init<<<dim3(2), dim3(4)>>>();
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    return 0;
}

// CHECK-DAG: Block 0: 1
// CHECK-DAG: Block 0: 2
// CHECK-DAG: Block 0: 3
// CHECK-DAG: Block 0: 4
// CHECK-DAG: Block 0: 0
// CHECK-DAG: Block 0: 0
// CHECK-DAG: Block 0: 0
// CHECK-DAG: Block 0: 0

// CHECK-DAG: Block 1: 0
// CHECK-DAG: Block 1: 0
// CHECK-DAG: Block 1: 0
// CHECK-DAG: Block 1: 0
// CHECK-DAG: Block 1: 5
// CHECK-DAG: Block 1: 6
// CHECK-DAG: Block 1: 7
// CHECK-DAG: Block 1: 8

