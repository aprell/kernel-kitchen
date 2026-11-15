#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "vgpu.h"

// /!\ blockDim and gridDim are shared. If threadIdx or blockIdx were used
//     here, their privatized values would have to be passed as arguments.
__device__ int num_threads(void) {
    int threads_per_block = blockDim.x * blockDim.y * blockDim.z;
    int thread_blocks = gridDim.x * gridDim.y * gridDim.z;
    return thread_blocks * threads_per_block;
}

KERNEL(hello_1D, ())
    printf("Hello from Thread %d of %d threads\n", threadIdx.x, num_threads());
END_KERNEL

KERNEL(hello_2D, ())
    printf("Hello from Thread (%d, %d) of %d threads\n", threadIdx.x, threadIdx.y, num_threads());
END_KERNEL

KERNEL(hello_3D, ())
    printf("Hello from Thread (%d, %d, %d) of %d threads\n", threadIdx.x, threadIdx.y, threadIdx.z, num_threads());
END_KERNEL

int main(void) {
    int count;

    CHECK(cudaGetDeviceCount(&count));
    printf("Found %d device%s\n", count, count != 1 ? "s" : "");

    for (int i = 0; i < count; i++) {
        cudaDeviceProp prop;
        CHECK(cudaGetDeviceProperties(&prop, i));
        printf("Device %d name:\t%s\n", i, prop.name);
    }

    hello_1D(/* <<< */ dim3(1), dim3(8) /* >>> */);
    CHECK(cudaGetLastError());

    hello_2D(/* <<< */ dim3(1), dim3(4, 2) /* >>> */);
    CHECK(cudaGetLastError());

    hello_3D(/* <<< */ dim3(1), dim3(4, 2, 1) /* >>> */);
    CHECK(cudaGetLastError());

    CHECK(cudaDeviceSynchronize());

    return 0;
}

// CHECK-DAG: Hello from Thread 0 of 8 threads
// CHECK-DAG: Hello from Thread 1 of 8 threads
// CHECK-DAG: Hello from Thread 2 of 8 threads
// CHECK-DAG: Hello from Thread 3 of 8 threads
// CHECK-DAG: Hello from Thread 4 of 8 threads
// CHECK-DAG: Hello from Thread 5 of 8 threads
// CHECK-DAG: Hello from Thread 6 of 8 threads
// CHECK-DAG: Hello from Thread 7 of 8 threads

// CHECK-DAG: Hello from Thread (0, 0) of 8 threads
// CHECK-DAG: Hello from Thread (1, 0) of 8 threads
// CHECK-DAG: Hello from Thread (2, 0) of 8 threads
// CHECK-DAG: Hello from Thread (3, 0) of 8 threads
// CHECK-DAG: Hello from Thread (0, 1) of 8 threads
// CHECK-DAG: Hello from Thread (1, 1) of 8 threads
// CHECK-DAG: Hello from Thread (2, 1) of 8 threads
// CHECK-DAG: Hello from Thread (3, 1) of 8 threads

// CHECK-DAG: Hello from Thread (0, 0, 0) of 8 threads
// CHECK-DAG: Hello from Thread (1, 0, 0) of 8 threads
// CHECK-DAG: Hello from Thread (2, 0, 0) of 8 threads
// CHECK-DAG: Hello from Thread (3, 0, 0) of 8 threads
// CHECK-DAG: Hello from Thread (0, 1, 0) of 8 threads
// CHECK-DAG: Hello from Thread (1, 1, 0) of 8 threads
// CHECK-DAG: Hello from Thread (2, 1, 0) of 8 threads
// CHECK-DAG: Hello from Thread (3, 1, 0) of 8 threads
