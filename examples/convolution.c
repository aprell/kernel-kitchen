#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "vgpu.h"

#define RADIUS 1
#define FILTER_SIZE (2 * RADIUS + 1)
#define WINDOW_SIZE (FILTER_SIZE * FILTER_SIZE)

__constant__ int weights[FILTER_SIZE][FILTER_SIZE] = {
    {0,  1,  0},
    {1, -4,  1},
    {0,  1,  0}
};

__host__ __device__ int init_pixel(int row, int col, int width) {
    unsigned h = (unsigned)(row * width + col) * 2654435761u;
    return (int)(h >> 24);  // pseudo-random value in 0..255
}

KERNEL(init, (int *A, int width, int height))
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < height && col < width) {
        A[row * width + col] = init_pixel(row, col, width);
    }
END_KERNEL

KERNEL(conv_2D, (const int *A, int *B, int width, int height))
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < height && col < width) {
        int value = 0;
        for (int i = -RADIUS; i <= RADIUS; i++) {
            for (int j = -RADIUS; j <= RADIUS; j++) {
                int row_i = row + i;
                int col_j = col + j;
                if (0 <= row_i && row_i < height && 0 <= col_j && col_j < width) {
                    value += weights[i + RADIUS][j + RADIUS] * A[row_i * width + col_j];
                } // else: zero padding
            }
        }
        B[row * width + col] = value;
    }
END_KERNEL

// Unrolls every pixel's WINDOW_SIZE neighborhood into one column of a
// WINDOW_SIZE x N matrix (N = width * height), so convolution becomes a GEMM
KERNEL(im2col, (const int *A, int *cols, int width, int height))
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < height && col < width) {
        int p = row * width + col;
        for (int i = -RADIUS; i <= RADIUS; i++) {
            for (int j = -RADIUS; j <= RADIUS; j++) {
                int row_i = row + i;
                int col_j = col + j;
                int row_k = (i + RADIUS) * FILTER_SIZE + (j + RADIUS);
                if (0 <= row_i && row_i < height && 0 <= col_j && col_j < width) {
                    cols[row_k * width * height + p] = A[row_i * width + col_j];
                } else {
                    cols[row_k * width * height + p] = 0;
                }
            }
        }
    }
END_KERNEL

// See matmul.c
// For im2col convolution:
//   A = flattened filters (M x K), B = im2col matrix (K x N), C = output image (M x N)
//   M = number of filters (here 1), N = width * height, K = WINDOW_SIZE
KERNEL(matmul, (const int *A, const int *B, int *C, int M, int N, int K))
    #define A(i, j) A[(i) * K + (j)] // M x K
    #define B(i, j) B[(i) * N + (j)] // K x N
    #define C(i, j) C[(i) * N + (j)] // M x N

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < M && j < N) {
        int t = 0;
        for (int k = 0; k < K; k++) {
            t += A(i, k) * B(k, j);
        }
        C(i, j) = t;
    }

    #undef A
    #undef B
    #undef C
END_KERNEL

void print(const int *A, int width, int height) {
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            printf("%5d", A[row * width + col]);
        }
        printf("\n");
    }
}

int main(void) {
    int width = 20;
    int height = 45;
    int *A = (int *)malloc(width * height * sizeof(int));
    int *B = (int *)malloc(width * height * sizeof(int));
    int *C = (int *)malloc(width * height * sizeof(int));

    int *d_A, *d_B;
    CHECK(cudaMalloc((void **)&d_A, width * height * sizeof(int)));
    CHECK(cudaMalloc((void **)&d_B, width * height * sizeof(int)));

    dim3 thread_blocks = dim3(ceil_div(width, 2), ceil_div(height, 4));
    dim3 threads_per_block = dim3(2, 4);
    init(/* <<< */ thread_blocks, threads_per_block /* >>> */, d_A, width, height);

    thread_blocks = dim3(ceil_div(width, 3), ceil_div(height, 2));
    threads_per_block = dim3(3, 2);
    conv_2D(/* <<< */ thread_blocks, threads_per_block /* >>> */, d_A, d_B, width, height);

    CHECK(cudaMemcpy(A, d_A, width * height * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(B, d_B, width * height * sizeof(int), cudaMemcpyDeviceToHost));

    print(A, width, height);
    print(B, width, height);

    int *d_W, *d_cols, *d_C;
    CHECK(cudaMalloc((void **)&d_W, WINDOW_SIZE * sizeof(int)));
    CHECK(cudaMalloc((void **)&d_cols, WINDOW_SIZE * width * height * sizeof(int)));
    CHECK(cudaMalloc((void **)&d_C, width * height * sizeof(int)));

    CHECK(cudaMemcpyFromSymbol(d_W, weights, WINDOW_SIZE * sizeof(int), 0, cudaMemcpyDeviceToDevice));

    im2col(/* <<< */ thread_blocks, threads_per_block /* >>> */, d_A, d_cols, width, height);

    thread_blocks = dim3(ceil_div(width * height, 8), 1);
    threads_per_block = dim3(8, 1);
    matmul(/* <<< */ thread_blocks, threads_per_block /* >>> */, d_W, d_cols, d_C, 1, width * height, WINDOW_SIZE);

    CHECK(cudaMemcpy(C, d_C, width * height * sizeof(int), cudaMemcpyDeviceToHost));

    int x = 0;
    for (int i = 0; i < width * height; i++) {
        if (B[i] != C[i]) {
            if (x++ < 5) {
                printf("Mismatch at (%d, %d): conv = %d, im2col + matmul = %d\n", i / width, i % width, B[i], C[i]);
            }
        }
    }

    CHECK(cudaFree(d_A));
    CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_W));
    CHECK(cudaFree(d_cols));
    CHECK(cudaFree(d_C));

    free(A);
    free(B);
    free(C);

    return 0;
}

// CHECK:    0  158   60  218  120   23  181   83  241  143   46  204  106    8  167   69  227  129   31  190
// CHECK:   92  250  152   54  213  115   17  175   78  236  138   40  198  101    3  161   63  222  124   26
// CHECK:  184   86  245  147   49  207  109   12  170   72  230  133   35  193   95  253  156   58  216  118
// CHECK:   21  179   81  239  141   44  202  104    6  164   67  225  127   29  188   90  248  150   52  211
// CHECK:  113   15  173   75  234  136   38  196   99    1  159   61  219  122   24  182   84  243  145   47
// CHECK:  205  107   10  168   70  228  130   33  191   93  251  154   56  214  116   18  177   79  237  139
// CHECK:   42  200  102    4  162   65  223  125   27  185   88  246  148   50  209  111   13  171   73  232
// CHECK:  134   36  194   96  255  157   59  217  120   22  180   82  240  143   45  203  105    8  166   68
// CHECK:  226  128   31  189   91  249  151   54  212  114   16  175   77  235  137   39  198  100    2  160
// CHECK:   63  221  123   25  183   86  244  146   48  206  109   11  169   71  230  132   34  192   94  253
// CHECK:  155   57  215  117   20  178   80  238  141   43  201  103    5  164   66  224  126   29  187   89
// CHECK:  247  149   52  210  112   14  172   75  233  135   37  196   98    0  158   60  219  121   23  181
// CHECK:   84  242  144   46  204  107    9  167   69  227  130   32  190   92  251  153   55  213  115   18
// CHECK:  176   78  236  138   41  199  101    3  162   64  222  124   26  185   87  245  147   50  208  110
// CHECK:   12  170   73  231  133   35  193   96  254  156   58  217  119   21  179   81  240  142   44  202
// CHECK:  105    7  165   67  225  128   30  188   90  248  151   53  211  113   16  174   76  234  136   39
// CHECK:  197   99    1  159   62  220  122   24  183   85  243  145   47  206  108   10  168   71  229  131
// CHECK:   33  191   94  252  154   56  214  117   19  177   79  238  140   42  200  102    5  163   65  223
// CHECK:  126   28  186   88  246  149   51  209  111   13  172   74  232  134   37  195   97  255  157   60
// CHECK:  218  120   22  180   83  241  143   45  204  106    8  166   68  227  129   31  189   92  250  152
// CHECK:   54  212  115   17  175   77  235  138   40  198  100    3  161   63  221  123   26  184   86  244
// CHECK:  147   49  207  109   11  170   72  230  132   34  193   95  253  155   58  216  118   20  178   81
// CHECK:  239  141   43  201  104    6  164   66  225  127   29  187   89  248  150   52  210  113   15  173
// CHECK:   75  233  136   38  196   98    0  159   61  219  121   24  182   84  242  144   47  205  107    9
// CHECK:  168   70  228  130   32  191   93  251  153   55  214  116   18  176   79  237  139   41  199  102
// CHECK:    4  162   64  223  125   27  185   87  246  148   50  208  110   13  171   73  231  134   36  194
// CHECK:   96  254  157   59  217  119   21  180   82  240  142   45  203  105    7  165   68  226  128   30
// CHECK:  189   91  249  151   53  212  114   16  174   76  235  137   39  197  100    2  160   62  220  123
// CHECK:   25  183   85  244  146   48  206  108   11  169   71  229  131   34  192   94  252  155   57  215
// CHECK:  117   19  178   80  238  140   42  201  103    5  163   66  224  126   28  186   89  247  149   51
// CHECK:  210  112   14  172   74  233  135   37  195   97    0  158   60  218  121   23  181   83  241  144
// CHECK:   46  204  106    9  167   69  227  129   32  190   92  250  152   55  213  115   17  176   78  236
// CHECK:  138   40  199  101    3  161   63  222  124   26  184   87  245  147   49  207  110   12  170   72
// CHECK:  231  133   35  193   95  254  156   58  216  118   21  179   81  239  142   44  202  104    6  165
// CHECK:   67  225  127   30  188   90  248  150   53  211  113   15  173   76  234  136   38  197   99    1
// CHECK:  159   61  220  122   24  182   84  243  145   47  205  108   10  168   70  228  131   33  191   93
// CHECK:  252  154   56  214  116   19  177   79  237  139   42  200  102    4  163   65  223  125   27  186
// CHECK:   88  246  148   51  209  111   13  171   74  232  134   36  194   97  255  157   59  218  120   22
// CHECK:  180   82  241  143   45  203  105    8  166   68  226  129   31  189   91  249  152   54  212  114
// CHECK:   17  175   77  235  137   40  198  100    2  160   63  221  123   25  184   86  244  146   48  207
// CHECK:  109   11  169   72  230  132   34  192   95  253  155   57  215  118   20  178   80  239  141   43
// CHECK:  201  103    6  164   66  224  126   29  187   89  247  150   52  210  112   14  173   75  233  135
// CHECK:   38  196   98    0  158   61  219  121   23  181   84  242  144   46  205  107    9  167   69  228
// CHECK:  130   32  190   93  251  153   55  213  116   18  176   78  236  139   41  199  101    4  162   64
// CHECK:  222  124   27  185   87  245  147   50  208  110   12  171   73  231  133   35  194   96  254  156

// CHECK:  250 -322  288 -638  -26  324 -601  265 -660  -49  301 -624  -14  342 -588  279 -647  -36  319 -703
// CHECK:   66 -512    1  514 -514    0  512 -510  510 -513    0  513 -510   -2  512 -256  514 -514   -1  328
// CHECK: -537  514 -514   -1  512 -511    2  510 -512  512 -510   -2  511 -512  257 -510   -2  512 -512  -19
// CHECK:  392 -513  512 -512    2  510 -513    0  513 -510  510 -512    0  514 -514  511 -512    1  514 -627
// CHECK: -211  512 -511  514 -514    0  512 -510   -2  511 -256  513 -510   -2  512 -512  514 -514   -1  307
// CHECK: -558    2  510 -513  512 -511    2  510 -512  256 -510   -2  511 -512    1  514 -514  512 -512  -40
// CHECK:  371 -513    0  512 -254  510 -513    0  513 -510  510 -512    0  514 -514   -1  512 -511  514 -648
// CHECK: -232  512 -511  258 -514    0  512 -510   -2  511 -512  513 -510   -2  512 -512    2  510 -513  286
// CHECK: -579    2  510 -513  512 -511    2  510 -512    0  514 -514  511 -512    1  514 -514    0  512 -317
// CHECK:  350 -513    0  512 -510  510 -513    0  513 -510   -2  512 -512  514 -514   -1  512 -511  258 -669
// CHECK: -253  512 -511    2  510 -512  512 -510   -2  511 -512    1  514 -514  512 -512    2  510 -513  265
// CHECK: -600    2  510 -513    0  513 -510  510 -512    0  514 -514   -1  512 -255  514 -514    0  512 -594
// CHECK:  329 -513    0  512 -510   -2  511 -512  513 -510   -2  512 -512  258 -514   -1  512 -511    2  334
// CHECK: -530  512 -511    2  510 -512    0  514 -258  511 -512    1  514 -514  512 -512    2  510 -513  -12
// CHECK:  403 -510  510 -513    0  513 -510  254 -512    0  514 -514   -1  512 -511  514 -514    0  512 -615
// CHECK: -204  511 -512  512 -510   -2  511 -512  513 -510   -2  512 -512    2  510 -513  512 -511    2  313
// CHECK: -551    0  513 -254  510 -512    0  514 -514  511 -512    1  514 -514    0  512 -510  510 -513  -33
// CHECK:  382 -510  254 -513    0  513 -510   -2  512 -512  514 -514   -1  512 -511    2  510 -256  512 -636
// CHECK: -225  511 -512  512 -510   -2  511 -512    1  514 -514  512 -512    2  510 -513  256 -511    2  292
// CHECK: -572    0  513 -510  510 -512    0  514 -514   -1  512 -511  514 -514    0  512 -510  510 -513  -54
// CHECK:  361 -510   -2  511 -512  513 -510   -2  512 -512    2  510 -257  512 -511    2  510 -512  512 -657
// CHECK: -246  511 -512    0  514 -514  511 -512    1  514 -514  256 -512    2  510 -513    0  513 -510  271
// CHECK: -593    0  513 -510   -2  512 -512  514 -514   -1  512 -511  514 -514    0  512 -510   -2  511 -587
// CHECK:  340 -510   -2  511 -512    1  514 -258  512 -512    2  510 -513  512 -511    2  510 -512    0  346
// CHECK: -523  511 -512    1  514 -514  255 -512    1  514 -514    0  512 -510  510 -513    0  513 -510   -6
// CHECK:  410 -256  514 -514   -1  512 -512  514 -514   -1  512 -511    2  510 -512  512 -510   -2  511 -608
// CHECK:   63 -510   -2  512 -512    1  514 -514  512 -512    2  510 -513    0  513 -510  510 -512    0  325
// CHECK: -544  511 -512    1  514 -514   -1  512 -511  514 -514    0  512 -510   -2  511 -256  513 -510  -27
// CHECK:  389 -512  514 -514   -1  512 -512    2  510 -513  512 -511    2  510 -512  256 -510   -2  511 -629
// CHECK: -214  514 -514  512 -512    1  514 -514    0  512 -510  510 -513    0  513 -510  510 -512    0  304
// CHECK: -565   -1  512 -511  514 -514   -1  512 -511    2  510 -256  512 -510   -2  511 -512  513 -510  -48
// CHECK:  368 -512    2  510 -513  512 -512    2  510 -513  256 -511    2  510 -512    0  514 -514  511 -650
// CHECK: -235  514 -514    0  512 -255  514 -514    0  512 -510  510 -513    0  513 -510   -2  512 -512  283
// CHECK: -586   -1  512 -511  258 -514   -1  512 -511    2  510 -512  512 -510   -2  511 -512    1  514 -581
// CHECK:  347 -512    2  510 -513  512 -512    2  510 -513    0  513 -510  510 -512    0  514 -514   -1  353
// CHECK: -256  514 -514    0  512 -511  514 -514    0  512 -510   -2  511 -512  513 -510   -2  512 -512    6
// CHECK: -607   -1  512 -511    2  510 -513  512 -511    2  510 -512    0  514 -258  511 -512    1  514 -602
// CHECK:  326 -512    2  510 -513    0  512 -510  510 -513    0  513 -510  254 -512    0  514 -514   -1  332
// CHECK: -533  514 -514    0  512 -511    2  510 -512  512 -510   -2  511 -512  513 -510   -2  512 -512  -15
// CHECK:  396 -513  512 -511    2  510 -513    0  513 -254  510 -512    0  514 -514  511 -512    1  514 -623
// CHECK: -207  512 -510  510 -513    0  512 -510  254 -513    0  513 -510   -2  512 -512  514 -514   -1  311
// CHECK: -554    2  510 -512  512 -511    2  510 -512  512 -510   -2  511 -512    1  514 -514  512 -512  -36
// CHECK:  375 -513    0  513 -254  510 -513    0  513 -510  510 -512    0  514 -514   -1  512 -511  514 -644
// CHECK: -228  512 -510  254 -513    0  512 -510   -2  511 -512  513 -510   -2  512 -512    2  510 -257  290
// CHECK: -634 -215  391 -533  333 -593 -238  368 -556 -202  409 -521  346 -579 -225  386 -544   68 -602 -306

// CHECK-NOT: Mismatch
