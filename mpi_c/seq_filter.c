/*
 * seq_filter.c - Standalone Sequential Baseline Image Filter
 *
 * Companion baseline to pfilter.c from:
 * "Performance Evaluation of Parallel Image Filtering Using MPI"
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int clamp_u8(double val) {
    long rounded = llround(val);
    if (rounded < 0) return 0;
    if (rounded > 255) return 255;
    return (int)rounded;
}

static double wall_seconds(void) {
#if defined(_WIN32)
    return (double)clock() / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static void generate_image(unsigned char *buf, int H, int W, unsigned int seed) {
    uint64_t state = (uint64_t)seed + 1ULL;
    size_t n = (size_t)H * (size_t)W;
    for (size_t i = 0; i < n; i++) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i] = (unsigned char)((state >> 32) & 0xFF);
    }
}

int main(int argc, char **argv) {
    int H = (argc > 1) ? atoi(argv[1]) : 1024;
    int W = (argc > 2) ? atoi(argv[2]) : 1024;
    int K = (argc > 3) ? atoi(argv[3]) : 3;
    unsigned int seed = (argc > 4) ? (unsigned int)atoi(argv[4]) : 42;

    if (K < 3 || (K % 2) == 0) {
        fprintf(stderr, "Error: K must be an odd integer >= 3\n");
        return 1;
    }

    int h = (K - 1) / 2;
    unsigned char *in = (unsigned char *)malloc((size_t)H * (size_t)W);
    unsigned char *out = (unsigned char *)malloc((size_t)H * (size_t)W);
    double *kernel = (double *)malloc((size_t)(K * K) * sizeof(double));
    double w = 1.0 / (double)(K * K);
    for (int i = 0; i < K * K; i++) kernel[i] = w;

    generate_image(in, H, W, seed);

    double t0 = wall_seconds();
    for (int r = 0; r < H; r++) {
        for (int c = 0; c < W; c++) {
            double acc = 0.0;
            for (int kr = -h; kr <= h; kr++) {
                int rr = r + kr;
                if (rr < 0 || rr >= H) continue;
                const unsigned char *row_ptr = in + (size_t)rr * W;
                const int kbase = (kr + h) * K;
                for (int kc = -h; kc <= h; kc++) {
                    int cc = c + kc;
                    if (cc < 0 || cc >= W) continue;
                    acc += kernel[kbase + (kc + h)] * (double)row_ptr[cc];
                }
            }
            out[(size_t)r * W + c] = (unsigned char)clamp_u8(acc);
        }
    }
    double elapsed = wall_seconds() - t0;

    printf("%d,%d,%d,1,sequential,box,zero,%.9f\n", H, W, K, elapsed);

    free(in);
    free(out);
    free(kernel);
    return 0;
}
