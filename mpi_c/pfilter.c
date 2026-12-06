/*
 * pfilter.c - Parallel Image Filtering Using MPI
 *
 * Implements the row-wise domain decomposition and halo-exchange algorithm from:
 * "Performance Evaluation of Parallel Image Filtering Using MPI"
 * (Akshay Kumar, Sudha Kamshetty - MSRIT, Bengaluru)
 *
 * Features:
 *   - Positional CLI compatible with paper Section V-E:
 *       mpirun -np <p> ./pfilter <H> <W> <K> [options]
 *   - Modes:
 *       row     : 1D row-wise decomposition with MPI_Sendrecv (Algorithm 1)
 *       overlap : 1D row-wise with MPI_Isend/MPI_Irecv overlapped with inner rows
 *   - Kernels: box, gaussian, sobel_x, sobel_y, sobel_mag, sharpen
 *   - Edge rules: zero, replicate
 *   - Deterministic seeded random input or PGM (P5) file I/O
 *   - Pixel-by-pixel verification against sequential reference (--verify)
 *   - Detailed CSV output (scatter, halo, compute, filter, gather, total, imbalance)
 */

#include <math.h>
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    KERNEL_BOX = 0,
    KERNEL_GAUSSIAN,
    KERNEL_SOBEL_X,
    KERNEL_SOBEL_Y,
    KERNEL_SOBEL_MAG,
    KERNEL_SHARPEN
} KernelType;

typedef enum {
    BORDER_ZERO = 0,
    BORDER_REPLICATE
} BorderType;

typedef enum {
    MODE_ROW = 0,
    MODE_OVERLAP
} ExecMode;

static int clamp_u8(double val) {
    long rounded = llround(val);
    if (rounded < 0) return 0;
    if (rounded > 255) return 255;
    return (int)rounded;
}

static KernelType parse_kernel(const char *s) {
    if (strcmp(s, "box") == 0) return KERNEL_BOX;
    if (strcmp(s, "gaussian") == 0) return KERNEL_GAUSSIAN;
    if (strcmp(s, "sobel_x") == 0) return KERNEL_SOBEL_X;
    if (strcmp(s, "sobel_y") == 0) return KERNEL_SOBEL_Y;
    if (strcmp(s, "sobel_mag") == 0) return KERNEL_SOBEL_MAG;
    if (strcmp(s, "sharpen") == 0) return KERNEL_SHARPEN;
    fprintf(stderr, "Unknown kernel '%s', defaulting to box\n", s);
    return KERNEL_BOX;
}

static const char *kernel_str(KernelType k) {
    switch (k) {
        case KERNEL_BOX: return "box";
        case KERNEL_GAUSSIAN: return "gaussian";
        case KERNEL_SOBEL_X: return "sobel_x";
        case KERNEL_SOBEL_Y: return "sobel_y";
        case KERNEL_SOBEL_MAG: return "sobel_mag";
        case KERNEL_SHARPEN: return "sharpen";
        default: return "box";
    }
}

static void build_kernel(KernelType ktype, int K, double *kernel, double *kernel2) {
    int h = (K - 1) / 2;
    if (ktype == KERNEL_BOX) {
        double w = 1.0 / (double)(K * K);
        for (int i = 0; i < K * K; i++) kernel[i] = w;
    } else if (ktype == KERNEL_GAUSSIAN) {
        double sigma = 0.3 * ((K - 1) * 0.5 - 1.0) + 0.8;
        if (sigma < 0.8) sigma = 0.8;
        double sum = 0.0;
        for (int r = -h; r <= h; r++) {
            for (int c = -h; c <= h; c++) {
                double v = exp(-(double)(r * r + c * c) / (2.0 * sigma * sigma));
                kernel[(r + h) * K + (c + h)] = v;
                sum += v;
            }
        }
        for (int i = 0; i < K * K; i++) kernel[i] /= sum;
    } else if (ktype == KERNEL_SHARPEN) {
        double w = -1.0 / (double)(K * K);
        for (int i = 0; i < K * K; i++) kernel[i] = w;
        kernel[h * K + h] += 2.0;
    } else {
        /* Sobel X / Y / Magnitude */
        double *gx = (double *)malloc((size_t)(K * K) * sizeof(double));
        if (K == 3) {
            double s3[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
            memcpy(gx, s3, sizeof(s3));
        } else {
            double sigma = (double)K / 4.0;
            if (sigma < 0.8) sigma = 0.8;
            double *sm = (double *)malloc((size_t)K * sizeof(double));
            double *dv = (double *)malloc((size_t)K * sizeof(double));
            double sm_sum = 0.0, dv_abs = 0.0;
            for (int i = 0; i < K; i++) {
                double ax = (double)(i - h);
                double g = exp(-(ax * ax) / (2.0 * sigma * sigma));
                sm[i] = g;
                sm_sum += g;
                dv[i] = -ax / (sigma * sigma) * g;
                dv_abs += fabs(dv[i]);
            }
            double dv_scale = (dv_abs > 0.0) ? (4.0 / dv_abs) : 1.0;
            for (int i = 0; i < K; i++) {
                sm[i] /= sm_sum;
                dv[i] *= dv_scale;
            }
            for (int r = 0; r < K; r++) {
                for (int c = 0; c < K; c++) {
                    gx[r * K + c] = sm[r] * dv[c];
                }
            }
            free(sm);
            free(dv);
        }

        if (ktype == KERNEL_SOBEL_X) {
            memcpy(kernel, gx, (size_t)(K * K) * sizeof(double));
        } else if (ktype == KERNEL_SOBEL_Y) {
            for (int r = 0; r < K; r++)
                for (int c = 0; c < K; c++)
                    kernel[r * K + c] = gx[c * K + r];
        } else {
            memcpy(kernel, gx, (size_t)(K * K) * sizeof(double));
            for (int r = 0; r < K; r++)
                for (int c = 0; c < K; c++)
                    kernel2[r * K + c] = gx[c * K + r];
        }
        free(gx);
    }
}

/* Section V-C exact two-call MPI_Sendrecv halo exchange */
static void exchange_halo(unsigned char *local, int myRows, int W, int h, int up, int down) {
    if (h == 0) return;
    MPI_Sendrecv(local + (size_t)h * W, h * W, MPI_UNSIGNED_CHAR, up, 0,
                 local + (size_t)(h + myRows) * W, h * W, MPI_UNSIGNED_CHAR, down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(local + (size_t)myRows * W, h * W, MPI_UNSIGNED_CHAR, down, 1,
                 local, h * W, MPI_UNSIGNED_CHAR, up, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

static void fill_vertical_boundaries(unsigned char *local, int myRows, int W, int h,
                                     int rank, int size, BorderType border) {
    if (h == 0) return;
    if (rank == 0) {
        for (int r = 0; r < h; r++) {
            if (border == BORDER_ZERO) {
                memset(local + (size_t)r * W, 0, (size_t)W);
            } else {
                memcpy(local + (size_t)r * W, local + (size_t)h * W, (size_t)W);
            }
        }
    }
    if (rank == size - 1) {
        for (int r = 0; r < h; r++) {
            unsigned char *dst = local + (size_t)(h + myRows + r) * W;
            if (border == BORDER_ZERO) {
                memset(dst, 0, (size_t)W);
            } else {
                memcpy(dst, local + (size_t)(h + myRows - 1) * W, (size_t)W);
            }
        }
    }
}

static void apply_kernel_rows(const unsigned char *local, unsigned char *out,
                              int start_row, int end_row, int W, int K,
                              KernelType ktype, BorderType border,
                              const double *kernel, const double *kernel2) {
    int h = (K - 1) / 2;
    for (int r = start_row; r < end_row; r++) {
        const int src_center_r = r + h;
        unsigned char *out_row = out + (size_t)r * W;
        for (int c = 0; c < W; c++) {
            double acc1 = 0.0;
            double acc2 = 0.0;
            for (int kr = -h; kr <= h; kr++) {
                const unsigned char *in_row = local + (size_t)(src_center_r + kr) * W;
                const int kbase = (kr + h) * K;
                for (int kc = -h; kc <= h; kc++) {
                    int cc = c + kc;
                    unsigned char px;
                    if (cc < 0) {
                        px = (border == BORDER_ZERO) ? 0 : in_row[0];
                    } else if (cc >= W) {
                        px = (border == BORDER_ZERO) ? 0 : in_row[W - 1];
                    } else {
                        px = in_row[cc];
                    }
                    double k1 = kernel[kbase + (kc + h)];
                    acc1 += k1 * (double)px;
                    if (ktype == KERNEL_SOBEL_MAG) {
                        acc2 += kernel2[kbase + (kc + h)] * (double)px;
                    }
                }
            }
            if (ktype == KERNEL_SOBEL_MAG) {
                out_row[c] = (unsigned char)clamp_u8(hypot(acc1, acc2));
            } else if (ktype == KERNEL_SOBEL_X || ktype == KERNEL_SOBEL_Y) {
                out_row[c] = (unsigned char)clamp_u8(fabs(acc1));
            } else {
                out_row[c] = (unsigned char)clamp_u8(acc1);
            }
        }
    }
}

static void apply_kernel(const unsigned char *local, unsigned char *out,
                         int myRows, int W, int K,
                         KernelType ktype, BorderType border,
                         const double *kernel, const double *kernel2) {
    apply_kernel_rows(local, out, 0, myRows, W, K, ktype, border, kernel, kernel2);
}

static unsigned char *read_pgm(const char *path, int *H_out, int *W_out) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    char magic[16];
    if (fscanf(fp, "%15s", magic) != 1 || strcmp(magic, "P5") != 0) {
        fclose(fp);
        return NULL;
    }
    int c = fgetc(fp);
    while (c == '#' || c == ' ' || c == '\n' || c == '\r' || c == '\t') {
        if (c == '#') {
            while (c != '\n' && c != EOF) c = fgetc(fp);
        }
        c = fgetc(fp);
    }
    ungetc(c, fp);
    int W = 0, H = 0, maxval = 0;
    if (fscanf(fp, "%d %d %d", &W, &H, &maxval) != 3) {
        fclose(fp);
        return NULL;
    }
    fgetc(fp); /* consume single whitespace byte after maxval */
    size_t n = (size_t)H * (size_t)W;
    unsigned char *buf = (unsigned char *)malloc(n);
    if (!buf || fread(buf, 1, n, fp) != n) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *H_out = H;
    *W_out = W;
    return buf;
}

static int write_pgm(const char *path, const unsigned char *buf, int H, int W) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    fprintf(fp, "P5\n%d %d\n255\n", W, H);
    fwrite(buf, 1, (size_t)H * (size_t)W, fp);
    fclose(fp);
    return 0;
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
    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int H = 1024, W = 1024, K = 3;
    unsigned int seed = 42;
    KernelType ktype = KERNEL_BOX;
    BorderType border = BORDER_ZERO;
    ExecMode mode = MODE_ROW;
    const char *in_path = NULL;
    const char *out_path = NULL;
    int verify = 0;
    int print_header = 0;

    /* Support both positional `$H $W $K` (Section V-E) and --flags */
    int pos = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--kernel") == 0 && i + 1 < argc) {
            ktype = parse_kernel(argv[++i]);
        } else if (strcmp(argv[i], "--border") == 0 && i + 1 < argc) {
            const char *b = argv[++i];
            border = (strcmp(b, "replicate") == 0) ? BORDER_REPLICATE : BORDER_ZERO;
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            mode = (strcmp(m, "overlap") == 0) ? MODE_OVERLAP : MODE_ROW;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (unsigned int)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--input") == 0 && i + 1 < argc) {
            in_path = argv[++i];
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--verify") == 0) {
            verify = 1;
        } else if (strcmp(argv[i], "--header") == 0) {
            print_header = 1;
        } else if (argv[i][0] != '-') {
            if (pos == 0) H = atoi(argv[i]);
            else if (pos == 1) W = atoi(argv[i]);
            else if (pos == 2) K = atoi(argv[i]);
            pos++;
        }
    }

    if (K < 3 || (K % 2) == 0) {
        if (rank == 0) fprintf(stderr, "Error: K must be an odd integer >= 3 (got %d)\n", K);
        MPI_Finalize();
        return 1;
    }

    unsigned char *image = NULL;
    unsigned char *result = NULL;
    if (rank == 0) {
        if (in_path) {
            image = read_pgm(in_path, &H, &W);
            if (!image) {
                fprintf(stderr, "Error: failed to read PGM P5 file '%s'\n", in_path);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        } else {
            image = (unsigned char *)malloc((size_t)H * (size_t)W);
            if (!image) MPI_Abort(MPI_COMM_WORLD, 1);
            generate_image(image, H, W, seed);
        }
        result = (unsigned char *)malloc((size_t)H * (size_t)W);
        if (!result) MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Algorithm 1 Step 1: Broadcast H and W */
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int h = (K - 1) / 2;

    /* Algorithm 1 Step 2: Compute own rows, counts and displacements */
    int *counts = (int *)malloc((size_t)size * sizeof(int));
    int *displs = (int *)malloc((size_t)size * sizeof(int));
    int base = H / size;
    int rem = H % size;
    int offset = 0;
    int max_rows = 0;
    for (int r = 0; r < size; r++) {
        int rows_r = base + (r < rem ? 1 : 0);
        if (rows_r < h) {
            if (rank == 0) {
                fprintf(stderr, "Error: rank %d has %d rows < halo h=%d\n", r, rows_r, h);
            }
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (rows_r > max_rows) max_rows = rows_r;
        counts[r] = rows_r * W;
        displs[r] = offset;
        offset += counts[r];
    }

    int myRows = base + (rank < rem ? 1 : 0);
    unsigned char *local = (unsigned char *)calloc((size_t)(myRows + 2 * h) * (size_t)W, 1);
    unsigned char *out = (unsigned char *)malloc((size_t)myRows * (size_t)W);
    double *kernel = (double *)malloc((size_t)(K * K) * sizeof(double));
    double *kernel2 = (double *)malloc((size_t)(K * K) * sizeof(double));
    build_kernel(ktype, K, kernel, kernel2);

    int up = (rank > 0) ? (rank - 1) : MPI_PROC_NULL;
    int down = (rank < size - 1) ? (rank + 1) : MPI_PROC_NULL;

    /* Section V-A: Timed region */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    MPI_Scatterv(image, counts, displs, MPI_UNSIGNED_CHAR,
                 local + (size_t)h * W, counts[rank], MPI_UNSIGNED_CHAR,
                 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_filter0 = MPI_Wtime();
    double t_scatter = t_filter0 - t_start;
    double t_halo = 0.0, t_compute = 0.0;

    if (mode == MODE_ROW) {
        exchange_halo(local, myRows, W, h, up, down);
        double t_after_halo = MPI_Wtime();
        t_halo = t_after_halo - t_filter0;

        fill_vertical_boundaries(local, myRows, W, h, rank, size, border);
        apply_kernel(local, out, myRows, W, K, ktype, border, kernel, kernel2);
        t_compute = MPI_Wtime() - t_after_halo;
    } else {
        /* Non-blocking Isend/Irecv overlapped with interior rows (Section VII) */
        MPI_Request reqs[4];
        int nreq = 0;
        if (h > 0 && size > 1) {
            MPI_Irecv(local + (size_t)(h + myRows) * W, h * W, MPI_UNSIGNED_CHAR, down, 0, MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Irecv(local, h * W, MPI_UNSIGNED_CHAR, up, 1, MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(local + (size_t)h * W, h * W, MPI_UNSIGNED_CHAR, up, 0, MPI_COMM_WORLD, &reqs[nreq++]);
            MPI_Isend(local + (size_t)myRows * W, h * W, MPI_UNSIGNED_CHAR, down, 1, MPI_COMM_WORLD, &reqs[nreq++]);
        }
        double t_c0 = MPI_Wtime();
        if (myRows > 2 * h) {
            apply_kernel_rows(local, out, h, myRows - h, W, K, ktype, border, kernel, kernel2);
        }
        double t_h0 = MPI_Wtime();
        if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        fill_vertical_boundaries(local, myRows, W, h, rank, size, border);
        t_halo = MPI_Wtime() - t_h0;

        double t_c1 = MPI_Wtime();
        if (myRows <= 2 * h) {
            apply_kernel_rows(local, out, 0, myRows, W, K, ktype, border, kernel, kernel2);
        } else {
            apply_kernel_rows(local, out, 0, h, W, K, ktype, border, kernel, kernel2);
            apply_kernel_rows(local, out, myRows - h, myRows, W, K, ktype, border, kernel, kernel2);
        }
        t_compute = (t_h0 - t_c0) + (MPI_Wtime() - t_c1);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_filter_end = MPI_Wtime();
    double t_filter = t_filter_end - t_filter0;

    MPI_Gatherv(out, counts[rank], MPI_UNSIGNED_CHAR,
                result, counts, displs, MPI_UNSIGNED_CHAR,
                0, MPI_COMM_WORLD);

    double t_end = MPI_Wtime();
    double t_gather = t_end - t_filter_end;
    double t_total = t_end - t_start;

    double tmax_scatter = 0, tmax_halo = 0, tmax_compute = 0;
    double tmax_filter = 0, tmax_gather = 0, tmax_total = 0;
    MPI_Reduce(&t_scatter, &tmax_scatter, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_halo, &tmax_halo, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_compute, &tmax_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_filter, &tmax_filter, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_gather, &tmax_gather, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total, &tmax_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int exit_code = 0;
    if (rank == 0) {
        double imbalance = (double)max_rows / ((double)H / (double)size);
        int mismatches = -1;
        if (verify) {
            unsigned char *seq_in = (unsigned char *)calloc((size_t)(H + 2 * h) * (size_t)W, 1);
            unsigned char *seq_out = (unsigned char *)malloc((size_t)H * (size_t)W);
            memcpy(seq_in + (size_t)h * W, image, (size_t)H * (size_t)W);
            fill_vertical_boundaries(seq_in, H, W, h, 0, 1, border);
            apply_kernel(seq_in, seq_out, H, W, K, ktype, border, kernel, kernel2);
            mismatches = 0;
            for (size_t idx = 0; idx < (size_t)H * (size_t)W; idx++) {
                if (seq_out[idx] != result[idx]) mismatches++;
            }
            free(seq_in);
            free(seq_out);
            if (mismatches > 0) {
                fprintf(stderr, "VERIFICATION FAILED: %d mismatched pixels!\n", mismatches);
                exit_code = 2;
            }
        }
        if (out_path) {
            write_pgm(out_path, result, H, W);
        }
        if (print_header) {
            printf("H,W,K,p,mode,kernel,border,t_scatter,t_halo,t_compute,t_filter,t_gather,t_total,load_imbalance,mismatches\n");
        }
        printf("%d,%d,%d,%d,%s,%s,%s,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.6f,%d\n",
               H, W, K, size,
               (mode == MODE_OVERLAP) ? "overlap" : "row",
               kernel_str(ktype),
               (border == BORDER_REPLICATE) ? "replicate" : "zero",
               tmax_scatter, tmax_halo, tmax_compute, tmax_filter, tmax_gather, tmax_total,
               imbalance, mismatches);
    }

    free(counts);
    free(displs);
    free(local);
    free(out);
    free(kernel);
    free(kernel2);
    if (rank == 0) {
        free(image);
        free(result);
    }

    MPI_Finalize();
    return exit_code;
}
