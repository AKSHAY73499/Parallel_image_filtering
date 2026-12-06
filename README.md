# Performance Evaluation of Parallel Image Filtering Using MPI

Complete software implementation, pixel-exact verification suite, Hockney analytical cost simulator, empirical benchmarking framework, C + MPI reference implementation, and interactive Streamlit dashboard based on the research paper:

> **Performance Evaluation of Parallel Image Filtering Using MPI**  
> Akshay Kumar, Sudha Kamshetty — Department of Information Science, MSRIT, Bengaluru

---

## Project Description

2D spatial convolution (image filtering) applies a $K \times K$ kernel to every pixel of an $H \times W$ 8-bit grayscale image. Because each output pixel depends on a neighborhood of radius $h = (K - 1) / 2$ around it, partitioning an image across $p$ distributed-memory MPI ranks requires exchanging **halo (ghost) rows/columns** between neighboring ranks prior to local filtering.

This repository implements and evaluates the full parallel pipeline end-to-end:

1. **Distributed-Memory Multi-Process Engine (`src/mpi_engine.py`)**:
   - Uses isolated OS processes communicating strictly via point-to-point OS pipes (`_PipeComm`, no shared memory between ranks) to model true distributed-memory MPI semantics in Python.
   - **`mode="row"`**: Contiguous 1D row-wise domain decomposition (`H / p` rows plus remainder to the first `H % p` ranks) with deadlock-free two-call `MPI_Sendrecv`-style halo exchange and `MPI_PROC_NULL` boundary handling.
   - **`mode="overlap"`**: Non-blocking `Isend`/`Irecv` halo exchange overlapped with interior row filtering `[h : myRows - h]`.
   - **`mode="2d"`**: Automatic 2D processor grid factoring ($P_r \times P_c$ via `choose_2d_grid`) with 4-neighbor (North/South/East/West + corner) halo exchange.
2. **Native C + MPI Reference Implementation (`mpi_c/pfilter.c`, `mpi_c/seq_filter.c`)**:
   - Standard C + MPI implementation matching Algorithm 1 and Section V-A/B/C/E (`row` via `MPI_Sendrecv` and `overlap` via `MPI_Isend`/`MPI_Irecv`), buildable via `Makefile` or `CMakeLists.txt`.
3. **Spatial Kernels & Pixel-Exact Verification (`src/filters.py`)**:
   - Supports 6 kernels (`box`, `gaussian`, `sobel_x`, `sobel_y`, `sobel_mag`, `sharpen`) across odd kernel sizes ($K \ge 3$) and `zero` / `replicate` global boundary rules.
   - Guarantees `max_abs_diff = 0` (zero mismatched pixels) against `sequential_filter` across all decomposition modes.
4. **Analytical Cost Model (`src/cost_model.py`)**:
   - Implements Equations (1)–(10) and Tables I–III using the Hockney communication model $T_{\text{msg}}(m) = \alpha + \beta m$, separating **filtering-only** time ($T_{\text{comp}} + T_{\text{halo}}$) from **end-to-end** time ($T_{\text{scatter}} + T_{\text{filter}} + T_{\text{gather}}$), and computing Speedup $S(p)$, Efficiency $E(p)$, Karp–Flatt serial fraction $e$, and Load Imbalance $I$.
5. **Reproducible Benchmarks, Paper Figures & Interactive UI (`scripts/`, `app.py`)**:
   - Automated strong scaling, weak scaling, kernel-size sweep, and decomposition mode comparisons (`scripts/run_benchmarks.py`, `scripts/generate_paper_figures.py`) saved under `results/`.
   - 3-tab Streamlit dashboard (`app.py`) for interactive parallel filtering & halo visualization, analytical cost modeling (Figs. 1–5), and empirical scaling inspection.

---

## Architecture & Workflow Diagrams

### 1. System Architecture

```mermaid
flowchart TB
    subgraph Inputs["Image Inputs"]
        S["sample_images/*.png"]
        U["User Upload (PNG/JPG/PGM/BMP/TIF)"]
        G["Synthetic Generator<br/>(geometric / checkerboard / random)"]
    end

    subgraph Core["Core Modules (src/)"]
        F["filters.py<br/>Kernels, Border Padding, Sequential Baseline,<br/>verify_pixel_exact()"]
        M["mpi_engine.py<br/>OS-Pipe Distributed Engine<br/>Modes: row | overlap | 2d"]
        C["cost_model.py<br/>Hockney Model Eq. (1)-(10)<br/>S(p), E(p), Karp-Flatt e, Imbalance I"]
    end

    subgraph Native["C + MPI Reference (mpi_c/)"]
        PC["pfilter.c & seq_filter.c<br/>MPI_Sendrecv / MPI_Isend+Irecv"]
    end

    subgraph Runners["Verification, Benchmarks & UI"]
        T["tests/test_parallel_filtering.py<br/>Pixel-Exact & Model Unit Tests"]
        B["scripts/run_benchmarks.py<br/>scripts/generate_paper_figures.py"]
        R["results/<br/>benchmarks.csv, summary.csv, figures/*.png"]
        A["app.py<br/>Streamlit Interactive Dashboard"]
    end

    Inputs --> F
    Inputs --> M
    F <--> M
    C --> M
    C --> A
    M --> T
    M --> B
    B --> R
    R --> A
    M --> A
    F --> A
    PC -. "Algorithm 1 parity" .- M
```

### 2. 1D Row-Wise Domain Decomposition & Halo Exchange (`mode="row"`)

```mermaid
sequenceDiagram
    autonumber
    participant R0 as Rank 0 (Master)
    participant Rr as Rank r (1 .. p-2)
    participant Rp as Rank p-1 (Last)

    Note over R0,Rp: 1. Contiguous Row Partition (H/p + remainder)
    R0->>Rr: Scatter local strip (myRows_r x W)
    R0->>Rp: Scatter local strip (myRows_{p-1} x W)

    Note over R0,Rp: 2. Deadlock-Free Halo Exchange (h = (K-1)/2 rows/side)
    R0-->>R0: Top border = zero / replicate (MPI_PROC_NULL)
    R0->>Rr: Send bottom h rows / Recv top h halo (Sendrecv)
    Rr->>Rp: Send bottom h rows / Recv top h halo (Sendrecv)
    Rp-->>Rp: Bottom border = zero / replicate (MPI_PROC_NULL)

    Note over R0,Rp: 3. Local K x K Spatial Convolution
    R0->>R0: Convolve (myRows_0 + 2h) x W -> myRows_0 x W
    Rr->>Rr: Convolve (myRows_r + 2h) x W -> myRows_r x W
    Rp->>Rp: Convolve (myRows_{p-1} + 2h) x W -> myRows_{p-1} x W

    Note over R0,Rp: 4. Collect Output & Verify
    Rr->>R0: Gather filtered strip
    Rp->>R0: Gather filtered strip
    R0->>R0: Assemble H x W output & verify max_abs_diff = 0
```

### 3. Decomposition Modes Comparison

```mermaid
flowchart LR
    IMG["H x W Input Image"] --> ROW["1D Row-Wise Blocking (row)<br/>2 neighbors (North / South)<br/>Halo: 2 * h * W elements/rank"]
    IMG --> OVL["1D Non-Blocking Overlap (overlap)<br/>Isend/Irecv overlapped with<br/>interior rows [h : myRows - h]"]
    IMG --> D2["2D Block Grid (2d)<br/>Pr x Pc grid, 4 neighbors + corners<br/>Halo: ~4 * h * sqrt(H*W/p)"]
```

---

## Project Structure

```text
Parallel_image_filtering/
├── src/
│   ├── cost_model.py              # Equations (1)-(10) & Tables I-III (Hockney model, Karp-Flatt, Isoefficiency)
│   ├── filters.py                 # 8-bit grayscale spatial kernels (Box, Gaussian, Sobel, Sharpen), edge rules, I/O
│   └── mpi_engine.py              # Multi-process distributed-memory MPI engine (1D row, non-blocking overlap, 2D blocks)
├── mpi_c/
│   ├── pfilter.c                  # Standard C + MPI implementation matching Algorithm 1 & Section V-A/B/C/E
│   ├── seq_filter.c               # Standalone C sequential baseline
│   ├── Makefile                   # Linux / OpenMPI / MPICH build
│   ├── CMakeLists.txt             # Cross-platform CMake build (Linux / macOS / MS-MPI)
│   └── run_benchmarks.sh          # Paper Section V-E reproducible mpirun script
├── scripts/
│   ├── run_benchmarks.py          # Automated strong scaling, weak scaling, kernel sweep & mode comparison
│   ├── generate_paper_figures.py  # Reproduces analytical Figs. 1-5 & measured benchmark plots
│   ├── create_sample_images.py    # Generates deterministic sample PNG test images
│   └── evaluate_user_images.py    # Evaluates filters across sample/user images
├── tests/
│   └── test_parallel_filtering.py # Unit & pixel-by-pixel equivalence tests across all modes
├── sample_images/                 # Pre-generated grayscale demo images
├── results/                       # Generated CSV benchmark data, system metadata & PNG figures
├── paper/                         # Updated LaTeX paper source & PDF builder
├── app.py                         # Interactive Streamlit dashboard
└── README.md
```

---

## Quick Start

### 1. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

### 2. Run Benchmarks & Generate Paper + Measured Figures
```bash
python scripts/run_benchmarks.py --repeats 3
```
*(Use `--quick` for smaller image dimensions during fast checks.)*

### 3. Launch Interactive Dashboard
```bash
streamlit run app.py
```

### 4. Build & Run the C + MPI Implementation (Linux / WSL / HPC Cluster / Windows MS-MPI)
```bash
cd mpi_c
make
mpirun -np 4 ./pfilter 4096 4096 3 --kernel gaussian --verify --header
```
