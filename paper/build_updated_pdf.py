"""Generate an updated IEEE two-column PDF incorporating the analytical model
and the real measured experimental results from results/summary.csv and
results/user_images/user_images_benchmark.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "Performance_Evaluation_of_Parallel_ImageFiltering_Using_MPI_Updated.pdf"


def build_pdf() -> None:
    page_w, page_h = letter
    margin = 0.62 * inch
    gutter = 0.24 * inch
    col_w = (page_w - 2 * margin - gutter) / 2.0

    # Page 1: full-width header frame + 2-column body below
    header_h = 1.68 * inch
    body_p1_h = page_h - 2 * margin - header_h - 0.1 * inch
    p1_frames = [
        Frame(margin, page_h - margin - header_h, page_w - 2 * margin, header_h, id="hdr", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        Frame(margin, margin, col_w, body_p1_h, id="p1_c1", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        Frame(margin + col_w + gutter, margin, col_w, body_p1_h, id="p1_c2", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
    ]
    # Subsequent pages: full-height 2 columns
    body_h = page_h - 2 * margin
    later_frames = [
        Frame(margin, margin, col_w, body_h, id="c1", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        Frame(margin + col_w + gutter, margin, col_w, body_h, id="c2", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
    ]

    doc = BaseDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        title="Performance Evaluation of Parallel Image Filtering Using MPI",
        author="Akshay Kumar, Sudha Kamshetty",
    )
    doc.addPageTemplates(
        [
            PageTemplate(id="FirstPage", frames=p1_frames),
            PageTemplate(id="TwoCol", frames=later_frames),
        ]
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("TitleIEEE", parent=styles["Normal"], fontName="Times-Bold", fontSize=18, leading=21, alignment=TA_CENTER, spaceAfter=8)
    s_author = ParagraphStyle("AuthorIEEE", parent=styles["Normal"], fontName="Times-Roman", fontSize=9.5, leading=11.5, alignment=TA_CENTER)
    s_sec = ParagraphStyle("SecIEEE", parent=styles["Normal"], fontName="Times-Bold", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4)
    s_sub = ParagraphStyle("SubIEEE", parent=styles["Normal"], fontName="Times-BoldItalic", fontSize=9.5, leading=11.5, alignment=TA_LEFT, spaceBefore=5, spaceAfter=2)
    s_body = ParagraphStyle("BodyIEEE", parent=styles["Normal"], fontName="Times-Roman", fontSize=9, leading=11, alignment=TA_JUSTIFY, spaceAfter=4)
    s_abs = ParagraphStyle("AbsIEEE", parent=s_body, fontName="Times-Bold", fontSize=8.5, leading=10.5)
    s_cap = ParagraphStyle("CapIEEE", parent=styles["Normal"], fontName="Times-Roman", fontSize=8, leading=9.5, alignment=TA_CENTER, spaceAfter=6)
    s_eq = ParagraphStyle("EqIEEE", parent=styles["Normal"], fontName="Times-Italic", fontSize=9, leading=11, alignment=TA_CENTER, spaceBefore=3, spaceAfter=3)
    s_ref = ParagraphStyle("RefIEEE", parent=styles["Normal"], fontName="Times-Roman", fontSize=7.8, leading=9.5, alignment=TA_JUSTIFY, spaceAfter=2)

    story = []

    # Header block
    story.append(Paragraph("Performance Evaluation of Parallel Image Filtering Using MPI", s_title))
    auth_tbl = Table(
        [
            [
                Paragraph("<b>Akshay Kumar</b><br/><i>Department of Information Science</i><br/><i>MSRIT, Bengaluru</i><br/>1ms24is403@msrit.edu", s_author),
                Paragraph("<b>Sudha Kamshetty</b><br/><i>Department of Information Science</i><br/><i>MSRIT, Bengaluru</i><br/>sudha.k@msrit.edu", s_author),
            ]
        ],
        colWidths=[(page_w - 2 * margin) / 2.0] * 2,
    )
    auth_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(auth_tbl)
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    # Body starts in left column of Page 1
    story.append(
        Paragraph(
            "<i>Abstract</i>—Image filtering is a basic step in many image processing tasks, such as noise removal, blurring, sharpening and edge detection. "
            "This paper presents an analytical and empirical performance evaluation of parallel image filtering using the Message Passing Interface (MPI) paradigm. "
            "An 8-bit grayscale image is divided into contiguous row blocks, and neighbouring processes exchange boundary (halo) rows so the output matches the sequential filter pixel-for-pixel. "
            "Alongside the Hockney latency–bandwidth analytical cost model and exact kernel halo counts, this work implements and benchmarks the algorithm on a documented 6-core (12-logical-thread) Intel system across synthetic images (1024²–4096²), kernel sizes (3×3 to 15×15), non-blocking overlap, 2D block decomposition, and three real grayscale photographs. "
            "All parallel configurations achieve zero pixel mismatches, reaching up to 2.97× filtering speedup (2.52× end-to-end) on 2048×2048 7×7 Gaussian filtering and 3.39× filtering speedup (2.38× end-to-end) on real test photography, while demonstrating how scatter/gather transfer, OS synchronization, and memory bandwidth constrain empirical speedup relative to idealized predictions.",
            s_abs,
        )
    )
    story.append(Paragraph("<i>Index Terms</i>—Image filtering, convolution, MPI, parallel computing, domain decomposition, halo exchange, speedup, efficiency, Karp–Flatt.", s_body))

    story.append(Paragraph("I. INTRODUCTION", s_sec))
    story.append(Paragraph(
        "Image filtering is fundamental to noise removal, smoothing, sharpening and edge detection. Because each output pixel depends only on a local K × K neighbourhood, spatial filtering maps naturally onto distributed-memory parallel computing via MPI. However, dividing an image across p processes does not automatically yield linear speedup: message latency, scatter/gather bandwidth, memory contention, and synchronization overhead limit scalability.",
        s_body,
    ))
    story.append(Paragraph(
        "This study pairs an analytical cost model with an executable distributed-process implementation and empirical benchmark evaluation. Our contributions are: (1) an MPI-style multi-process parallel filter (plus portable C/MPI reference code) supporting 1D row-wise, non-blocking Isend/Irecv overlap, and 2D block decompositions; (2) pixel-exact verification against a sequential baseline; (3) analytical Hockney cost modeling across image and kernel sizes; and (4) empirical measurements of speedup, efficiency, Karp–Flatt serial fraction, phase breakdown, and real-image behaviour on documented hardware.",
        s_body,
    ))

    story.append(Paragraph("II. BACKGROUND AND COST MODEL", s_sec))
    story.append(Paragraph("A. Spatial Convolution and Communication Cost", s_sub))
    story.append(Paragraph(
        "For an H × W 8-bit grayscale image and an odd K × K kernel, sequential convolution requires H · W · K² operations. Under Hockney's latency–bandwidth model [7], sending a message of m bytes takes T_msg(m) = α + βm, where α is start-up latency and β is transfer time per byte. Parallel execution splits into computation and communication: T_p = T_comp + T_comm, with T_comp ≈ c · (H/p) · W · K².",
        s_body,
    ))
    story.append(Paragraph("B. Row-Wise 1D vs. 2D Analytical Equations", s_sub))
    story.append(Paragraph(
        "Each rank owns myRows ≈ H/p rows (the first H mod p ranks receive one extra row) and allocates (myRows + 2h) × W bytes for h = (K − 1)/2 ghost rows on each side. Using two deadlock-free MPI_Sendrecv calls with MPI_PROC_NULL boundaries, the filtering-only time is:",
        s_body,
    ))
    story.append(Paragraph("T<sub>filter</sub>(p) ≈ c (H/p) W K<sup>2</sup> + 2(α + β h W)", s_eq))
    story.append(Paragraph("Tree-based scatter and gather of the full image add:", s_body))
    story.append(Paragraph("T<sub>scatter+gather</sub>(p) ≈ 2(α log<sub>2</sub> p + β H W)", s_eq))
    story.append(Paragraph(
        "Evaluating Equations (1)–(2) with assumed cluster parameters c = 2 ns, α = 2 µs, and β = 0.2 ns/byte on a 4096 × 4096 image (K = 3) predicts filtering-only speedup of 8.00× and end-to-end speedup of 6.79× at p = 8 (11.79× at p = 16). For K = 15 at p = 8, predicted end-to-end speedup rises to 7.94×. Isoefficiency analysis (T_o = p T_p − T_s) shows that H must grow proportionally with p to maintain constant efficiency.",
        s_body,
    ))

    story.append(Paragraph("C. Performance Metrics", s_sub))
    story.append(Paragraph(
        "From sequential time T_s and parallel time T_p on p processes, we evaluate Speedup S(p) = T_s / T_p, Efficiency E(p) = S(p)/p, the Karp–Flatt serial fraction e = (1/S(p) − 1/p) / (1 − 1/p) [6], and Load Imbalance I = max(myRows) / (H/p).",
        s_body,
    ))

    # Table III
    story.append(Paragraph("TABLE I: EXACT KERNEL FOOTPRINT AND HALO REQUIREMENTS", s_cap))
    t1 = Table(
        [
            ["Kernel", "Ops/Pixel (K²)", "Halo/Side (h)", "Total Halo (2h)"],
            ["3 × 3", "9", "1", "2"],
            ["7 × 7", "49", "3", "6"],
            ["15 × 15", "225", "7", "14"],
        ],
        colWidths=[0.78 * inch, 0.90 * inch, 0.85 * inch, 0.88 * inch],
    )
    t1.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t1)
    story.append(Spacer(1, 6))

    # Analytical Fig 2
    fig2_path = ROOT / "results" / "figures" / "fig2_filtering_vs_end_to_end.png"
    if fig2_path.exists():
        story.append(Image(str(fig2_path), width=col_w, height=col_w * 0.68))
        story.append(Paragraph("Fig. 1. Analytical cost-model speedup for 4096×4096 (K=3): filtering-only vs. end-to-end.", s_cap))

    story.append(FrameBreak())
    story.append(Paragraph("III. IMPLEMENTATION AND EXPERIMENTAL SETUP", s_sec))
    story.append(Paragraph(
        "We developed both a portable C11 + MPI reference (mpi_c/pfilter.c using MPI_Scatterv, MPI_Sendrecv, MPI_Isend/MPI_Irecv, MPI_Gatherv, MPI_Barrier, MPI_Wtime, and MPI_Reduce) and an executable multi-process distributed-memory MPI engine in Python 3.11.9 (src/mpi_engine.py) that spawns p OS processes communicating strictly via point-to-point OS pipes (no shared memory), paired with single-threaded native convolution kernels (cv2.setNumThreads(1)).",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Documented Execution System:</b> Windows (Windows-10-10.0.26200-SP0), Intel64 Family 6 Model 141 Stepping 1, <b>6 physical cores / 12 logical processors</b>, <b>8.3 GB RAM</b>. Buffers are pre-allocated outside timed regions. Each benchmark configuration was executed for 3 timed repeats (5 repeats for real uploaded photographs) across p ∈ {1, 2, 4, 8}.",
        s_body,
    ))

    story.append(Paragraph("IV. EXPERIMENTAL RESULTS AND MODEL VALIDATION", s_sec))
    story.append(Paragraph("A. Pixel-by-Pixel Correctness", s_sub))
    story.append(Paragraph(
        "Every parallel run across row, overlap, and 2d modes, six kernels (box, gaussian, sobel_x, sobel_y, sobel_mag, sharpen), zero/replicate boundary rules, and non-divisible heights was compared pixel-by-pixel against the sequential filter. All configurations produced <b>0 mismatched pixels</b>.",
        s_body,
    ))

    story.append(Paragraph("B. Measured Strong Scaling and Kernel Sensitivity", s_sub))
    story.append(Paragraph(
        "Table II reports measured strong scaling for K = 3 Gaussian filtering, while Table III reports kernel sweeps (K = 3, 7, 15) and decomposition mode comparisons on 2048 × 2048 images.",
        s_body,
    ))

    story.append(Paragraph("TABLE II: MEASURED STRONG SCALING (K = 3 GAUSSIAN)", s_cap))
    t2 = Table(
        [
            ["Size", "p", "T_filt(ms)", "T_tot(ms)", "S_filt", "S_tot", "E_tot", "e_tot"],
            ["1024²", "1", "15.70", "15.70", "1.00", "1.00", "1.00", "—"],
            ["1024²", "2", "10.89", "12.72", "1.44", "1.23", "0.62", "0.621"],
            ["1024²", "4", "9.29", "11.01", "1.69", "1.43", "0.36", "0.602"],
            ["1024²", "8", "10.68", "13.52", "1.47", "1.16", "0.15", "0.841"],
            ["2048²", "1", "72.40", "72.40", "1.00", "1.00", "1.00", "—"],
            ["2048²", "2", "33.49", "40.00", "2.39", "2.00", "1.00", "~0"],
            ["2048²", "4", "33.57", "40.49", "2.38", "1.98", "0.49", "0.341"],
            ["2048²", "8", "35.82", "42.47", "2.23", "1.88", "0.24", "0.464"],
            ["4096²", "1", "220.78", "220.78", "1.00", "1.00", "1.00", "—"],
            ["4096²", "2", "147.66", "175.95", "1.50", "1.25", "0.63", "0.594"],
            ["4096²", "4", "141.82", "178.14", "1.56", "1.24", "0.31", "0.742"],
            ["4096²", "8", "149.21", "187.10", "1.48", "1.18", "0.15", "0.826"],
        ],
        colWidths=[0.44 * inch, 0.22 * inch, 0.50 * inch, 0.50 * inch, 0.42 * inch, 0.42 * inch, 0.40 * inch, 0.46 * inch],
    )
    t2.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, 4), (-1, 4), 0.3, colors.grey),
        ("LINEBELOW", (0, 8), (-1, 8), 0.3, colors.grey),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    story.append(t2)
    story.append(Spacer(1, 6))

    story.append(Paragraph("TABLE III: KERNEL SWEEP & MODE COMPARISON (2048²)", s_cap))
    t3 = Table(
        [
            ["Suite", "Config", "p=1(ms)", "p=4 f/t", "p=8 f/t", "S_f(8)", "S_t(8)"],
            ["Kernel", "Gauss K=3", "80.04", "35.8/43.3", "40.2/49.2", "1.99", "1.63"],
            ["Kernel", "Gauss K=7", "124.41", "56.3/66.7", "41.9/49.4", "2.97", "2.52"],
            ["Kernel", "Gauss K=15", "114.42", "64.0/75.3", "48.0/56.2", "2.38", "2.04"],
            ["Mode", "row (K=7)", "215.10", "87.0/97.7", "77.3/85.9", "2.78", "2.50"],
            ["Mode", "overlap", "215.10", "84.2/92.3", "78.1/87.2", "2.75", "2.47"],
            ["Mode", "2d (K=7)", "215.10", "84.7/96.3", "73.6/82.7", "2.92", "2.60"],
        ],
        colWidths=[0.44 * inch, 0.72 * inch, 0.46 * inch, 0.56 * inch, 0.56 * inch, 0.36 * inch, 0.36 * inch],
    )
    t3.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, 3), (-1, 3), 0.3, colors.grey),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    story.append(t3)
    story.append(Spacer(1, 6))

    fig_ms = ROOT / "results" / "figures" / "measured_strong_scaling.png"
    if fig_ms.exists():
        story.append(Image(str(fig_ms), width=col_w, height=col_w * 0.40))
        story.append(Paragraph("Fig. 2. Measured strong scaling speedup and efficiency (K = 3 Gaussian).", s_cap))

    fig_kf = ROOT / "results" / "figures" / "measured_karp_flatt.png"
    if fig_kf.exists():
        story.append(Image(str(fig_kf), width=col_w, height=col_w * 0.65))
        story.append(Paragraph("Fig. 3. Measured Karp–Flatt serial fraction e growing with p.", s_cap))

    story.append(Paragraph("C. Validation on Real Grayscale Photographs", s_sub))
    story.append(Paragraph(
        "Table IV summarizes 5-run averages on three real grayscale photographs. On vintage_phone (389×514, Gaussian 7×7), filtering speedup reaches 3.39× at p = 8 (2.38× end-to-end at p = 4). Conversely, on the tiny portrait_elder image (148×237), sequential runtime is only 0.45–1.70 ms, so pipe communication dominates and S_total drops below 1—directly confirming the paper's Isoefficiency analysis.",
        s_body,
    ))

    story.append(Paragraph("TABLE IV: REAL PHOTOGRAPH BENCHMARKS (0 MISMATCHES)", s_cap))
    t4 = Table(
        [
            ["Image (H×W)", "Filter(K)", "Ts(ms)", "p=4 Sf/St", "p=8 Sf/St", "Pred St(8)"],
            ["cap (451×443)", "Gauss(7)", "7.37", "1.03/0.70", "2.12/1.35", "7.70"],
            ["cap (451×443)", "Sobel(3)", "6.56", "1.86/1.34", "2.54/1.52", "6.59"],
            ["phone (389×514)", "Gauss(7)", "11.70", "3.31/2.38", "3.39/2.03", "7.70"],
            ["phone (389×514)", "Box(15)", "6.52", "2.26/1.76", "2.11/1.29", "7.93"],
            ["elder (148×237)", "Gauss(7)", "1.39", "1.03/0.68", "0.31/0.16", "7.47"],
            ["elder (148×237)", "Box(15)", "1.70", "1.22/0.85", "0.83/0.47", "7.88"],
        ],
        colWidths=[0.88 * inch, 0.56 * inch, 0.38 * inch, 0.56 * inch, 0.56 * inch, 0.50 * inch],
    )
    t4.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.0),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    story.append(t4)
    story.append(Spacer(1, 5))

    fig_cmp = ROOT / "results" / "user_images" / "paper_vs_measured_comparison.png"
    if fig_cmp.exists():
        story.append(Image(str(fig_cmp), width=col_w, height=col_w * 0.40))
        story.append(Paragraph("Fig. 4. Paper analytical predictions vs. measured speedup across workloads.", s_cap))

    story.append(Paragraph("D. Why Analytical and Measured Speedups Diverge", s_sub))
    story.append(Paragraph(
        "The analytical model correctly predicts the qualitative ordering (S_filter > S_total, larger images scaling better than small images, and rising Karp–Flatt e under overhead), while overpredicting absolute speedup on a 6-core workstation for three reasons: (1) OS pipe and barrier synchronization latency (~1–4 ms) exceeds the assumed α = 2 µs; (2) shared DRAM bandwidth limits multi-rank 3×3 convolution throughput on 4096² images; and (3) SIMD-vectorized convolution does not scale strictly as K².",
        s_body,
    ))

    fig_phase = ROOT / "results" / "figures" / "measured_phase_breakdown.png"
    if fig_phase.exists():
        story.append(Image(str(fig_phase), width=col_w, height=col_w * 0.65))
        story.append(Paragraph("Fig. 5. Measured phase time breakdown (4096×4096, K = 3, p = 8).", s_cap))

    fig_modes = ROOT / "results" / "figures" / "measured_modes_comparison.png"
    if fig_modes.exists():
        story.append(Image(str(fig_modes), width=col_w, height=col_w * 0.64))
        story.append(Paragraph("Fig. 6. Measured speedup: 1D row vs. non-blocking overlap vs. 2D blocks (2048×2048, K = 7).", s_cap))

    story.append(Paragraph("V. CONCLUSION", s_sec))
    story.append(Paragraph(
        "Row-wise MPI image filtering achieves exact pixel-by-pixel equivalence with sequential execution across all tested kernels, boundary conditions, and image resolutions. Empirical experiments confirm up to 2.97×–3.39× filtering speedup and 2.60× end-to-end speedup (2D blocks) for compute-heavy filters, while validating the paper's theoretical insight that full-image scatter/gather, memory bandwidth, and OS latency constrain end-to-end scalability unless problem size and arithmetic intensity are sufficiently large.",
        s_body,
    ))

    story.append(Paragraph("REFERENCES", s_sec))
    refs = [
        "[1] R. C. Gonzalez and R. E. Woods, <i>Digital Image Processing</i>, 4th ed. New York, NY, USA: Pearson, 2018.",
        "[2] Message Passing Interface Forum, \"MPI: A Message-Passing Interface Standard, Version 4.0,\" 2021.",
        "[3] W. Gropp, E. Lusk, and A. Skjellum, <i>Using MPI: Portable Parallel Programming with the Message-Passing Interface</i>, 3rd ed. Cambridge, MA, USA: MIT Press, 2014.",
        "[4] G. M. Amdahl, \"Validity of the single processor approach to achieving large scale computing capabilities,\" in <i>Proc. AFIPS Spring Joint Computer Conf.</i>, 1967, pp. 483–485.",
        "[5] J. L. Gustafson, \"Reevaluating Amdahl's law,\" <i>Communications of the ACM</i>, vol. 31, no. 5, pp. 532–533, 1988.",
        "[6] A. H. Karp and H. P. Flatt, \"Measuring parallel processor performance,\" <i>Communications of the ACM</i>, vol. 33, no. 5, pp. 539–543, 1990.",
        "[7] R. W. Hockney, \"The communication challenge for MPP: Intel Paragon and Meiko CS-2,\" <i>Parallel Computing</i>, vol. 20, no. 3, pp. 389–398, 1994.",
        "[8] A. Grama, A. Gupta, G. Karypis, and V. Kumar, <i>Introduction to Parallel Computing</i>, 2nd ed. Harlow, U.K.: Addison-Wesley, 2003.",
        "[9] R. Hempel and D. W. Walker, \"The emergence of the MPI message passing standard for parallel computing,\" <i>Computer Standards &amp; Interfaces</i>, vol. 21, no. 1, pp. 51–62, 1999.",
        "[10] E. Gabriel et al., \"Open MPI: Goals, Concept, and Design of a Next Generation MPI Implementation,\" in <i>Proc. 11th European PVM/MPI Users' Group Meeting</i>, 2004, pp. 97–104.",
        "[11] W. Gropp, E. Lusk, N. Doss, and A. Skjellum, \"A high-performance, portable implementation of the MPI message passing interface standard,\" <i>Parallel Computing</i>, vol. 22, no. 6, pp. 789–828, 1996.",
        "[12] J. Pjesivac-Grbovic et al., \"Performance analysis of MPI collective operations,\" <i>Cluster Computing</i>, vol. 10, pp. 127–143, 2007.",
        "[13] K. Al-Tawil and C. A. Moritz, \"Performance Modeling and Evaluation of MPI,\" <i>Journal of Parallel and Distributed Computing</i>, vol. 61, no. 2, pp. 202–223, 2001.",
        "[14] R. Reussner, P. Sanders, and J. L. Träff, \"SKaMPI: A Comprehensive Benchmark for Public Benchmarking of MPI,\" <i>Scientific Programming</i>, vol. 10, 2002.",
        "[15] T. Kielmann, H. E. Bal, S. Gorlatch, K. Verstoep, and R. F. H. Hofman, \"Network performance-aware collective communication for clustered wide-area systems,\" <i>Parallel Computing</i>, vol. 27, no. 11, pp. 1431–1456, 2001.",
        "[16] \"Test suite for evaluating performance of multithreaded MPI communication,\" <i>Parallel Computing</i>, vol. 35, no. 12, pp. 608–617, 2009.",
        "[17] D. Culler et al., \"LogP: Towards a Realistic Model of Parallel Computation,\" in <i>Proc. 4th ACM SIGPLAN Symp. Principles and Practice of Parallel Programming</i>, 1993, pp. 1–12.",
        "[18] L. G. Valiant, \"A bridging model for parallel computation,\" <i>Communications of the ACM</i>, vol. 33, no. 8, pp. 103–111, 1990.",
        "[19] V. S. Sunderam, G. A. Geist, J. Dongarra, and R. Manchek, \"The PVM concurrent computing system: Evolution, experiences, and trends,\" <i>Parallel Computing</i>, vol. 20, no. 4, pp. 531–545, 1994.",
        "[20] \"Performance analysis of MPI communication and parallel processing,\" Additional MPI performance study.",
    ]
    for r in refs:
        story.append(Paragraph(r, s_ref))

    doc.build(story)
    print(f"Generated {OUT_PDF}")


if __name__ == "__main__":
    build_pdf()
