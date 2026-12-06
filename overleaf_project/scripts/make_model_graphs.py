#!/usr/bin/env python3
"""
Graphs PREDICTED by the cost model of the paper (Sections III and IV).
These are NOT measurements. They use assumed machine values:

    c     = 2e-9  s per multiply-add
    alpha = 2e-6  s message start-up time
    beta  = 2e-10 s per byte (about 5 GB/s)

Replace the three values below with values measured on your own machine
if you want the prediction to match it, then run:  python make_model_graphs.py
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 2e-9       # time of one multiply-add (s)
ALPHA = 2e-6   # message start-up latency (s)
BETA = 2e-10   # transfer time per byte (s)

OUT = "figs"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.figsize": (3.4, 2.5), "axes.grid": True, "grid.alpha": 0.3,
})


def t_seq(H, W, K):
    return C * H * W * K * K


def t_halo(W, K, p):
    h = (K - 1) // 2
    return 0.0 if p == 1 else 2 * (ALPHA + BETA * h * W)


def t_comp(H, W, K, p):
    return C * (H / p) * W * K * K


def t_filter(H, W, K, p):
    return t_comp(H, W, K, p) + t_halo(W, K, p)


def t_scatter(H, W, p):  # the gather costs the same
    return 0.0 if p == 1 else ALPHA * math.log2(p) + BETA * H * W


def t_total(H, W, K, p):
    return t_filter(H, W, K, p) + 2 * t_scatter(H, W, p)


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


procs = [1, 2, 4, 8, 16]
sizes = [1024, 2048, 4096, 8192]
K0 = 3
big = sizes[-1]

# A. predicted speedup of the filtering step for each image size
fig, ax = plt.subplots()
for n in sizes:
    ax.plot(procs, [t_seq(n, n, K0) / t_filter(n, n, K0, p) for p in procs],
            marker="o", ms=3, label=f"{n}x{n}")
ax.plot(procs, procs, "k--", label="Ideal")
ax.set_xlabel("Number of processes (p)")
ax.set_ylabel("Predicted speedup S(p)")
ax.set_xticks(procs)
ax.legend()
save(fig, "model_speedup.pdf")

# B. filtering-only versus end-to-end (largest image)
fig, ax = plt.subplots()
ax.plot(procs, [t_seq(big, big, K0) / t_filter(big, big, K0, p) for p in procs],
        marker="o", ms=3, label="Filtering only")
ax.plot(procs, [t_seq(big, big, K0) / t_total(big, big, K0, p) for p in procs],
        marker="s", ms=3, ls="-.", label="End-to-end")
ax.plot(procs, procs, "k--", label="Ideal")
ax.set_xlabel("Number of processes (p)")
ax.set_ylabel("Predicted speedup S(p)")
ax.set_xticks(procs)
ax.legend()
save(fig, "model_endtoend.pdf")

# C. kernel size at p = 8 (4096 x 4096)
ks = [3, 5, 7, 11, 15, 21]
n, p = 4096, 8
fig, ax = plt.subplots()
ax.plot(ks, [t_seq(n, n, k) / t_filter(n, n, k, p) for k in ks],
        marker="o", ms=3, label="Filtering only")
ax.plot(ks, [t_seq(n, n, k) / t_total(n, n, k, p) for k in ks],
        marker="s", ms=3, ls="-.", label="End-to-end")
ax.axhline(p, color="k", ls="--", label="Ideal")
ax.set_xlabel("Kernel size K (K x K)")
ax.set_ylabel("Predicted speedup S(p)")
ax.set_xticks(ks)
ax.legend()
save(fig, "model_kernel.pdf")

# D. weak scaling: 512 rows per process, width 4096
rows_pp, W = 512, 4096
fig, ax = plt.subplots()
ax.plot(procs, [t_filter(rows_pp * p, W, K0, p) for p in procs],
        marker="o", ms=3, label="Filtering only")
ax.plot(procs, [t_total(rows_pp * p, W, K0, p) for p in procs],
        marker="s", ms=3, ls="-.", label="End-to-end")
ax.axhline(t_filter(rows_pp, W, K0, 1), color="k", ls="--", label="Ideal (constant)")
ax.set_xlabel("Number of processes (p)")
ax.set_ylabel("Predicted time (s)")
ax.set_xticks(procs)
ax.set_ylim(bottom=0)
ax.legend()
save(fig, "model_weak.pdf")

# E. time breakdown at p = 8 (4096 x 4096, K = 3)
n, p = 4096, 8
labels = ["Scatter", "Halo exchange", "Filtering", "Gather"]
vals = [t_scatter(n, n, p), t_halo(n, K0, p), t_comp(n, n, K0, p), t_scatter(n, n, p)]
fig, ax = plt.subplots()
bars = ax.bar(labels, vals)
ax.set_ylabel("Predicted time (s)")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2g}", ha="center",
            va="bottom", fontsize=6)
save(fig, "model_breakdown.pdf")

# numbers quoted in the paper text
n = 4096
print("p=8, 4096x4096, K=3:")
print("  filtering speedup  = %.2f" % (t_seq(n, n, 3) / t_filter(n, n, 3, 8)))
print("  end-to-end speedup = %.2f" % (t_seq(n, n, 3) / t_total(n, n, 3, 8)))
print("  scatter+gather share of end-to-end = %.0f%%" %
      (100 * 2 * t_scatter(n, n, 8) / t_total(n, n, 3, 8)))
print("p=8, 4096x4096, K=15 end-to-end speedup = %.2f" %
      (t_seq(n, n, 15) / t_total(n, n, 15, 8)))
print("p=16, 4096x4096, K=3 end-to-end speedup = %.2f" %
      (t_seq(n, n, 3) / t_total(n, n, 3, 16)))
print("p=16, 1024x1024, K=3 filtering speedup = %.2f" %
      (t_seq(1024, 1024, 3) / t_filter(1024, 1024, 3, 16)))
