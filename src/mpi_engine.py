"""Multi-process MPI-style parallel image filtering engine.

Implements true distributed-memory process parallelism using OS processes and
point-to-point OS pipes (no shared memory between ranks):
- mode='row': 1D row-wise domain decomposition with blocking Sendrecv halo exchange
              (Algorithm 1 & Section V-A/B/C of the paper)
- mode='overlap': 1D row-wise decomposition with non-blocking Isend/Irecv halo
                  exchange overlapped with inner-row filtering (Section VII Future Work)
- mode='2d': 2D block decomposition with 4-neighbour halo exchange (Table I & Section VII)

Also supports running multiple timed repetitions inside an already-initialized MPI
process group so startup cost stays outside the timed region, matching MPI_Init().
"""

from __future__ import annotations

import math
import multiprocessing as mp
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from src.cost_model import halo_width, load_imbalance_ratio, row_partition_counts
from src.filters import (
    BorderMode,
    KernelName,
    apply_kernel_on_2d_halo_tile,
    apply_kernel_on_halo_block,
    sequential_filter,
)

MPI_PROC_NULL = -1
DecompMode = Literal["row", "overlap", "2d"]


@dataclass(frozen=True)
class ParallelRunResult:
    """Measured timings and metadata from an MPI parallel filter execution."""

    output: Optional[np.ndarray]
    H: int
    W: int
    K: int
    p: int
    mode: DecompMode
    kernel_name: KernelName
    border: BorderMode
    t_scatter: float
    t_halo: float
    t_compute: float
    t_filter: float
    t_gather: float
    t_total: float
    load_imbalance: float
    block_counts: List[int]


class _PipeComm:
    """Point-to-point & collective MPI-style communicator over OS pipes."""

    def __init__(
        self,
        rank: int,
        size: int,
        ctrl_up,
        ctrl_down,
        data_in: Dict[int, object],
        data_out: Dict[int, object],
    ) -> None:
        self.rank = rank
        self.size = size
        # Control pipes between rank 0 and every worker (and self for rank 0)
        self._ctrl_up = ctrl_up  # dict[r -> conn] on rank 0; single conn on workers
        self._ctrl_down = ctrl_down  # dict[r -> conn] on rank 0; single conn on workers
        # Point-to-point data pipes keyed by peer rank
        self._data_in = data_in
        self._data_out = data_out

    def barrier(self) -> None:
        """Synchronize all ranks."""
        if self.size == 1:
            return
        if self.rank == 0:
            for r in range(1, self.size):
                self._ctrl_up[r].recv_bytes()
            for r in range(1, self.size):
                self._ctrl_down[r].send_bytes(b"\x01")
        else:
            self._ctrl_up.send_bytes(b"\x01")
            self._ctrl_down.recv_bytes()

    def bcast(self, obj=None):
        """Broadcast a small Python object from rank 0 to all ranks."""
        if self.size == 1:
            return obj
        if self.rank == 0:
            for r in range(1, self.size):
                self._ctrl_down[r].send(obj)
            return obj
        return self._ctrl_down.recv()

    def reduce_max(self, local_val: float) -> float:
        """MPI_Reduce(..., MPI_MAX, root=0)."""
        if self.size == 1:
            return local_val
        if self.rank == 0:
            best = local_val
            for r in range(1, self.size):
                val = self._ctrl_up[r].recv()
                if val > best:
                    best = val
            return best
        self._ctrl_up.send(local_val)
        return local_val

    def sendrecv_bytes(self, send_buf: bytes, dest: int, src: int) -> Optional[bytes]:
        """Deadlock-free MPI_Sendrecv equivalent using concurrent send thread + recv."""
        if dest == MPI_PROC_NULL and src == MPI_PROC_NULL:
            return None

        err_holder: List[BaseException] = []

        def _do_send() -> None:
            try:
                if dest != MPI_PROC_NULL:
                    self._data_out[dest].send_bytes(send_buf)
            except BaseException as exc:  # pragma: no cover
                err_holder.append(exc)

        sender: Optional[threading.Thread] = None
        if dest != MPI_PROC_NULL:
            sender = threading.Thread(target=_do_send, daemon=True)
            sender.start()

        received: Optional[bytes] = None
        if src != MPI_PROC_NULL:
            received = self._data_in[src].recv_bytes()

        if sender is not None:
            sender.join()
        if err_holder:
            raise err_holder[0]
        return received

    def isend_irecv_pair(
        self,
        send_top: bytes,
        up: int,
        send_bot: bytes,
        down: int,
    ) -> Tuple[threading.Thread, Dict[str, Optional[bytes]]]:
        """Launch non-blocking Isend/Irecv exchanges for upper and lower halos."""
        results: Dict[str, Optional[bytes]] = {"top_halo": None, "bot_halo": None}
        errors: List[BaseException] = []

        def _exchange() -> None:
            try:
                # Concurrent sendrecv for top->up / recv from down, and bot->down / recv from up
                t1 = threading.Thread(
                    target=lambda: results.__setitem__(
                        "bot_halo", self.sendrecv_bytes(send_top, up, down)
                    ),
                    daemon=True,
                )
                t2 = threading.Thread(
                    target=lambda: results.__setitem__(
                        "top_halo", self.sendrecv_bytes(send_bot, down, up)
                    ),
                    daemon=True,
                )
                t1.start()
                t2.start()
                t1.join()
                t2.join()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        handle = threading.Thread(target=_exchange, daemon=True)
        handle.start()
        results["_errors"] = errors  # type: ignore[assignment]
        return handle, results

    def scatterv_rows(
        self,
        full_image: Optional[np.ndarray],
        counts: List[int],
        W: int,
        local_dest: np.ndarray,
    ) -> None:
        """MPI_Scatterv of contiguous row blocks from rank 0 into local_dest."""
        if self.rank == 0:
            assert full_image is not None
            offset = 0
            # Send to workers first (concurrently via threads so pipe buffers don't stall),
            # while copying rank 0's own slice directly.
            threads: List[threading.Thread] = []
            r0_rows = counts[0]
            np.copyto(local_dest, full_image[0:r0_rows, :])
            offset += r0_rows
            for r in range(1, self.size):
                cnt = counts[r]
                chunk = np.ascontiguousarray(full_image[offset : offset + cnt, :]).tobytes()
                offset += cnt
                t = threading.Thread(
                    target=lambda peer=r, buf=chunk: self._data_out[peer].send_bytes(buf),
                    daemon=True,
                )
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
        else:
            raw = self._data_in[0].recv_bytes()
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(counts[self.rank], W)
            np.copyto(local_dest, arr)

    def gatherv_rows(
        self,
        local_out: np.ndarray,
        counts: List[int],
        H: int,
        W: int,
        result_buf: Optional[np.ndarray],
    ) -> None:
        """MPI_Gatherv of contiguous row blocks from all ranks to rank 0."""
        if self.rank == 0:
            assert result_buf is not None
            offset = 0
            r0_rows = counts[0]
            np.copyto(result_buf[0:r0_rows, :], local_out)
            offset += r0_rows
            for r in range(1, self.size):
                cnt = counts[r]
                raw = self._data_in[r].recv_bytes()
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(cnt, W)
                np.copyto(result_buf[offset : offset + cnt, :], arr)
                offset += cnt
        else:
            self._data_out[0].send_bytes(np.ascontiguousarray(local_out).tobytes())

    def scatterv_2d_tiles(
        self,
        full_image: Optional[np.ndarray],
        grid: Tuple[int, int],
        row_counts: List[int],
        col_counts: List[int],
        local_dest: np.ndarray,
    ) -> None:
        """Scatter 2D rectangular tiles from rank 0 to each (gr, gc) rank."""
        Pr, Pc = grid
        row_offsets = [0]
        for rc in row_counts[:-1]:
            row_offsets.append(row_offsets[-1] + rc)
        col_offsets = [0]
        for cc in col_counts[:-1]:
            col_offsets.append(col_offsets[-1] + cc)

        if self.rank == 0:
            assert full_image is not None
            np.copyto(local_dest, full_image[0 : row_counts[0], 0 : col_counts[0]])
            threads: List[threading.Thread] = []
            for r in range(1, self.size):
                gr, gc = divmod(r, Pc)
                r0, rh = row_offsets[gr], row_counts[gr]
                c0, cw = col_offsets[gc], col_counts[gc]
                tile = np.ascontiguousarray(full_image[r0 : r0 + rh, c0 : c0 + cw]).tobytes()
                t = threading.Thread(
                    target=lambda peer=r, buf=tile: self._data_out[peer].send_bytes(buf),
                    daemon=True,
                )
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
        else:
            gr, gc = divmod(self.rank, Pc)
            rh, cw = row_counts[gr], col_counts[gc]
            raw = self._data_in[0].recv_bytes()
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rh, cw)
            np.copyto(local_dest, arr)

    def gatherv_2d_tiles(
        self,
        local_out: np.ndarray,
        grid: Tuple[int, int],
        row_counts: List[int],
        col_counts: List[int],
        result_buf: Optional[np.ndarray],
    ) -> None:
        """Gather 2D rectangular tiles from all ranks back into result_buf on rank 0."""
        Pr, Pc = grid
        row_offsets = [0]
        for rc in row_counts[:-1]:
            row_offsets.append(row_offsets[-1] + rc)
        col_offsets = [0]
        for cc in col_counts[:-1]:
            col_offsets.append(col_offsets[-1] + cc)

        if self.rank == 0:
            assert result_buf is not None
            np.copyto(result_buf[0 : row_counts[0], 0 : col_counts[0]], local_out)
            for r in range(1, self.size):
                gr, gc = divmod(r, Pc)
                r0, rh = row_offsets[gr], row_counts[gr]
                c0, cw = col_offsets[gc], col_counts[gc]
                raw = self._data_in[r].recv_bytes()
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(rh, cw)
                np.copyto(result_buf[r0 : r0 + rh, c0 : c0 + cw], arr)
        else:
            self._data_out[0].send_bytes(np.ascontiguousarray(local_out).tobytes())


def choose_2d_grid(p: int, H: int, W: int) -> Tuple[int, int]:
    """Factor p = Pr * Pc choosing the balanced 2D process grid closest to image aspect ratio."""
    best = (p, 1)
    best_score = float("inf")
    for pr in range(1, int(math.isqrt(p)) + 1):
        if p % pr == 0:
            for cand in ((pr, p // pr), (p // pr, pr)):
                score = abs((H / cand[0]) - (W / cand[1]))
                if score < best_score:
                    best_score = score
                    best = cand
    return best


def _fill_vertical_boundary_halos(
    local: np.ndarray, my_rows: int, h: int, rank: int, size: int, border: BorderMode
) -> None:
    """Fill missing top/bottom halos at global boundaries (rank 0 top, rank size-1 bottom)."""
    if h == 0:
        return
    if rank == 0:
        if border == "zero":
            local[0:h, :] = 0
        else:
            local[0:h, :] = local[h : h + 1, :]
    if rank == size - 1:
        if border == "zero":
            local[h + my_rows : 2 * h + my_rows, :] = 0
        else:
            local[h + my_rows : 2 * h + my_rows, :] = local[h + my_rows - 1 : h + my_rows, :]


def _exchange_halo_1d(
    comm: _PipeComm,
    local: np.ndarray,
    my_rows: int,
    W: int,
    h: int,
    border: BorderMode,
) -> None:
    """Section V-C: Two-call MPI_Sendrecv halo exchange with MPI_PROC_NULL boundaries."""
    if h == 0:
        return
    up = comm.rank - 1 if comm.rank > 0 else MPI_PROC_NULL
    down = comm.rank + 1 if comm.rank < comm.size - 1 else MPI_PROC_NULL

    # Call 1: Send top h owned rows to `up`, receive lower halo from `down`
    send_top = np.ascontiguousarray(local[h : 2 * h, :]).tobytes()
    bot_bytes = comm.sendrecv_bytes(send_top, dest=up, src=down)
    if bot_bytes is not None:
        local[h + my_rows : 2 * h + my_rows, :] = np.frombuffer(bot_bytes, dtype=np.uint8).reshape(h, W)

    # Call 2: Send bottom h owned rows to `down`, receive upper halo from `up`
    send_bot = np.ascontiguousarray(local[my_rows : my_rows + h, :]).tobytes()
    top_bytes = comm.sendrecv_bytes(send_bot, dest=down, src=up)
    if top_bytes is not None:
        local[0:h, :] = np.frombuffer(top_bytes, dtype=np.uint8).reshape(h, W)

    _fill_vertical_boundary_halos(local, my_rows, h, comm.rank, comm.size, border)


def _exchange_halo_2d(
    comm: _PipeComm,
    tile: np.ndarray,
    tile_h: int,
    tile_w: int,
    h: int,
    grid: Tuple[int, int],
    border: BorderMode,
) -> None:
    """Two-step 2D halo exchange (E/W columns first, then full-width N/S rows for corners)."""
    if h == 0:
        return
    Pr, Pc = grid
    gr, gc = divmod(comm.rank, Pc)

    left = comm.rank - 1 if gc > 0 else MPI_PROC_NULL
    right = comm.rank + 1 if gc < Pc - 1 else MPI_PROC_NULL
    up = comm.rank - Pc if gr > 0 else MPI_PROC_NULL
    down = comm.rank + Pc if gr < Pr - 1 else MPI_PROC_NULL

    # Step 1: Exchange left/right halo columns on owned rows [h : h + tile_h]
    send_left = np.ascontiguousarray(tile[h : h + tile_h, h : 2 * h]).tobytes()
    right_bytes = comm.sendrecv_bytes(send_left, dest=left, src=right)
    if right_bytes is not None:
        tile[h : h + tile_h, h + tile_w : 2 * h + tile_w] = np.frombuffer(
            right_bytes, dtype=np.uint8
        ).reshape(tile_h, h)

    send_right = np.ascontiguousarray(tile[h : h + tile_h, tile_w : tile_w + h]).tobytes()
    left_bytes = comm.sendrecv_bytes(send_right, dest=right, src=left)
    if left_bytes is not None:
        tile[h : h + tile_h, 0:h] = np.frombuffer(left_bytes, dtype=np.uint8).reshape(tile_h, h)

    # Fill global left/right boundary columns before N/S exchange so corners are valid
    if gc == 0:
        if border == "zero":
            tile[h : h + tile_h, 0:h] = 0
        else:
            tile[h : h + tile_h, 0:h] = tile[h : h + tile_h, h : h + 1]
    if gc == Pc - 1:
        if border == "zero":
            tile[h : h + tile_h, h + tile_w : 2 * h + tile_w] = 0
        else:
            tile[h : h + tile_h, h + tile_w : 2 * h + tile_w] = tile[
                h : h + tile_h, h + tile_w - 1 : h + tile_w
            ]

    # Step 2: Exchange top/bottom halo rows across full padded width (tile_w + 2*h)
    full_w = tile_w + 2 * h
    send_top = np.ascontiguousarray(tile[h : 2 * h, :]).tobytes()
    bot_bytes = comm.sendrecv_bytes(send_top, dest=up, src=down)
    if bot_bytes is not None:
        tile[h + tile_h : 2 * h + tile_h, :] = np.frombuffer(bot_bytes, dtype=np.uint8).reshape(
            h, full_w
        )

    send_bot = np.ascontiguousarray(tile[tile_h : tile_h + h, :]).tobytes()
    top_bytes = comm.sendrecv_bytes(send_bot, dest=down, src=up)
    if top_bytes is not None:
        tile[0:h, :] = np.frombuffer(top_bytes, dtype=np.uint8).reshape(h, full_w)

    # Fill global top/bottom boundary rows (including already-populated corner columns)
    if gr == 0:
        if border == "zero":
            tile[0:h, :] = 0
        else:
            tile[0:h, :] = tile[h : h + 1, :]
    if gr == Pr - 1:
        if border == "zero":
            tile[h + tile_h : 2 * h + tile_h, :] = 0
        else:
            tile[h + tile_h : 2 * h + tile_h, :] = tile[h + tile_h - 1 : h + tile_h, :]


def _execute_rank_iteration(
    comm: _PipeComm,
    image: Optional[np.ndarray],
    H: int,
    W: int,
    K: int,
    kernel_name: KernelName,
    border: BorderMode,
    mode: DecompMode,
    return_output: bool = True,
) -> Optional[ParallelRunResult]:
    """Run one complete timed iteration across all ranks (Algorithm 1 + Section V-A)."""
    h = halo_width(K)
    p = comm.size
    rank = comm.rank

    if mode in ("row", "overlap"):
        counts = row_partition_counts(H, p)
        my_rows = counts[rank]
        if min(counts) < h:
            raise ValueError(
                f"Every rank must own at least h={h} rows, but min(counts)={min(counts)} for H={H}, p={p}"
            )
        # Pre-allocate buffers OUTSIDE timed region (Section V-B)
        local = np.zeros((my_rows + 2 * h, W), dtype=np.uint8)
        out = np.empty((my_rows, W), dtype=np.uint8)
        result = np.empty((H, W), dtype=np.uint8) if (rank == 0 and return_output) else None
        if rank == 0 and not return_output:
            result = np.empty((H, W), dtype=np.uint8)

        # Synchronize before timing
        comm.barrier()
        t_start = time.perf_counter()

        comm.scatterv_rows(image, counts, W, local[h : h + my_rows, :])
        comm.barrier()
        t_scatter_end = time.perf_counter()

        t_filter0 = t_scatter_end

        if mode == "row":
            _exchange_halo_1d(comm, local, my_rows, W, h, border)
            t_halo_end = time.perf_counter()
            filtered = apply_kernel_on_halo_block(local, my_rows, W, K, kernel_name, border)
            np.copyto(out, filtered)
            t_compute_end = time.perf_counter()
        else:
            # Non-blocking Isend/Irecv overlapped with inner-row filtering (Section VII)
            up = rank - 1 if rank > 0 else MPI_PROC_NULL
            down = rank + 1 if rank < p - 1 else MPI_PROC_NULL
            send_top = np.ascontiguousarray(local[h : 2 * h, :]).tobytes()
            send_bot = np.ascontiguousarray(local[my_rows : my_rows + h, :]).tobytes()

            if h > 0 and p > 1:
                handle, halo_res = comm.isend_irecv_pair(send_top, up, send_bot, down)
            else:
                handle, halo_res = None, {}

            # Compute strictly interior rows [h : my_rows - h] while halo messages travel
            inner_rows = my_rows - 2 * h
            if inner_rows > 0:
                inner_block = local[h : h + my_rows, :]  # shape (my_rows, W) -> inner valid rows
                out[h : my_rows - h, :] = apply_kernel_on_halo_block(
                    inner_block, inner_rows, W, K, kernel_name, border
                )

            if handle is not None:
                handle.join()
                if halo_res.get("_errors"):
                    raise halo_res["_errors"][0]
                if halo_res["bot_halo"] is not None:
                    local[h + my_rows : 2 * h + my_rows, :] = np.frombuffer(
                        halo_res["bot_halo"], dtype=np.uint8
                    ).reshape(h, W)
                if halo_res["top_halo"] is not None:
                    local[0:h, :] = np.frombuffer(halo_res["top_halo"], dtype=np.uint8).reshape(h, W)
            _fill_vertical_boundary_halos(local, my_rows, h, rank, p, border)
            t_halo_end = time.perf_counter()

            # Compute top h and bottom h boundary rows (or whole block if my_rows <= 2*h)
            if inner_rows <= 0:
                np.copyto(out, apply_kernel_on_halo_block(local, my_rows, W, K, kernel_name, border))
            elif h > 0:
                top_slice = local[0 : 3 * h, :]
                out[0:h, :] = apply_kernel_on_halo_block(top_slice, h, W, K, kernel_name, border)
                bot_slice = local[my_rows - h : my_rows + 2 * h, :]
                out[my_rows - h : my_rows, :] = apply_kernel_on_halo_block(
                    bot_slice, h, W, K, kernel_name, border
                )
            t_compute_end = time.perf_counter()

        comm.barrier()
        t_filter_end = time.perf_counter()

        comm.gatherv_rows(out, counts, H, W, result)
        t_end = time.perf_counter()

        t_scatter = t_scatter_end - t_start
        t_halo = t_halo_end - t_filter0
        t_compute = t_compute_end - t_halo_end
        t_filter = t_filter_end - t_filter0
        t_gather = t_end - t_filter_end
        t_total = t_end - t_start
        block_counts = counts
        imbalance = load_imbalance_ratio(H, p)

    elif mode == "2d":
        grid = choose_2d_grid(p, H, W)
        Pr, Pc = grid
        row_counts = row_partition_counts(H, Pr)
        col_counts = row_partition_counts(W, Pc)
        gr, gc = divmod(rank, Pc)
        tile_h = row_counts[gr]
        tile_w = col_counts[gc]
        if min(row_counts) < h or min(col_counts) < h:
            raise ValueError(
                f"2D tile dimensions ({min(row_counts)}x{min(col_counts)}) must be >= h={h}"
            )

        tile = np.zeros((tile_h + 2 * h, tile_w + 2 * h), dtype=np.uint8)
        out = np.empty((tile_h, tile_w), dtype=np.uint8)
        result = np.empty((H, W), dtype=np.uint8) if rank == 0 else None

        comm.barrier()
        t_start = time.perf_counter()

        comm.scatterv_2d_tiles(
            image, grid, row_counts, col_counts, tile[h : h + tile_h, h : h + tile_w]
        )
        comm.barrier()
        t_scatter_end = time.perf_counter()

        t_filter0 = t_scatter_end
        _exchange_halo_2d(comm, tile, tile_h, tile_w, h, grid, border)
        t_halo_end = time.perf_counter()

        filtered = apply_kernel_on_2d_halo_tile(tile, tile_h, tile_w, K, kernel_name)
        np.copyto(out, filtered)
        t_compute_end = time.perf_counter()

        comm.barrier()
        t_filter_end = time.perf_counter()

        comm.gatherv_2d_tiles(out, grid, row_counts, col_counts, result)
        t_end = time.perf_counter()

        t_scatter = t_scatter_end - t_start
        t_halo = t_halo_end - t_filter0
        t_compute = t_compute_end - t_halo_end
        t_filter = t_filter_end - t_filter0
        t_gather = t_end - t_filter_end
        t_total = t_end - t_start
        block_counts = [row_counts[r // Pc] * col_counts[r % Pc] for r in range(p)]
        imbalance = max(block_counts) / ((H * W) / p)
    else:
        raise ValueError(f"Unsupported decomposition mode: {mode}")

    tmax_scatter = comm.reduce_max(t_scatter)
    tmax_halo = comm.reduce_max(t_halo)
    tmax_compute = comm.reduce_max(t_compute)
    tmax_filter = comm.reduce_max(t_filter)
    tmax_gather = comm.reduce_max(t_gather)
    tmax_total = comm.reduce_max(t_total)

    if rank == 0:
        return ParallelRunResult(
            output=result if return_output else None,
            H=H,
            W=W,
            K=K,
            p=p,
            mode=mode,
            kernel_name=kernel_name,
            border=border,
            t_scatter=tmax_scatter,
            t_halo=tmax_halo,
            t_compute=tmax_compute,
            t_filter=tmax_filter,
            t_gather=tmax_gather,
            t_total=tmax_total,
            load_imbalance=imbalance,
            block_counts=block_counts,
        )
    return None


def _worker_loop(
    rank: int,
    size: int,
    ctrl_up,
    ctrl_down,
    data_in: Dict[int, object],
    data_out: Dict[int, object],
) -> None:
    """Entrypoint for spawned worker processes (ranks 1..p-1)."""
    comm = _PipeComm(rank, size, ctrl_up, ctrl_down, data_in, data_out)
    while True:
        cmd = comm.bcast(None)
        if cmd is None or cmd.get("stop"):
            break
        _execute_rank_iteration(
            comm=comm,
            image=None,
            H=cmd["H"],
            W=cmd["W"],
            K=cmd["K"],
            kernel_name=cmd["kernel_name"],
            border=cmd["border"],
            mode=cmd["mode"],
            return_output=cmd["return_output"],
        )


def _create_pipe_communicators(p: int):
    """Create full point-to-point unidirectional pipes and control pipes for p ranks."""
    ctx = mp.get_context("spawn")
    ctrl_up_w = {}
    ctrl_up_r = {}
    ctrl_down_w = {}
    ctrl_down_r = {}
    for r in range(1, p):
        r_up, w_up = ctx.Pipe(duplex=False)
        r_dn, w_dn = ctx.Pipe(duplex=False)
        ctrl_up_r[r] = r_up
        ctrl_up_w[r] = w_up
        ctrl_down_r[r] = r_dn
        ctrl_down_w[r] = w_dn

    data_in: List[Dict[int, object]] = [{} for _ in range(p)]
    data_out: List[Dict[int, object]] = [{} for _ in range(p)]
    for src in range(p):
        for dst in range(p):
            if src == dst:
                continue
            r_conn, w_conn = ctx.Pipe(duplex=False)
            data_out[src][dst] = w_conn
            data_in[dst][src] = r_conn

    rank0_comm = _PipeComm(0, p, ctrl_up_r, ctrl_down_w, data_in[0], data_out[0])
    procs = []
    for r in range(1, p):
        proc = ctx.Process(
            target=_worker_loop,
            args=(r, p, ctrl_up_w[r], ctrl_down_r[r], data_in[r], data_out[r]),
            daemon=True,
        )
        proc.start()
        procs.append(proc)
    return rank0_comm, procs


def run_parallel_filter(
    image: np.ndarray,
    K: int,
    p: int,
    kernel_name: KernelName = "box",
    border: BorderMode = "zero",
    mode: DecompMode = "row",
    repeats: int = 1,
    return_output: bool = True,
) -> List[ParallelRunResult]:
    """Execute the MPI-style parallel image filter for `repeats` timed runs on `p` processes.

    For `p == 1`, executes the sequential baseline directly without spawning extra workers.
    For `p > 1`, spawns `p - 1` OS processes communicating exclusively via OS pipes, runs
    a quick warmup pass outside timing if `repeats > 1`, and records all timed runs.
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Input image must be a 2D uint8 grayscale array")
    H, W = image.shape
    h = halo_width(K)

    if p == 1:
        results: List[ParallelRunResult] = []
        for idx in range(repeats):
            t0 = time.perf_counter()
            out = sequential_filter(image, K, kernel_name, border)
            t1 = time.perf_counter()
            elapsed = t1 - t0
            results.append(
                ParallelRunResult(
                    output=out if (return_output and idx == repeats - 1) else None,
                    H=H,
                    W=W,
                    K=K,
                    p=1,
                    mode=mode,
                    kernel_name=kernel_name,
                    border=border,
                    t_scatter=0.0,
                    t_halo=0.0,
                    t_compute=elapsed,
                    t_filter=elapsed,
                    t_gather=0.0,
                    t_total=elapsed,
                    load_imbalance=1.0,
                    block_counts=[H if mode != "2d" else H * W],
                )
            )
        return results

    if mode in ("row", "overlap") and min(row_partition_counts(H, p)) < h:
        raise ValueError(f"H={H} too small for p={p} and K={K} (h={h}): each rank needs >= h rows")

    rank0_comm, procs = _create_pipe_communicators(p)
    try:
        results = []
        cmd = {
            "stop": False,
            "H": H,
            "W": W,
            "K": K,
            "kernel_name": kernel_name,
            "border": border,
            "mode": mode,
            "return_output": return_output,
        }
        for idx in range(repeats):
            rank0_comm.bcast(cmd)
            res = _execute_rank_iteration(
                comm=rank0_comm,
                image=image,
                H=H,
                W=W,
                K=K,
                kernel_name=kernel_name,
                border=border,
                mode=mode,
                return_output=(return_output and idx == repeats - 1),
            )
            assert res is not None
            results.append(res)
        return results
    finally:
        try:
            rank0_comm.bcast({"stop": True})
        except BaseException:
            pass
        for proc in procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
