"""Bandwidth- and latency-aware analytical cost model for tiled INT8 GEMM on XC7Z035B.

Supports:
1) M2 baseline (gemm_tiled_core): 1B stop-and-wait sync read, no double buffering.
2) M3 upgraded core (gemm_tiled_wide): pipelined wide-beat read (BEAT_BYTES=8),
   ping-pong double buffering, runtime-configurable tile (tm, tk, tn), P parallel DSP MACs.
3) DeiT-Tiny (224x224, batch=1) full-model fixed-tile vs per-layer optimal tile scheduling.
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
from deit_tiny_spec import DEIT_TINY_GEMMS, GemmOp


@dataclass
class CycleBreakdown:
    total_cycles: int
    load_a_cycles: int
    load_b_cycles: int
    compute_cycles: int
    drain_cycles: int
    bytes_a: int
    bytes_b: int
    bus_bytes_total: int


def predict_m2_core(M: int, K: int, N: int, tm: int = 16, tk: int = 16, tn: int = 16,
                    p: int = 8, mem_lat: int = 1) -> CycleBreakdown:
    """Exact cycle model for M2 gemm_tiled_core (no backpressure, sync read latency=mem_lat).
    Each byte read takes (2 + mem_lat) cycles in S_LOAD_A / S_LOAD_B (1 assert + 1 handshake + lat).
    Each (mi, ng) vector takes (k_eff + 2) cycles (INIT + k_eff MAC + WB).
    Each drained element takes 2 cycles (assert valid + handshake).
    """
    load_a = 0
    load_b = 0
    comp = 0
    drain = 0
    bytes_a = 0
    bytes_b = 0
    cyc_per_byte = 2 + mem_lat

    for m0 in range(0, M, tm):
        m_eff = min(tm, M - m0)
        for n0 in range(0, N, tn):
            n_eff = min(tn, N - n0)
            ng_eff = math.ceil(n_eff / p)
            for k0 in range(0, K, tk):
                k_eff = min(tk, K - k0)
                load_a += m_eff * k_eff * cyc_per_byte
                load_b += k_eff * n_eff * cyc_per_byte
                bytes_a += m_eff * k_eff
                bytes_b += k_eff * n_eff
                comp += m_eff * ng_eff * (k_eff + 2)
            drain += m_eff * n_eff * 2

    total = load_a + load_b + comp + drain
    return CycleBreakdown(total, load_a, load_b, comp, drain, bytes_a, bytes_b, bytes_a + bytes_b)


def predict_m3_wide(M: int, K: int, N: int, tm: int = 32, tk: int = 32, tn: int = 32,
                    p: int = 16, beat_bytes: int = 8, bw_bytes_per_clk: float = 8.0,
                    burst_lat: int = 1, double_buffer: bool = True) -> CycleBreakdown:
    """Analytical cycle model for M3 gemm_tiled_wide with pipelined wide-beat reads
    and ping-pong double buffering.

    Parameters:
      beat_bytes: bus width in bytes (e.g., 8 for 64-bit AXI HP0)
      bw_bytes_per_clk: effective memory bandwidth (<= beat_bytes)
      burst_lat: per-request / per-tile response latency in cycles
      double_buffer: whether tile loading overlaps with compute/drain of previous tile
    """
    cycles_per_beat = beat_bytes / bw_bytes_per_clk

    tiles = []
    tot_load_a = 0
    tot_load_b = 0
    tot_comp = 0
    tot_drain = 0
    bytes_a = 0
    bytes_b = 0
    bus_bytes = 0

    for m0 in range(0, M, tm):
        m_eff = min(tm, M - m0)
        for n0 in range(0, N, tn):
            n_eff = min(tn, N - n0)
            ng_eff = math.ceil(n_eff / p)
            k_list = list(range(0, K, tk))
            for idx_k, k0 in enumerate(k_list):
                k_eff = min(tk, K - k0)
                a_beats = m_eff * math.ceil(k_eff / beat_bytes)
                b_beats = k_eff * math.ceil(n_eff / beat_bytes)

                # Pipelined beat stream: first beat after burst_lat+1, remaining beats every (beat_bytes/BW) cycles
                la = int(math.ceil((a_beats - 1) * cycles_per_beat)) + burst_lat + 2
                lb = int(math.ceil((b_beats - 1) * cycles_per_beat)) + burst_lat + 2
                cp = m_eff * ng_eff * (k_eff + 2)
                dr = (m_eff * n_eff + 1) if (idx_k == len(k_list) - 1) else 0

                tot_load_a += la
                tot_load_b += lb
                tot_comp += cp
                tot_drain += dr
                bytes_a += m_eff * k_eff
                bytes_b += k_eff * n_eff
                bus_bytes += (a_beats + b_beats) * beat_bytes
                tiles.append((la + lb + 1, cp, dr))

    if not double_buffer:
        total = sum(ld + cp + dr for ld, cp, dr in tiles)
    else:
        # Exact 2-bank ping-pong pipeline model: bank (i % 2) is freed upon compute completion
        load_end = 0
        comp_end = 0
        bank_free = [0, 0]
        for i, (ld, cp, dr) in enumerate(tiles):
            b = i % 2
            ld_start = max(load_end, bank_free[b])
            load_end = ld_start + ld
            cp_start = max(comp_end, load_end) + 1
            cp_finish = cp_start + cp
            bank_free[b] = cp_finish
            comp_end = cp_finish + dr
        total = comp_end

    return CycleBreakdown(total, tot_load_a, tot_load_b, tot_comp, tot_drain,
                          bytes_a, bytes_b, bus_bytes)


def validate_against_m2_xsim():
    """Verify M2 analytical model against measured XSim logs from GEMM_TILED_M2.md."""
    # (tag, M, K, N, measured_cycles) — non-backpressure cases from gemm_tiled_test.log
    m2_measured = [
        ("edge_1x1x1",    1,   1,    1,      11),
        ("exact_32x32x32", 32, 32,  32,   18944),
        ("deit_cls_head", 1, 192, 1000,  641288),
        ("deit_attn_qk", 197, 64,  197, 1415642),
        ("deit_attn_av", 197, 197,  64, 1334084),
    ]
    print("=== M2 Analytical Model vs XSim Measured Validation ===")
    max_err = 0.0
    for tag, m, k, n, meas in m2_measured:
        pred = predict_m2_core(m, k, n).total_cycles
        err = abs(pred - meas) / meas * 100.0
        max_err = max(max_err, err)
        print(f"  {tag:<16} pred={pred:>9} meas={meas:>9} err={err:.4f}%")
    print(f"  Max M2 Error: {max_err:.4f}%\n")
    return max_err


def optimize_deit_tiny_schedule(bw_bytes_per_clk: float = 4.0, burst_lat: int = 4,
                                max_tm: int = 32, max_tk: int = 32, max_tn: int = 32,
                                p: int = 16, beat_bytes: int = 8):
    """Compare fixed tiling vs bandwidth/latency-aware per-layer tile optimization on DeiT-Tiny."""
    candidates = []
    for tm in [1, 4, 8, 16, 32]:
        for tk in [8, 16, 32]:
            for tn in [16, 32]:
                if tm <= max_tm and tk <= max_tk and tn <= max_tn:
                    candidates.append((tm, tk, tn))

    print(f"=== DeiT-Tiny Full-Model Schedule Comparison (BW={bw_bytes_per_clk} B/clk, LAT={burst_lat}, P={p}) ===")
    print(f"{'Operator':<13} {'Fixed16 cyc':>12} {'Fixed32 cyc':>12} {'OptTile':>10} {'Opt cyc':>12} {'vs F16':>7} {'vs F32':>7} {'TrafficRed':>10}")

    tot_f16 = 0
    tot_f32 = 0
    tot_opt = 0
    tot_m2 = 0
    tot_bus_f16 = 0
    tot_bus_opt = 0

    for op in DEIT_TINY_GEMMS:
        m2_c = predict_m2_core(op.M, op.K, op.N).total_cycles * op.count_per_infer
        f16 = predict_m3_wide(op.M, op.K, op.N, 16, 16, 16, p, beat_bytes, bw_bytes_per_clk, burst_lat, True)
        f32 = predict_m3_wide(op.M, op.K, op.N, 32, 32, 32, p, beat_bytes, bw_bytes_per_clk, burst_lat, True)

        best_tile = None
        best_res = None
        for tm, tk, tn in candidates:
            res = predict_m3_wide(op.M, op.K, op.N, tm, tk, tn, p, beat_bytes, bw_bytes_per_clk, burst_lat, True)
            if best_res is None or res.total_cycles < best_res.total_cycles:
                best_res = res
                best_tile = (tm, tk, tn)

        c_f16 = f16.total_cycles * op.count_per_infer
        c_f32 = f32.total_cycles * op.count_per_infer
        c_opt = best_res.total_cycles * op.count_per_infer
        tot_m2 += m2_c
        tot_f16 += c_f16
        tot_f32 += c_f32
        tot_opt += c_opt
        tot_bus_f16 += f16.bus_bytes_total * op.count_per_infer
        tot_bus_opt += best_res.bus_bytes_total * op.count_per_infer

        tr_red = f16.bus_bytes_total / best_res.bus_bytes_total
        print(f"{op.name:<13} {c_f16:>12,} {c_f32:>12,} {str(best_tile):>10} {c_opt:>12,} "
              f"{c_f16/c_opt:>6.2f}x {c_f32/c_opt:>6.2f}x {tr_red:>9.2f}x")

    print("-" * 92)
    print(f"TOTAL M2 (1B/3clk, P=8)        : {tot_m2:>13,} cycles ({tot_m2/1e8:.3f} s @ 100 MHz)")
    print(f"TOTAL M3 Fixed 16x16x16 (P=16) : {tot_f16:>13,} cycles ({tot_f16/1e8:.3f} s @ 100 MHz) | {tot_m2/tot_f16:.2f}x vs M2 | Bus={tot_bus_f16/1e6:.1f} MB")
    print(f"TOTAL M3 Fixed 32x32x32 (P=16) : {tot_f32:>13,} cycles ({tot_f32/1e8:.3f} s @ 100 MHz) | {tot_m2/tot_f32:.2f}x vs M2")
    print(f"TOTAL M3 Opt Per-Layer (P=16)  : {tot_opt:>13,} cycles ({tot_opt/1e8:.3f} s @ 100 MHz) | {tot_m2/tot_opt:.2f}x vs M2 | Bus={tot_bus_opt/1e6:.1f} MB")


def validate_against_m3_xsim():
    """Verify M3 analytical model against measured XSim logs from gemm_tiled_wide_test.log."""
    m3_measured = [
        ("cls_f16_bw4_l4",  1, 192, 1000, 16, 16, 16, 4.0, 4,  58612),
        ("cls_opt_bw4_l4",  1, 192, 1000,  1, 32, 32, 4.0, 4,  51499),
        ("qk_f16_bw8_l1", 197,  64,  197, 16, 16, 16, 8.0, 1, 224115),
        ("qk_f32_bw8_l1", 197,  64,  197, 32, 32, 32, 8.0, 1, 213365),
        ("qk_f16_bw4_l4", 197,  64,  197, 16, 16, 16, 4.0, 4, 224244),
        ("qk_f32_bw4_l4", 197,  64,  197, 32, 32, 32, 4.0, 4, 213625),
        ("av_f16_bw4_l4", 197, 197,   64, 16, 16, 16, 4.0, 4, 189313),
        ("av_f32_bw4_l4", 197, 197,   64, 32, 32, 32, 4.0, 4, 179583),
    ]
    print("=== M3 Analytical Model vs gemm_tiled_wide XSim Measured Validation ===")
    errs = []
    for tag, m, k, n, tm, tk, tn, bw, lat, meas in m3_measured:
        pred = predict_m3_wide(m, k, n, tm, tk, tn, p=16, beat_bytes=8,
                               bw_bytes_per_clk=bw, burst_lat=lat, double_buffer=True).total_cycles
        err = abs(pred - meas) / meas * 100.0
        errs.append(err)
        print(f"  {tag:<18} pred={pred:>8} meas={meas:>8} err={err:.2f}%")
    print(f"  Mean M3 Error: {sum(errs)/len(errs):.2f}%, Max M3 Error: {max(errs):.2f}%\n")
    return max(errs)


def optimize_under_sram_budget(sram_budget_bytes: int = 32768, bw_bytes_per_clk: float = 2.0,
                               burst_lat: int = 8, p: int = 16, beat_bytes: int = 8):
    """Per-layer tile shape optimization under a FIXED total on-chip SRAM budget:
    2*(tm*tk + tk*tn) + 4*(tm*tn) <= sram_budget_bytes (double-buffered A/B + INT32 C).
    Demonstrates why asymmetric per-layer tiling beats a single fixed square tile.
    """
    candidates = []
    for tm in [1, 8, 16, 32, 64, 128]:
        for tk in [8, 16, 32, 64, 128]:
            for tn in [16, 32, 64, 128]:
                sram = 2 * (tm * tk + tk * tn) + 4 * (tm * tn)
                if sram <= sram_budget_bytes:
                    candidates.append((tm, tk, tn, sram))

    # Best single fixed tile across the whole model under the same SRAM budget
    best_fixed_tile = None
    best_fixed_tot = None
    best_fixed_bus = None
    for tm, tk, tn, _ in candidates:
        tot = 0
        bus = 0
        for op in DEIT_TINY_GEMMS:
            r = predict_m3_wide(op.M, op.K, op.N, tm, tk, tn, p, beat_bytes, bw_bytes_per_clk, burst_lat, True)
            tot += r.total_cycles * op.count_per_infer
            bus += r.bus_bytes_total * op.count_per_infer
        if best_fixed_tot is None or tot < best_fixed_tot:
            best_fixed_tot = tot
            best_fixed_tile = (tm, tk, tn)
            best_fixed_bus = bus

    print(f"=== Fixed-SRAM-Budget ({sram_budget_bytes//1024} KB) Per-Layer Optimization (BW={bw_bytes_per_clk} B/clk, LAT={burst_lat}, P={p}) ===")
    print(f"Best Single Fixed Tile: {best_fixed_tile} -> {best_fixed_tot:,} cycles, Bus={best_fixed_bus/1e6:.2f} MB")
    print(f"{'Operator':<13} {'Fixed cyc':>12} {'OptTile':>14} {'SRAM(KB)':>8} {'Opt cyc':>12} {'Speedup':>8} {'BusRed':>7}")
    opt_tot = 0
    opt_bus = 0
    for op in DEIT_TINY_GEMMS:
        rf = predict_m3_wide(op.M, op.K, op.N, *best_fixed_tile, p, beat_bytes, bw_bytes_per_clk, burst_lat, True)
        best_r = None
        best_cfg = None
        for tm, tk, tn, sram in candidates:
            r = predict_m3_wide(op.M, op.K, op.N, tm, tk, tn, p, beat_bytes, bw_bytes_per_clk, burst_lat, True)
            if best_r is None or (r.total_cycles, r.bus_bytes_total) < (best_r.total_cycles, best_r.bus_bytes_total):
                best_r = r
                best_cfg = (tm, tk, tn, sram)
        cf = rf.total_cycles * op.count_per_infer
        co = best_r.total_cycles * op.count_per_infer
        opt_tot += co
        opt_bus += best_r.bus_bytes_total * op.count_per_infer
        print(f"{op.name:<13} {cf:>12,} {str(best_cfg[:3]):>14} {best_cfg[3]/1024:>7.1f} {co:>12,} "
              f"{cf/co:>7.2f}x {rf.bus_bytes_total/best_r.bus_bytes_total:>6.2f}x")
    print(f"TOTAL Per-Layer Opt: {opt_tot:,} cycles ({best_fixed_tot/opt_tot:.3f}x vs best fixed), "
          f"Bus={opt_bus/1e6:.2f} MB ({best_fixed_bus/opt_bus:.2f}x traffic reduction)\n")


@dataclass
class AxiBurstMetrics:
    total_cycles: int
    load_cycles: int
    compute_cycles: int
    ar_tx: int
    ar_beats: int
    aw_tx: int
    rd_bus_bytes: int
    wr_bus_bytes: int
    total_bus_bytes: int


def _line_cache_refills(addr_ranges: List[Tuple[int, int]], line_bytes: int = 64) -> int:
    """Exact single-line 64B cache refill count (matches gemm_axi_burst_wrapper)."""
    cached_line = None
    refills = 0
    for start, length in addr_ranges:
        end = start + length - 1
        first_line = start // line_bytes
        last_line = end // line_bytes
        for ln in range(first_line, last_line + 1):
            if ln != cached_line:
                refills += 1
                cached_line = ln
    return refills


def predict_axi_burst_metrics(M: int, K: int, N: int, tm: int = 32, tk: int = 32, tn: int = 64,
                              p: int = 64, beat_bytes: int = 8, line_bytes: int = 64,
                              rd_lat: int = 4, wr_lat: int = 2,
                              a_base: int = 0x10000, b_base: int = 0x40000,
                              c_base: int = 0x100000) -> AxiBurstMetrics:
    """Burst-aware analytical model for gemm_axi_burst_wrapper (64B ARLEN=7 line cache
    + dual-INT32 64-bit write coalescing + 16 inflight BRESPs).
    """
    beats_per_line = line_bytes // beat_bytes
    ar_tx = 0
    aw_tx = 0
    tot_load = 0
    tot_comp = 0
    cached_line = None
    tiles = []

    for m0 in range(0, M, tm):
        m_eff = min(tm, M - m0)
        for n0 in range(0, N, tn):
            n_eff = min(tn, N - n0)
            ng_eff = math.ceil(n_eff / p)
            k_list = list(range(0, K, tk))
            for idx_k, k0 in enumerate(k_list):
                k_eff = min(tk, K - k0)
                t_refills = 0
                a_beats = m_eff * math.ceil(k_eff / beat_bytes)
                b_beats = k_eff * math.ceil(n_eff / beat_bytes)
                # Load A rows in tile
                for mi in range(m_eff):
                    r_addr = a_base + (m0 + mi) * K + k0
                    for bk in range(0, k_eff, beat_bytes):
                        blen = min(beat_bytes, k_eff - bk)
                        s = r_addr + bk
                        e = s + blen - 1
                        for ln in range(s // line_bytes, e // line_bytes + 1):
                            if ln != cached_line:
                                t_refills += 1
                                cached_line = ln
                # Load B rows in tile
                for ki in range(k_eff):
                    r_addr = b_base + (k0 + ki) * N + n0
                    for bn in range(0, n_eff, beat_bytes):
                        blen = min(beat_bytes, n_eff - bn)
                        s = r_addr + bn
                        e = s + blen - 1
                        for ln in range(s // line_bytes, e // line_bytes + 1):
                            if ln != cached_line:
                                t_refills += 1
                                cached_line = ln

                ar_tx += t_refills
                # Per-refill overhead (rd_lat + burst beats + FSM turn) + hit beat cycles
                ld_t = t_refills * (rd_lat + beats_per_line + 1) + (a_beats + b_beats)
                cp_t = m_eff * ng_eff * (k_eff + 2)
                dr_t = 0
                if idx_k == len(k_list) - 1:
                    t_aw = 0
                    for mi in range(m_eff):
                        row_base = c_base + (m0 + mi) * N * 4 + n0 * 4
                        prev_word = None
                        for ni in range(n_eff):
                            w_addr = (row_base + ni * 4) // beat_bytes
                            if w_addr != prev_word:
                                t_aw += 1
                                prev_word = w_addr
                    aw_tx += t_aw
                    # Dual-INT32 drain overlaps with AXI AW/W pipeline
                    dr_t = m_eff * n_eff + max(0, t_aw - m_eff * n_eff) + wr_lat
                tot_load += ld_t
                tot_comp += cp_t
                tiles.append((ld_t, cp_t, dr_t))

    load_end = 0
    comp_end = 0
    bank_free = [0, 0]
    for i, (ld, cp, dr) in enumerate(tiles):
        b = i % 2
        ld_start = max(load_end, bank_free[b])
        load_end = ld_start + ld
        cp_start = max(comp_end, load_end) + 1
        cp_finish = cp_start + cp
        bank_free[b] = cp_finish
        comp_end = cp_finish + dr

    ar_beats = ar_tx * beats_per_line
    rd_bus = ar_beats * beat_bytes
    wr_bus = aw_tx * beat_bytes
    return AxiBurstMetrics(comp_end, tot_load, tot_comp, ar_tx, ar_beats, aw_tx,
                           rd_bus, wr_bus, rd_bus + wr_bus)


def validate_against_prime_burst_xsim():
    """Validate burst-aware model against Phase B1-B XSim ablation (tb_prime_burst_ablation.sv)."""
    # (tag, T_pad, meas_cycles, meas_ar_tx, meas_aw_tx)
    measured = [
        ("T197_pad16",    208, 103481,  4464,  21632),
        ("T197_pad64",    256, 136549,  4096,  32768),
        ("T197_zero_pad", 197, 102928,  4719,  19797),
        ("T257_pad16",    272, 170833,  7328,  36992),
        ("T257_pad64",    320, 212671,  6400,  51200),
        ("T257_zero_pad", 257, 170109,  7718,  33665),
        ("T577_pad16",    592, 761333, 32208, 175232),
        ("T577_pad64",    640, 847021, 25600, 204800),
        ("T577_zero_pad", 577, 764939, 34473, 169345),
    ]
    print("=== Burst-Aware AXI4 Model vs Prime-T XSim Measured Validation ===")
    ar_errs, aw_errs, cyc_errs = [], [], []
    for tag, tp, m_cyc, m_ar, m_aw in measured:
        pr = predict_axi_burst_metrics(tp, 64, tp, tm=32, tk=32, tn=64, p=64)
        e_ar = abs(pr.ar_tx - m_ar) / m_ar * 100.0
        e_aw = abs(pr.aw_tx - m_aw) / m_aw * 100.0
        e_cyc = abs(pr.total_cycles - m_cyc) / m_cyc * 100.0
        ar_errs.append(e_ar)
        aw_errs.append(e_aw)
        cyc_errs.append(e_cyc)
        print(f"  {tag:<14} AR: {pr.ar_tx:>5}/{m_ar:>5} ({e_ar:.2f}%) | "
              f"AW: {pr.aw_tx:>6}/{m_aw:>6} ({e_aw:.2f}%) | "
              f"cyc: {pr.total_cycles:>7}/{m_cyc:>7} ({e_cyc:.2f}%)")
    print(f"  Mean Err -> AR={sum(ar_errs)/len(ar_errs):.2f}%, "
          f"AW={sum(aw_errs)/len(aw_errs):.2f}%, Cycles={sum(cyc_errs)/len(cyc_errs):.2f}%\n")
    return max(ar_errs), max(aw_errs), max(cyc_errs)


if __name__ == "__main__":
    validate_against_m2_xsim()
    validate_against_m3_xsim()
    validate_against_prime_burst_xsim()
    for bw, lat in [(2.0, 4), (4.0, 4), (8.0, 1)]:
        optimize_deit_tiny_schedule(bw_bytes_per_clk=bw, burst_lat=lat)
        print()
    optimize_under_sram_budget(sram_budget_bytes=32768, bw_bytes_per_clk=2.0, burst_lat=8, p=16)
