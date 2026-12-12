"""Direction A: P=8/16/32/64 Roofline, Bandwidth-Bound Regime, and Tile/Residency Pareto Analysis
for DeiT-Tiny (224x224, batch=1, 1.2537 GMACs) on XC7Z035B.
"""
from deit_tiny_spec import DEIT_TINY_GEMMS
from cost_model import predict_m3_wide


def full_model_stats(tm, tk, tn, p, bw, lat, double_buffer=True):
    tot_cyc = 0
    tot_bus = 0
    tot_comp = 0
    tot_load = 0
    for op in DEIT_TINY_GEMMS:
        r = predict_m3_wide(op.M, op.K, op.N, tm, tk, tn, p=p, beat_bytes=8,
                            bw_bytes_per_clk=bw, burst_lat=lat, double_buffer=double_buffer)
        tot_cyc += r.total_cycles * op.count_per_infer
        tot_bus += r.bus_bytes_total * op.count_per_infer
        tot_comp += r.compute_cycles * op.count_per_infer
        tot_load += (r.load_a_cycles + r.load_b_cycles) * op.count_per_infer
    return tot_cyc, tot_bus, tot_comp, tot_load


def run_roofline_sweep():
    print("=== 1. Roofline Sweep: P in {8, 16, 32, 64, 128} x BW in {2, 4, 8} B/clk (Tile 32x32x64 / 32x32x128 for P=128, LAT=4 except BW=8 LAT=1) ===")
    print(f"{'P':>3} {'Tile':>10} {'BW':>4} {'LAT':>3} {'TotalCycles':>13} {'FPS@100M':>9} {'GOPS@100M':>10} {'Load/Comp':>10} {'Regime':<14} {'Bus(MB)':>8}")
    total_ops = sum(op.total_macs for op in DEIT_TINY_GEMMS) * 2
    for p, tm, tk, tn in [(8,32,32,64), (16,32,32,64), (32,32,32,64), (64,32,32,64), (64,64,32,64), (128,32,32,128)]:
        for bw, lat in [(2.0, 4), (4.0, 4), (8.0, 1)]:
            cyc, bus, comp, load = full_model_stats(tm, tk, tn, p, bw, lat, True)
            fps = 1e8 / cyc
            gops = total_ops / (cyc * 1e-8) / 1e9
            ratio = load / comp
            regime = "Memory-Bound" if ratio > 1.0 else "Compute-Bound"
            tstr = f"{tm}x{tk}x{tn}"
            print(f"{p:>3} {tstr:>10} {bw:>4.0f} {lat:>3} {cyc:>13,} {fps:>9.2f} {gops:>10.2f} {ratio:>9.2f}x {regime:<14} {bus/1e6:>8.2f}")
    print()


def run_tile_ablation_at_p64():
    print("=== 2. Tile Size & Double-Buffer Ablation at P=64 (Bandwidth-Bound Regime: BW=2 & BW=4 B/clk, LAT=4) ===")
    print(f"{'Config':<32} {'BW':>3} {'TotalCycles':>13} {'Speedup':>8} {'Bus(MB)':>8} {'BusRed':>7}")
    for bw in [2.0, 4.0]:
        base_cyc, base_bus, _, _ = full_model_stats(16, 16, 16, 64, bw, 4, double_buffer=False)
        configs = [
            ("16x16x16 No-DB (Baseline)", 16, 16, 16, False),
            ("16x16x16 + DoubleBuffer",   16, 16, 16, True),
            ("32x32x32 + DoubleBuffer",   32, 32, 32, True),
            ("32x32x64 + DoubleBuffer",   32, 32, 64, True),
            ("64x32x64 + DoubleBuffer",   64, 32, 64, True),
        ]
        for name, tm, tk, tn, db in configs:
            cyc, bus, _, _ = full_model_stats(tm, tk, tn, 64, bw, 4, double_buffer=db)
            print(f"{name:<32} {bw:>3.0f} {cyc:>13,} {base_cyc/cyc:>7.2f}x {bus/1e6:>8.2f} {base_bus/bus:>6.2f}x")
        print()


def run_sram_budget_per_layer_p64():
    print("=== 3. Fixed-SRAM-Budget (32 KB) Per-Layer Optimization at P=64 (BW=2 B/clk, LAT=4) ===")
    sram_budget = 32768
    cands = []
    for tm in [1, 8, 16, 32, 64, 128]:
        for tk in [8, 16, 32, 64, 128]:
            for tn in [64, 128]:
                sram = 2 * (tm * tk + tk * tn) + 4 * (tm * tn)
                if sram <= sram_budget:
                    cands.append((tm, tk, tn, sram))

    best_fix = None
    for tm, tk, tn, sram in cands:
        cyc, bus, _, _ = full_model_stats(tm, tk, tn, 64, 2.0, 4, True)
        if best_fix is None or cyc < best_fix[0]:
            best_fix = (cyc, bus, (tm, tk, tn), sram)

    print(f"Best Single Fixed Tile: {best_fix[2]} ({best_fix[3]/1024:.1f} KB) -> {best_fix[0]:,} cycles, Bus={best_fix[1]/1e6:.2f} MB")
    print(f"{'Operator':<13} {'Fixed cyc':>12} {'OptTile':>14} {'SRAM(KB)':>8} {'Opt cyc':>12} {'Speedup':>8} {'BusRed':>7}")
    opt_cyc_tot = 0
    opt_bus_tot = 0
    for op in DEIT_TINY_GEMMS:
        rf = predict_m3_wide(op.M, op.K, op.N, *best_fix[2], p=64, beat_bytes=8, bw_bytes_per_clk=2.0, burst_lat=4, double_buffer=True)
        best_r = None
        best_c = None
        for tm, tk, tn, sram in cands:
            r = predict_m3_wide(op.M, op.K, op.N, tm, tk, tn, p=64, beat_bytes=8, bw_bytes_per_clk=2.0, burst_lat=4, double_buffer=True)
            if best_r is None or (r.total_cycles, r.bus_bytes_total) < (best_r.total_cycles, best_r.bus_bytes_total):
                best_r = r
                best_c = (tm, tk, tn, sram)
        cf = rf.total_cycles * op.count_per_infer
        co = best_r.total_cycles * op.count_per_infer
        opt_cyc_tot += co
        opt_bus_tot += best_r.bus_bytes_total * op.count_per_infer
        print(f"{op.name:<13} {cf:>12,} {str(best_c[:3]):>14} {best_c[3]/1024:>7.1f} {co:>12,} "
              f"{cf/co:>7.2f}x {rf.bus_bytes_total/best_r.bus_bytes_total:>6.2f}x")
    print(f"TOTAL Per-Layer Opt @ P=64: {opt_cyc_tot:,} cycles ({best_fix[0]/opt_cyc_tot:.3f}x vs best fixed), "
          f"Bus={opt_bus_tot/1e6:.2f} MB ({best_fix[1]/opt_bus_tot:.2f}x traffic reduction)\n")


if __name__ == "__main__":
    run_roofline_sweep()
    run_tile_ablation_at_p64()
    run_sram_budget_per_layer_p64()
