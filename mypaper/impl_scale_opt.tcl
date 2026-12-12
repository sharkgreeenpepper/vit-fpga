# Option 2: Unified Vivado OOC Synthesis + Place & Route for Large Tile (64x32x64, P=64)
# and High-Parallelism (32x32x128, P=128) scaling evaluation on xc7z035ffg676-2 @ 100 MHz.
set root [file dirname [file normalize [info script]]]
set outdir [file join $root build impl_scale_opt]
file mkdir $outdir

foreach spec {
 {p64_t64x32x64   64 32 64  64}
 {p128_t32x32x128 32 32 128 128}
} {
 lassign $spec name tm tk tn p
 create_project -in_memory -part xc7z035ffg676-2
 read_verilog [file join $root rtl gemm_tiled_wide.v]
 synth_design -top gemm_tiled_wide -mode out_of_context -generic "MAX_TM=$tm MAX_TK=$tk MAX_TN=$tn P=$p BEAT_BYTES=8"
 create_clock -period 10.0 [get_ports clk]
 opt_design
 place_design
 route_design
 report_utilization -file [file join $outdir "${name}_routed_util.rpt"]
 report_timing_summary -file [file join $outdir "${name}_routed_timing.rpt"]
 report_power -file [file join $outdir "${name}_routed_power.rpt"]
 write_checkpoint -force [file join $outdir "${name}_routed.dcp"]
 close_project
 puts "IMPL_SCALE_DONE $name"
}
puts "ALL_IMPL_SCALE_DONE"
