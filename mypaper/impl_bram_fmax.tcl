# Phase B2: OOC Place-and-Route Fmax Sweep for gemm_tiled_bram on xc7z035ffg676-2
# Tests P=64 (64x32x64) and P=128 (32x32x128) at 150 MHz (6.667 ns) and 200 MHz (5.000 ns)
set root [file dirname [file normalize [info script]]]
set outdir [file join $root build impl_bram_fmax]
file mkdir $outdir

foreach spec {
 {bram_p64_150m  64 32  64  64 6.667}
 {bram_p64_200m  64 32  64  64 5.000}
 {bram_p128_150m 32 32 128 128 6.667}
 {bram_p128_200m 32 32 128 128 5.000}
} {
 lassign $spec name tm tk tn p period
 create_project -in_memory -part xc7z035ffg676-2
 read_verilog [file join $root rtl gemm_tiled_bram.v]
 synth_design -top gemm_tiled_bram -mode out_of_context -generic "MAX_TM=$tm MAX_TK=$tk MAX_TN=$tn P=$p BEAT_BYTES=8"
 create_clock -period $period [get_ports clk]
 opt_design
 place_design
 phys_opt_design
 route_design
 report_utilization -file [file join $outdir "${name}_routed_util.rpt"]
 report_timing_summary -file [file join $outdir "${name}_routed_timing.rpt"]
 report_power -file [file join $outdir "${name}_routed_power.rpt"]
 write_checkpoint -force [file join $outdir "${name}_routed.dcp"]
 close_project
 puts "IMPL_BRAM_DONE $name"
}
puts "ALL_IMPL_BRAM_DONE"
