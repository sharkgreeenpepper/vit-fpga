# Unified Vivado OOC Synthesis + Place & Route (Implementation) sweep for P = 8, 16, 32, 64
# Fixed tile capacity MAX_TM=32, MAX_TK=32, MAX_TN=64, BEAT_BYTES=8, 100 MHz clock target.
set root [file dirname [file normalize [info script]]]
set outdir [file join $root build impl_p_sweep]
file mkdir $outdir

foreach p {8 16 32 64} {
 create_project -in_memory -part xc7z035ffg676-2
 read_verilog [file join $root rtl gemm_tiled_wide.v]
 synth_design -top gemm_tiled_wide -mode out_of_context -generic "MAX_TM=32 MAX_TK=32 MAX_TN=64 P=$p BEAT_BYTES=8"
 create_clock -period 10.0 [get_ports clk]
 opt_design
 place_design
 route_design
 report_utilization -file [file join $outdir "p${p}_routed_util.rpt"]
 report_timing_summary -file [file join $outdir "p${p}_routed_timing.rpt"]
 report_power -file [file join $outdir "p${p}_routed_power.rpt"]
 write_checkpoint -force [file join $outdir "p${p}_routed.dcp"]
 close_project
 puts "IMPL_PSWEEP_DONE P=$p"
}
puts "ALL_IMPL_PSWEEP_DONE"
