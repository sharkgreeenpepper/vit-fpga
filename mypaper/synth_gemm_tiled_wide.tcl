set root [file dirname [file normalize [info script]]]
set outdir [file join $root build synth_gemm_tiled_wide]
file mkdir $outdir
create_project -in_memory -part xc7z035fbg676-2
read_verilog [file join $root rtl gemm_tiled_wide.v]
synth_design -top gemm_tiled_wide -mode out_of_context -generic "MAX_TM=32 MAX_TK=32 MAX_TN=32 P=16 BEAT_BYTES=8"
create_clock -period 10.0 [get_ports clk]
report_utilization -file [file join $outdir gemm_tiled_wide_32x32x32_p16_util.rpt]
report_timing_summary -file [file join $outdir gemm_tiled_wide_32x32x32_p16_timing.rpt]
write_checkpoint -force [file join $outdir gemm_tiled_wide_32x32x32_p16_synth.dcp]
close_project
puts "GEMM_TILED_WIDE_SYNTH_DONE"
