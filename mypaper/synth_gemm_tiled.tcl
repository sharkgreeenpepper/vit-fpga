set root [file dirname [file normalize [info script]]]
set outdir [file join $root build synth_gemm_tiled]
file mkdir $outdir
create_project -in_memory -part xc7z035ffg676-2
read_verilog [file join $root rtl gemm_tiled_core.v]
synth_design -top gemm_tiled_core -mode out_of_context -generic "TM=16 TK=16 TN=16 P=8"
create_clock -period 10.0 [get_ports clk]
report_utilization -file [file join $outdir gemm_tiled_16x16x16_p8_util.rpt]
report_timing_summary -file [file join $outdir gemm_tiled_16x16x16_p8_timing.rpt]
write_checkpoint -force [file join $outdir gemm_tiled_16x16x16_p8_synth.dcp]
close_project
puts "GEMM_TILED_SYNTH_DONE"
