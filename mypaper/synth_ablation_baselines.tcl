set root [file dirname [file normalize [info script]]]
set outdir [file join $root build synth_baselines]
file mkdir $outdir

proc run_ooc_synth {name top files generics outdir} {
 create_project -in_memory -part xc7z035ffg676-2
 foreach f $files { read_verilog $f }
 if {$generics ne ""} {
  synth_design -top $top -mode out_of_context -generic $generics
 } else {
  synth_design -top $top -mode out_of_context
 }
 set clk_port [get_ports -quiet -regexp {^(clk|ap_clk)$}]
 if {[llength $clk_port] > 0} {
  create_clock -period 10.0 $clk_port
 }
 report_utilization -file [file join $outdir "${name}_util.rpt"]
 report_timing_summary -file [file join $outdir "${name}_timing.rpt"]
 close_project
 puts "SYNTH_DONE $name"
}

run_ooc_synth "matmul_serial_wait" "matmul_serial_wait" \
 [list [file join $root rtl matmul_serial_wait.v]] "" $outdir

run_ooc_synth "matmul_serial_cached_4x8x4" "matmul_serial_cached" \
 [list [file join $root rtl matmul_serial_cached.v]] "M=4 K=8 N=4 P=2" $outdir

run_ooc_synth "matmul_serial_cached_8x16x8" "matmul_serial_cached" \
 [list [file join $root rtl matmul_serial_cached.v]] "M=8 K=16 N=8 P=2" $outdir

run_ooc_synth "hg_top_4x8x4_p2" "hg_top" \
 [glob [file join $root build hg_m4_k8_n4_p2 solution syn verilog *.v]] "" $outdir

run_ooc_synth "hg_top_8x16x8_p2" "hg_top" \
 [glob [file join $root build hg_m8_k16_n8_p2 solution syn verilog *.v]] "" $outdir

puts "ALL_BASELINES_SYNTH_DONE"
