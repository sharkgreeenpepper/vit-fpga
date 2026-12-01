set root [file dirname [file normalize [info script]]]
create_project -in_memory -part xc7z035fbg676-2
read_verilog [file join $root rtl matmul_serial.v]
synth_design -top matmul_serial -mode out_of_context
create_clock -period 10 [get_ports clk]
report_utilization -file [file join $root matmul_utilization.rpt]
report_timing_summary -file [file join $root matmul_timing_synth.rpt]
write_checkpoint -force [file join $root matmul_synth.dcp]
close_project
