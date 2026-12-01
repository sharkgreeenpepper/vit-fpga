set root [file dirname [file normalize [info script]]]
open_project [file join $root mypaper.xpr]
add_files -fileset sim_1 [file join $root sim tb_axis_loopback.sv]
set_property top tb_axis_loopback [get_filesets sim_1]
if {[file exists [file join $root rtl axis_loopback.v]]} {
 add_files [file join $root rtl axis_loopback.v]
 set_property top axis_loopback [get_filesets sources_1]
}
set_property xsim.simulate.runtime 60us [get_filesets sim_1]
launch_simulation
close_sim
if {[llength $argv] && [lindex $argv 0] eq "synth"} {
 synth_design -top axis_loopback -part xc7z035fbg676-2 -mode out_of_context
 create_clock -period 10 [get_ports clk]
 report_utilization -file [file join $root utilization.rpt]
 report_timing_summary -file [file join $root timing_synth.rpt]
 write_checkpoint -force [file join $root axis_loopback_synth.dcp]
}
close_project
