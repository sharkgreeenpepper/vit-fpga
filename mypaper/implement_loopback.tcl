# Module-only implementation; no package pins or board programming.
set root [file dirname [file normalize [info script]]]
create_project -in_memory -part xc7z035fbg676-2
read_verilog [file join $root rtl axis_loopback.v]
read_xdc [file join $root constraints loopback_ooc.xdc]
synth_design -top axis_loopback -mode out_of_context
opt_design
place_design
route_design
report_route_status -file [file join $root route_status.rpt]
report_utilization -file [file join $root utilization_routed.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $root timing_routed.rpt]
report_drc -file [file join $root drc_routed.rpt]
write_checkpoint -force [file join $root axis_loopback_routed.dcp]
set setup_paths [get_timing_paths -delay_type max -max_paths 1]
set hold_paths [get_timing_paths -delay_type min -max_paths 1]
if {![llength $setup_paths] || ![llength $hold_paths]} {error "Missing timing paths"}
set setup [get_property SLACK $setup_paths]
set hold [get_property SLACK $hold_paths]
puts "OOC_RESULT setup_slack_ns=$setup hold_slack_ns=$hold"
if {$setup < 0 || $hold < 0} {error "Module timing failed"}
close_project
