# Unified Vivado OOC Synthesis + Place & Route for sfu_unit on xc7z035ffg676-2 (100 MHz)
set root [file dirname [file normalize [info script]]]
set part "xc7z035ffg676-2"
if {$argc > 0} { set part [lindex $argv 0] }

set outdir [file join $root build synth_sfu_ooc]
file mkdir $outdir

create_project -in_memory -part $part
read_verilog [list \
 [file join $root rtl sfu_gelu.v] \
 [file join $root rtl sfu_softmax.v] \
 [file join $root rtl sfu_layernorm.v] \
 [file join $root rtl sfu_unit.v] \
]
synth_design -top sfu_unit -mode out_of_context -generic "MAX_LEN=256"
create_clock -period 10.0 [get_ports clk]
opt_design
place_design
route_design
report_utilization -file [file join $outdir sfu_unit_routed_util.rpt]
report_timing_summary -file [file join $outdir sfu_unit_routed_timing.rpt]
report_power -file [file join $outdir sfu_unit_routed_power.rpt]
write_checkpoint -force [file join $outdir sfu_unit_routed.dcp]
close_project
puts "SFU_OOC_IMPL_DONE"
