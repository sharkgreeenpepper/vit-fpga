# Phase B3-2: OOC synth + route comparison for sfu_unified at 100 MHz and 150 MHz (vs sfu_unit baseline)
set root [file dirname [file normalize [info script]]]
set outdir [file join $root build impl_sfu_unified]
file mkdir $outdir

foreach spec {
 {sfu_unified_100m 10.000}
 {sfu_unified_150m  6.667}
 {sfu_unified_200m  5.000}
} {
 lassign $spec name period
 create_project -in_memory -part xc7z035ffg676-2
 read_verilog [list [file join $root rtl sfu_gelu.v] [file join $root rtl sfu_unified.v]]
 synth_design -top sfu_unified -mode out_of_context -generic "MAX_LEN=256"
 create_clock -period $period [get_ports clk]
 opt_design
 place_design
 phys_opt_design
 route_design
 report_utilization -file [file join $outdir "${name}_routed_util.rpt"]
 report_timing_summary -file [file join $outdir "${name}_routed_timing.rpt"]
 report_power -file [file join $outdir "${name}_routed_power.rpt"]
 close_project
 puts "IMPL_SFU_UNIFIED_DONE $name"
}
puts "ALL_IMPL_SFU_UNIFIED_DONE"
