set root [file dirname [file dirname [file normalize [info script]]]]
set generated [glob [file join $root build hg_matmul solution syn verilog *.v]]
if {[llength $generated]==0} {error "Run hls/run_hg.tcl first"}
open_project [file join $root mypaper.xpr]
add_files -norecurse $generated
update_compile_order -fileset sources_1
close_project
