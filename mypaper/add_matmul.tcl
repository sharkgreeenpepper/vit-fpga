set root [file dirname [file normalize [info script]]]
open_project [file join $root mypaper.xpr]
add_files -norecurse [file join $root rtl matmul_serial.v]
add_files -fileset sim_1 -norecurse [file join $root sim tb_matmul.sv]
update_compile_order -fileset sources_1
close_project
