set root [file dirname [file normalize [info script]]]
open_project [file join $root mypaper.xpr]
add_files -norecurse [file join $root rtl matmul_serial_wait.v]
add_files -fileset sim_1 -norecurse [list [file join $root sim operand_memory_model.sv] [file join $root sim tb_memory_compare.sv]]
update_compile_order -fileset sources_1
close_project
