set root [file dirname [file normalize [info script]]]
set name gemm_axi_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2
add_files [list [file join $root rtl gemm_tiled_wide.v] [file join $root rtl gemm_axi_wrapper.v]]
add_files -fileset sim_1 [file join $root sim tb_gemm_axi.sv]
set_property top tb_gemm_axi [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
launch_simulation
close_sim
set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]; close $f
if {![string match {*GEMM_AXI_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "gemm_axi_wrapper test failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*AXI_*} $line]} { puts $line }
}
close_project
