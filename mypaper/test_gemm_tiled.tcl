set root [file dirname [file normalize [info script]]]
set name gemm_tiled_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2
add_files [file join $root rtl gemm_tiled_core.v]
add_files -fileset sim_1 [file join $root sim tb_gemm_tiled.sv]
set_property top tb_gemm_tiled [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
launch_simulation
close_sim
set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]; close $f
if {![string match {*GEMM_TILED_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "gemm_tiled_core test failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*GEMM_TILED_*} $line]} { puts $line }
}
close_project
