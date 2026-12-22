# Phase B2: 0-LSB XSim verification for gemm_tiled_bram (P=64 64x32x64 and P=128 32x32x128)
set root [file dirname [file normalize [info script]]]
set name gemm_tiled_bram_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2

add_files [list [file join $root rtl gemm_tiled_bram.v]]
add_files -fileset sim_1 [list [file join $root sim tb_gemm_tiled_bram.sv]]
set_property top tb_gemm_tiled_bram [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]

launch_simulation
close_sim

set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]
close $f
if {![string match {*BRAM_GEMM_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "tb_gemm_tiled_bram failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*BRAM_GEMM_*} $line]} { puts $line }
}
close_project
