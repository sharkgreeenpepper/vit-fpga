# Phase B3: 0-LSB XSim verification for gemm_sfu_fused_wrapper (modes 0/1/2)
set root [file dirname [file normalize [info script]]]
set name gemm_sfu_fused_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2

add_files [list \
 [file join $root rtl gemm_tiled_bram.v] \
 [file join $root rtl sfu_gelu.v] \
 [file join $root rtl sfu_unified.v] \
 [file join $root rtl gemm_sfu_fused_wrapper.v] \
]
add_files -fileset sim_1 [list [file join $root sim tb_gemm_sfu_fused.sv]]
set_property top tb_gemm_sfu_fused [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]

launch_simulation
close_sim

set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]
close $f
if {![string match {*FUSED_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "tb_gemm_sfu_fused failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*FUSED_*} $line]} { puts $line }
}
close_project
