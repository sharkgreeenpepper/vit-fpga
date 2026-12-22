# Phase B1-B: Prime-Dimension (T=197, 257, 577) Zero-Padding Cross-64B AXI4-Burst Ablation
set root [file dirname [file normalize [info script]]]
set name prime_burst_ablation_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2

add_files [list \
 [file join $root rtl gemm_tiled_wide.v] \
 [file join $root rtl gemm_axi_wrapper.v] \
 [file join $root rtl gemm_axi_burst_wrapper.v] \
]
add_files -fileset sim_1 [list [file join $root sim tb_prime_burst_ablation.sv]]
set_property top tb_prime_burst_ablation [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]

launch_simulation
close_sim

set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]
close $f
if {![string match {*PRIME_ABL_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "tb_prime_burst_ablation failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*PRIME_ABL_*} $line]} { puts $line }
}
close_project
