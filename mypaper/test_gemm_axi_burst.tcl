set root [file dirname [file normalize [info script]]]
set name gemm_axi_burst_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2
add_files [list [file join $root rtl gemm_tiled_wide.v] [file join $root rtl gemm_axi_burst_wrapper.v]]
add_files -fileset sim_1 [list \
 [file join $root sim tb_gemm_axi_burst.sv] \
 [file join $root sim deit_b0_qk_a.hex] \
 [file join $root sim deit_b0_qk_b.hex] \
 [file join $root sim deit_b0_qk_c.hex] \
]
set_property top tb_gemm_axi_burst [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
launch_simulation
close_sim
set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]; close $f
if {![string match {*AXI_BURST_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "tb_gemm_axi_burst failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*AXI_BURST_*} $line]} { puts $line }
}
close_project
