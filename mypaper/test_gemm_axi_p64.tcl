set root [file dirname [file normalize [info script]]]
set name gemm_axi_p64_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2
add_files [list [file join $root rtl gemm_tiled_wide.v] [file join $root rtl gemm_axi_wrapper.v]]
add_files -fileset sim_1 [list \
 [file join $root sim tb_gemm_axi_p64.sv] \
 [file join $root sim deit_b0_qk_a.hex] \
 [file join $root sim deit_b0_qk_b.hex] \
 [file join $root sim deit_b0_qk_c.hex] \
]
set_property top tb_gemm_axi_p64 [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
launch_simulation
close_sim
set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]; close $f
if {![string match {*AXI_P64_DEIT_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "tb_gemm_axi_p64 failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*AXI_P64_DEIT_PASS*} $line]} { puts $line }
}
close_project
