set root [file dirname [file normalize [info script]]]
set name sfu_axi_sim
create_project -force $name [file join $root build $name] -part xc7z035ffg676-2
add_files [list \
 [file join $root rtl sfu_gelu.v] \
 [file join $root rtl sfu_softmax.v] \
 [file join $root rtl sfu_layernorm.v] \
 [file join $root rtl sfu_unit.v] \
 [file join $root rtl sfu_axi_wrapper.v] \
]
add_files -fileset sim_1 [list \
 [file join $root sim tb_sfu_axi.sv] \
 [file join $root sim sfu_ln_in.hex] \
 [file join $root sim sfu_ln_gamma.hex] \
 [file join $root sim sfu_ln_beta.hex] \
 [file join $root sim sfu_ln_gold.hex] \
 [file join $root sim sfu_sm_in.hex] \
 [file join $root sim sfu_sm_gold.hex] \
 [file join $root sim sfu_ge_in.hex] \
 [file join $root sim sfu_ge_gold.hex] \
]
set_property top tb_sfu_axi [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
launch_simulation
close_sim
set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]; close $f
if {![string match {*SFU_AXI_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "tb_sfu_axi failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*SFU_AXI_*} $line]} { puts $line }
}
close_project
