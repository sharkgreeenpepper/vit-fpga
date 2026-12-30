# 先运行 python ../vit_z7035/gen_b6_vectors.py build/b6_vectors.hex
set root [file dirname [file normalize [info script]]]
set name b6_vectors_sim
set dir [file join $root build $name]
create_project -force $name $dir -part xc7z035ffg676-2
add_files [list [file join $root rtl sfu_layernorm_vec4.v] [file join $root rtl sfu_softmax_par8.v]]
add_files -fileset sim_1 [list [file join $root sim tb_b6_vectors.sv] [file join $root build b6_vectors.hex]]
set_property top tb_b6_vectors [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
launch_simulation
close_sim
set fd [open [file join $dir $name.sim sim_1 behav xsim simulate.log]]
set log [read $fd]
close $fd
if {![string match {*B6_VECTORS_PASS*} $log] || [string match {*Fatal*} $log]} {error "B6 vectors failed"}
close_project
