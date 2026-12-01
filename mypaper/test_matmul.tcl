set root [file dirname [file normalize [info script]]]
create_project -force matmul_sim [file join $root build matmul_sim] -part xc7z035fbg676-2
set_property target_simulator XSim [current_project]
if {[file exists [file join $root rtl matmul_serial.v]]} {add_files [file join $root rtl matmul_serial.v]}
add_files -fileset sim_1 [file join $root sim tb_matmul.sv]
set_property top tb_matmul [get_filesets sim_1]
set_property xsim.simulate.runtime 100ms [get_filesets sim_1]
launch_simulation
close_sim
set f [open [file join $root build matmul_sim matmul_sim.sim sim_1 behav xsim simulate.log] r]
set log [read $f]
close $f
if {![string match {*MATMUL_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {error "Matrix test failed; inspect simulate.log"}
close_project
