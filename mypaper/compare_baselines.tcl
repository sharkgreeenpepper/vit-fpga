set root [file dirname [file normalize [info script]]]
set specs {{4 8 4 1} {4 8 4 2} {4 8 4 4} {8 16 8 2}}
if {[llength $argv]} {set specs [list [lindex $specs [lindex $argv 0]]]}
foreach spec $specs {
 lassign $spec m k n p
 set name hg_m${m}_k${k}_n${n}_p${p}
 create_project -force compare_$name [file join $root build compare_$name] -part xc7z035ffg676-2
 add_files [glob [file join $root build $name solution syn verilog *.v]]
 add_files [file join $root rtl matmul_serial.v]
 add_files -fileset sim_1 [file join $root sim tb_compare.sv]
 set_property top tb_compare [get_filesets sim_1]
 set_property generic "M=$m K=$k N=$n P=$p" [get_filesets sim_1]
 set_property xsim.simulate.runtime 1ms [get_filesets sim_1]
 launch_simulation
 close_sim
 set f [open [file join $root build compare_$name compare_$name.sim sim_1 behav xsim simulate.log]]
 set log [read $f];close $f
 if {![string match {*COMPARE_PASS*} $log] || [string match {*Fatal*} $log]} {error "Comparison failed $name"}
 close_project
}
