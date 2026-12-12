set root [file dirname [file normalize [info script]]]
foreach spec {{4 8 4 1 1} {4 8 4 2 1} {4 8 4 4 1} {4 8 4 2 3} {8 16 8 2 1}} {
 lassign $spec m k n bw lat
 set name ablation_m${m}_k${k}_n${n}_bw${bw}_lat${lat}
 create_project -force $name [file join $root build $name] -part xc7z035ffg676-2
 add_files [glob [file join $root build hg_m${m}_k${k}_n${n}_p2 solution syn verilog *.v]]
 add_files [list [file join $root rtl matmul_serial_wait.v] [file join $root rtl matmul_serial_cached.v]]
 add_files -fileset sim_1 [list [file join $root sim operand_memory_model.sv] [file join $root sim tb_ablation_memory.sv]]
 set_property top tb_ablation_memory [get_filesets sim_1]
 set_property generic "M=$m K=$k N=$n P=2 BW=$bw LATENCY=$lat" [get_filesets sim_1]
 set_property xsim.simulate.runtime 1ms [get_filesets sim_1]
 launch_simulation
 close_sim
 set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
 set log [read $f]; close $f
 if {![string match {*ABLATION_PASS*} $log] || [string match {*Fatal*} $log]} {error "Ablation test failed $name"}
 foreach line [split $log "\n"] {
  if {[string match {*ABLATION_PASS*} $line]} {puts $line}
 }
 close_project
}
