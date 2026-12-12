set root [file dirname [file normalize [info script]]]
foreach p {8 16 32 64} {
 set name psweep_sim_p${p}
 create_project -force $name [file join $root build $name] -part xc7z035ffg676-2
 add_files [file join $root rtl gemm_tiled_wide.v]
 add_files -fileset sim_1 [file join $root sim tb_p_sweep.sv]
 set_property top tb_p_sweep [get_filesets sim_1]
 set_property generic "MAX_TM=32 MAX_TK=32 MAX_TN=64 P=$p BEAT_BYTES=8" [get_filesets sim_1]
 set_property xsim.simulate.runtime all [get_filesets sim_1]
 launch_simulation
 close_sim
 set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
 set log [read $f]; close $f
 if {![string match {*PSWEEP_DONE*} $log] || [string match {*Fatal*} $log]} {
  error "P-sweep sim failed for P=$p"
 }
 foreach line [split $log "\n"] {
  if {[string match {*PSWEEP_PASS*} $line]} { puts $line }
 }
 close_project
}
puts "ALL_PSWEEP_SIM_PASS"
