set root [file dirname [file dirname [file normalize [info script]]]]
foreach spec {{4 8 4 1} {4 8 4 2} {4 8 4 4} {8 16 8 2}} {
 lassign $spec m k n p
 set name hg_m${m}_k${k}_n${n}_p${p}
 open_project -reset [file join $root build $name]
 cd [file join $root build $name]
 set flags "-std=c++17 -DHG_M=$m -DHG_K=$k -DHG_N=$n -DHG_P=$p"
 set_top hg_top
 add_files [file join $root hls hg_matmul.cpp] -cflags $flags
 add_files -tb [file join $root hls hg_matmul.cpp] -cflags $flags
 add_files -tb [file join $root hls hg_matmul_tb.cpp] -cflags $flags
 open_solution -reset solution -flow_target vivado
 set_part xc7z035fbg676-2
 create_clock -period 10
 csim_design
 csynth_design
 cosim_design -rtl verilog
 close_project
 puts "SWEEP_PASS $name"
}
exit
