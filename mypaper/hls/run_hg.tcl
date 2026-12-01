set root [file dirname [file dirname [file normalize [info script]]]]
open_project -reset [file join $root build hg_matmul]
cd [file join $root build hg_matmul]
set_top hg_top
if {[file exists [file join $root hls hg_matmul.cpp]]} {
add_files [file join $root hls hg_matmul.cpp] -cflags {-std=c++17}
add_files -tb [file join $root hls hg_matmul.cpp] -cflags {-std=c++17}
}
add_files -tb [file join $root hls hg_matmul_tb.cpp] -cflags {-std=c++17}
open_solution -reset solution -flow_target vivado
set_part xc7z035fbg676-2
create_clock -period 10
csim_design
csynth_design
cosim_design -rtl verilog
exit
