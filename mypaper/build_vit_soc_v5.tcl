# B6. 100 MHz PS FCLK + MMCM for an exact 175 MHz first attempt.
# Use a short working path on Windows. Optional -tclargs 150 for reruns.
set root [file dirname [file normalize [info script]]]
set max_tm 64
set max_tk 32
set max_tn 128
set p_par 128
set part xc7z035ffg676-2
set choices {175 150}
if {$argc} {
 if {$argv ni {150 175}} {error "Expected 175 or 150 MHz"}
 set choices $argv
}
set_param general.maxThreads 8
foreach freq_mhz $choices {
set ps_freq [expr {$freq_mhz==175 ? 100 : 150}]
set proj_dir [file join $root build soc5_$freq_mhz]
set export_dir [file join $root build vit_soc_v5]
file mkdir $export_dir
create_project -force vit_soc_v5 $proj_dir -part $part

add_files [list \
 [file join $root rtl gemm_tiled_dual.v] \
 [file join $root rtl sfu_gelu.v] \
 [file join $root rtl b6_burst.v] [file join $root rtl sfu_softmax_par8.v] [file join $root rtl sfu_layernorm_vec4.v] \
 [file join $root rtl gemm_sfu_burst_wrapper_v2.v] \
 [file join $root rtl sfu_axi_burst_wrapper_v2.v] \
]
update_compile_order -fileset sources_1

create_bd_design "vit_soc_v5"

set DDR_0      [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR_0]
set FIXED_IO_0 [create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO_0]
set fan_pwm_n  [create_bd_port -dir O -from 0 -to 0 fan_pwm_n]
set fan_const  [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 fan_const_0]
set_property -dict [list CONFIG.CONST_WIDTH {1} CONFIG.CONST_VAL {0}] $fan_const
connect_bd_net [get_bd_pins fan_const_0/dout] $fan_pwm_n

set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
set_property -dict [list \
 CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} \
 CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $ps_freq \
 CONFIG.PCW_EN_CLK0_PORT {1} \
 CONFIG.PCW_FPGA_FCLK0_ENABLE {1} \
 CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {32 Bit} \
 CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {533.333333} \
 CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41J256M16 RE-125} \
 CONFIG.PCW_UART1_PERIPHERAL_ENABLE {1} \
 CONFIG.PCW_UART1_UART1_IO {MIO 14 .. 15} \
 CONFIG.PCW_USE_M_AXI_GP0 {1} \
 CONFIG.PCW_USE_S_AXI_HP0 {1} \
 CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
 CONFIG.PCW_USE_S_AXI_HP1 {1} \
 CONFIG.PCW_USE_S_AXI_HP2 {1} \
 CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64} \
 CONFIG.PCW_S_AXI_HP2_DATA_WIDTH {64} \
] $ps7

set rst_ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_clk]

set gemm_0 [create_bd_cell -type module -reference gemm_sfu_burst_wrapper_v2 gemm_0]
set_property -dict [list \
 CONFIG.MAX_TM $max_tm \
 CONFIG.MAX_TK $max_tk \
 CONFIG.MAX_TN $max_tn \
 CONFIG.P $p_par \
 CONFIG.BEAT_BYTES {8} \
 CONFIG.MAX_SFU_LEN {256} \
 CONFIG.MAX_OUTST_RD {8} \
] $gemm_0

set sfu_0 [create_bd_cell -type module -reference sfu_axi_burst_wrapper_v2 sfu_0]
set_property -dict [list CONFIG.MAX_LEN {256}] $sfu_0

set ps7_periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps7_axi_periph]
set_property CONFIG.NUM_MI {2} $ps7_periph

set axi_mem0 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem_intercon_0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $axi_mem0

set axi_mem1 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem_intercon_1]
set axi_mem2 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem_intercon_2]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $axi_mem1
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $axi_mem2

connect_bd_intf_net [get_bd_intf_ports DDR_0]      [get_bd_intf_pins ps7/DDR]
connect_bd_intf_net [get_bd_intf_ports FIXED_IO_0] [get_bd_intf_pins ps7/FIXED_IO]
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0]         [get_bd_intf_pins ps7_axi_periph/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M00_AXI] [get_bd_intf_pins gemm_0/S_AXI_CTRL]
connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M01_AXI] [get_bd_intf_pins sfu_0/S_AXI_CTRL]
connect_bd_intf_net [get_bd_intf_pins gemm_0/M_AXI_MEM]       [get_bd_intf_pins axi_mem_intercon_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon_0/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]
connect_bd_intf_net [get_bd_intf_pins sfu_0/M_AXI_MEM]        [get_bd_intf_pins axi_mem_intercon_1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins gemm_0/M_AXI_B]        [get_bd_intf_pins axi_mem_intercon_2/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon_1/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP1]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon_2/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP2]

set fabric_clk [get_bd_pins ps7/FCLK_CLK0]
if {$freq_mhz==175} {
 set mmcm [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 fabric_mmcm]
 set_property -dict [list CONFIG.PRIM_SOURCE {No_buffer} CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {175.000} CONFIG.USE_RESET {false}] $mmcm
 connect_bd_net $fabric_clk [get_bd_pins fabric_mmcm/clk_in1]
 connect_bd_net [get_bd_pins fabric_mmcm/locked] [get_bd_pins rst_ps7_clk/dcm_locked]
 set fabric_clk [get_bd_pins fabric_mmcm/clk_out1]
}
connect_bd_net $fabric_clk \
 [get_bd_pins ps7/M_AXI_GP0_ACLK] \
 [get_bd_pins ps7/S_AXI_HP0_ACLK] \
 [get_bd_pins ps7/S_AXI_HP1_ACLK] \
 [get_bd_pins ps7/S_AXI_HP2_ACLK] \
 [get_bd_pins rst_ps7_clk/slowest_sync_clk] \
 [get_bd_pins ps7_axi_periph/ACLK] \
 [get_bd_pins ps7_axi_periph/S00_ACLK] \
 [get_bd_pins ps7_axi_periph/M00_ACLK] \
 [get_bd_pins ps7_axi_periph/M01_ACLK] \
 [get_bd_pins axi_mem_intercon_0/ACLK] \
 [get_bd_pins axi_mem_intercon_0/S00_ACLK] \
 [get_bd_pins axi_mem_intercon_0/M00_ACLK] \
 [get_bd_pins axi_mem_intercon_1/ACLK] \
 [get_bd_pins axi_mem_intercon_2/ACLK] \
 [get_bd_pins axi_mem_intercon_1/S00_ACLK] \
 [get_bd_pins axi_mem_intercon_2/S00_ACLK] \
 [get_bd_pins axi_mem_intercon_1/M00_ACLK] \
 [get_bd_pins axi_mem_intercon_2/M00_ACLK] \
 [get_bd_pins gemm_0/aclk] \
 [get_bd_pins sfu_0/aclk]

connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins rst_ps7_clk/ext_reset_in]
connect_bd_net [get_bd_pins rst_ps7_clk/peripheral_aresetn] \
 [get_bd_pins ps7_axi_periph/ARESETN] \
 [get_bd_pins ps7_axi_periph/S00_ARESETN] \
 [get_bd_pins ps7_axi_periph/M00_ARESETN] \
 [get_bd_pins ps7_axi_periph/M01_ARESETN] \
 [get_bd_pins axi_mem_intercon_0/ARESETN] \
 [get_bd_pins axi_mem_intercon_0/S00_ARESETN] \
 [get_bd_pins axi_mem_intercon_0/M00_ARESETN] \
 [get_bd_pins axi_mem_intercon_1/ARESETN] \
 [get_bd_pins axi_mem_intercon_2/ARESETN] \
 [get_bd_pins axi_mem_intercon_1/S00_ARESETN] \
 [get_bd_pins axi_mem_intercon_2/S00_ARESETN] \
 [get_bd_pins axi_mem_intercon_1/M00_ARESETN] \
 [get_bd_pins axi_mem_intercon_2/M00_ARESETN] \
 [get_bd_pins gemm_0/aresetn] \
 [get_bd_pins sfu_0/aresetn]

assign_bd_address -offset 0x43C00000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7/Data] [get_bd_addr_segs gemm_0/S_AXI_CTRL/reg0] -force
assign_bd_address -offset 0x43C10000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7/Data] [get_bd_addr_segs sfu_0/S_AXI_CTRL/reg0] -force
assign_bd_address -offset 0x00000000 -range 0x40000000 -target_address_space [get_bd_addr_spaces gemm_0/M_AXI_MEM] [get_bd_addr_segs ps7/S_AXI_HP0/HP0_DDR_LOWOCM] -force
assign_bd_address -offset 0x00000000 -range 0x40000000 -target_address_space [get_bd_addr_spaces sfu_0/M_AXI_MEM]  [get_bd_addr_segs ps7/S_AXI_HP1/HP1_DDR_LOWOCM] -force
assign_bd_address -offset 0x00000000 -range 0x40000000 -target_address_space [get_bd_addr_spaces gemm_0/M_AXI_B]  [get_bd_addr_segs ps7/S_AXI_HP2/HP2_DDR_LOWOCM] -force

validate_bd_design
save_bd_design

set bd_file [get_files vit_soc_v5.bd]
set_property synth_checkpoint_mode None $bd_file
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir vit_soc_v5.gen sources_1 bd vit_soc_v5 hdl vit_soc_v5_wrapper.v]
add_files -fileset constrs_1 -norecurse [file join $root constraints ax7z035b_vit_soc_v3.xdc]
set_property top vit_soc_v5_wrapper [current_fileset]
update_compile_order -fileset sources_1

set act_fclk0 [get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ $ps7]
puts "PS7_ACT_FCLK0_MHZ=$act_fclk0"

if {abs($act_fclk0-$ps_freq)>0.01} {error "Unexpected PS FCLK $act_fclk0"}
set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE Explore [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]

launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "vit_soc_v5 synth_1 failed" }

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "vit_soc_v5 impl_1 failed" }

open_run impl_1
report_utilization -file [file join $proj_dir vit_soc_v5_routed_util.rpt]
report_timing_summary -file [file join $proj_dir vit_soc_v5_routed_timing.rpt]
report_power -file [file join $proj_dir vit_soc_v5_routed_power.rpt]
report_route_status -file [file join $proj_dir vit_soc_v5_route.rpt]
set run [get_runs impl_1]
set good 1
foreach metric {STATS.WNS STATS.WHS} {
 set slack [get_property $metric $run]
 puts "B6_TIMING freq=$freq_mhz $metric=$slack"
 if {![string is double -strict $slack]} {error "Missing $metric"}
 if {$slack<0} {set good 0}
}
set fd [open [file join $proj_dir vit_soc_v5_routed_timing.rpt] r]
set summary [read $fd]
close $fd
if {![string match {*All user specified timing constraints are met.*} $summary]} {set good 0}
if {!$good} {
 foreach report [glob -directory $proj_dir *.rpt] {
  file copy -force $report [file join $root build ${freq_mhz}_[file tail $report]]
 }
 close_project
 if {$freq_mhz == [lindex $choices end]} {error "Timing failed at $freq_mhz MHz"}
 continue
}
file copy -force [file join $proj_dir vit_soc_v5.runs impl_1 vit_soc_v5_wrapper.bit] [file join $export_dir vit_soc_v5.bit]
write_hw_platform -fixed -include_bit -force -file [file join $export_dir vit_soc_v5.xsa]

set ps7_init_src [file join $proj_dir vit_soc_v5.gen sources_1 bd vit_soc_v5 ip vit_soc_v5_ps7_0 ps7_init.tcl]
if {![file exists $ps7_init_src]} { error "Missing generated ps7_init.tcl at $ps7_init_src" }
file copy -force $ps7_init_src [file join $export_dir ps7_init.tcl]

puts "VIT_SOC_V5_IMPL_DONE tm=$max_tm tk=$max_tk tn=$max_tn p=$p_par freq=$freq_mhz act_fclk0=$act_fclk0"
close_project
set f [open [file join $export_dir fabric_mhz.txt] w]
puts $f $freq_mhz
close $f
break
}
