# Phase B5: Unified PS7 + Multi-Outstanding Read / 64B Write Burst Fused GEMM/SFU (P=128, 64x32x128 @ 150 MHz)
#           + 64B Read/Write Burst Unified SFU (vit_soc_v4)
# Target part: ALINX AX7Z035B V2.0 (XC7Z035-2FFG676I -> xc7z035ffg676-2)
# Optional -tclargs <tm> <tk> <tn> <p> <freq_mhz> <part>
set root [file dirname [file normalize [info script]]]
set max_tm   64
set max_tk   32
set max_tn   128
set p_par    128
set freq_mhz 150
set part     "xc7z035ffg676-2"
if {$argc >= 4} {
 set max_tm [lindex $argv 0]
 set max_tk [lindex $argv 1]
 set max_tn [lindex $argv 2]
 set p_par  [lindex $argv 3]
}
if {$argc >= 5} { set freq_mhz [lindex $argv 4] }
if {$argc >= 6} { set part     [lindex $argv 5] }

set proj_dir [file join $root build vit_soc_v4]
create_project -force vit_soc_v4 $proj_dir -part $part

add_files [list \
 [file join $root rtl gemm_tiled_bram.v] \
 [file join $root rtl sfu_gelu.v] \
 [file join $root rtl sfu_unified.v] \
 [file join $root rtl gemm_sfu_burst_wrapper.v] \
 [file join $root rtl sfu_axi_burst_wrapper.v] \
]
update_compile_order -fileset sources_1

create_bd_design "vit_soc_v4"

set DDR_0      [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR_0]
set FIXED_IO_0 [create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO_0]
set fan_pwm_n  [create_bd_port -dir O -from 0 -to 0 fan_pwm_n]
set fan_const  [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 fan_const_0]
set_property -dict [list CONFIG.CONST_WIDTH {1} CONFIG.CONST_VAL {0}] $fan_const
connect_bd_net [get_bd_pins fan_const_0/dout] $fan_pwm_n

set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
set_property -dict [list \
 CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} \
 CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $freq_mhz \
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
 CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64} \
] $ps7

set rst_ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_clk]

set gemm_0 [create_bd_cell -type module -reference gemm_sfu_burst_wrapper gemm_0]
set_property -dict [list \
 CONFIG.MAX_TM $max_tm \
 CONFIG.MAX_TK $max_tk \
 CONFIG.MAX_TN $max_tn \
 CONFIG.P $p_par \
 CONFIG.BEAT_BYTES {8} \
 CONFIG.MAX_SFU_LEN {256} \
 CONFIG.MAX_OUTST_RD {8} \
] $gemm_0

set sfu_0 [create_bd_cell -type module -reference sfu_axi_burst_wrapper sfu_0]
set_property -dict [list CONFIG.MAX_LEN {256}] $sfu_0

set ps7_periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps7_axi_periph]
set_property CONFIG.NUM_MI {2} $ps7_periph

set axi_mem0 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem_intercon_0]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $axi_mem0

set axi_mem1 [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem_intercon_1]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $axi_mem1

connect_bd_intf_net [get_bd_intf_ports DDR_0]      [get_bd_intf_pins ps7/DDR]
connect_bd_intf_net [get_bd_intf_ports FIXED_IO_0] [get_bd_intf_pins ps7/FIXED_IO]
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0]         [get_bd_intf_pins ps7_axi_periph/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M00_AXI] [get_bd_intf_pins gemm_0/S_AXI_CTRL]
connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M01_AXI] [get_bd_intf_pins sfu_0/S_AXI_CTRL]
connect_bd_intf_net [get_bd_intf_pins gemm_0/M_AXI_MEM]       [get_bd_intf_pins axi_mem_intercon_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon_0/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]
connect_bd_intf_net [get_bd_intf_pins sfu_0/M_AXI_MEM]        [get_bd_intf_pins axi_mem_intercon_1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon_1/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP1]

connect_bd_net [get_bd_pins ps7/FCLK_CLK0] \
 [get_bd_pins ps7/M_AXI_GP0_ACLK] \
 [get_bd_pins ps7/S_AXI_HP0_ACLK] \
 [get_bd_pins ps7/S_AXI_HP1_ACLK] \
 [get_bd_pins rst_ps7_clk/slowest_sync_clk] \
 [get_bd_pins ps7_axi_periph/ACLK] \
 [get_bd_pins ps7_axi_periph/S00_ACLK] \
 [get_bd_pins ps7_axi_periph/M00_ACLK] \
 [get_bd_pins ps7_axi_periph/M01_ACLK] \
 [get_bd_pins axi_mem_intercon_0/ACLK] \
 [get_bd_pins axi_mem_intercon_0/S00_ACLK] \
 [get_bd_pins axi_mem_intercon_0/M00_ACLK] \
 [get_bd_pins axi_mem_intercon_1/ACLK] \
 [get_bd_pins axi_mem_intercon_1/S00_ACLK] \
 [get_bd_pins axi_mem_intercon_1/M00_ACLK] \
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
 [get_bd_pins axi_mem_intercon_1/S00_ARESETN] \
 [get_bd_pins axi_mem_intercon_1/M00_ARESETN] \
 [get_bd_pins gemm_0/aresetn] \
 [get_bd_pins sfu_0/aresetn]

assign_bd_address -offset 0x43C00000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7/Data] [get_bd_addr_segs gemm_0/S_AXI_CTRL/reg0] -force
assign_bd_address -offset 0x43C10000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7/Data] [get_bd_addr_segs sfu_0/S_AXI_CTRL/reg0] -force
assign_bd_address -offset 0x00000000 -range 0x40000000 -target_address_space [get_bd_addr_spaces gemm_0/M_AXI_MEM] [get_bd_addr_segs ps7/S_AXI_HP0/HP0_DDR_LOWOCM] -force
assign_bd_address -offset 0x00000000 -range 0x40000000 -target_address_space [get_bd_addr_spaces sfu_0/M_AXI_MEM]  [get_bd_addr_segs ps7/S_AXI_HP1/HP1_DDR_LOWOCM] -force

validate_bd_design
save_bd_design

set bd_file [get_files vit_soc_v4.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir vit_soc_v4.gen sources_1 bd vit_soc_v4 hdl vit_soc_v4_wrapper.v]
add_files -fileset constrs_1 -norecurse [file join $root constraints ax7z035b_vit_soc_v3.xdc]
set_property top vit_soc_v4_wrapper [current_fileset]
update_compile_order -fileset sources_1

set act_fclk0 [get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ $ps7]
puts "PS7_ACT_FCLK0_MHZ=$act_fclk0"

# Enable phys_opt_design for clean 150 MHz timing closure
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]

launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "vit_soc_v4 synth_1 failed" }

launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "vit_soc_v4 impl_1 failed" }

open_run impl_1
report_utilization -file [file join $proj_dir vit_soc_v4_routed_util.rpt]
report_timing_summary -file [file join $proj_dir vit_soc_v4_routed_timing.rpt]
report_power -file [file join $proj_dir vit_soc_v4_routed_power.rpt]
write_bitstream -force [file join $proj_dir vit_soc_v4.bit]
write_hw_platform -fixed -include_bit -force -file [file join $proj_dir vit_soc_v4.xsa]

set ps7_init_src [file join $proj_dir vit_soc_v4.gen sources_1 bd vit_soc_v4 ip vit_soc_v4_ps7_0 ps7_init.tcl]
if {![file exists $ps7_init_src]} { error "Missing generated ps7_init.tcl at $ps7_init_src" }
file copy -force $ps7_init_src [file join $proj_dir ps7_init.tcl]

puts "VIT_SOC_V4_IMPL_DONE tm=$max_tm tk=$max_tk tn=$max_tn p=$p_par freq=$freq_mhz act_fclk0=$act_fclk0"
close_project
