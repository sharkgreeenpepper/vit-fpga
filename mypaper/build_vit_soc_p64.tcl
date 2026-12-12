# Unified PS7 + GEMM (P=64) + SFU (GELU/Softmax/LayerNorm) ViT SoC build (BD -> Synth -> Impl -> XSA)
# Default target part: ALINX AX7Z035B V2.0 (XC7Z035-2FFG676I -> xc7z035ffg676-2; override via -tclargs <part>).
set root [file dirname [file normalize [info script]]]
set part "xc7z035ffg676-2"
if {$argc > 0} { set part [lindex $argv 0] }

set proj_dir [file join $root build vit_soc_p64]
create_project -force vit_soc_p64 $proj_dir -part $part

add_files [list \
 [file join $root rtl gemm_tiled_wide.v] \
 [file join $root rtl gemm_axi_wrapper.v] \
 [file join $root rtl sfu_gelu.v] \
 [file join $root rtl sfu_softmax.v] \
 [file join $root rtl sfu_layernorm.v] \
 [file join $root rtl sfu_unit.v] \
 [file join $root rtl sfu_axi_wrapper.v] \
]
update_compile_order -fileset sources_1

create_bd_design "vit_soc_p64"

set DDR_0      [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR_0]
set FIXED_IO_0 [create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO_0]

set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7]
set_property -dict [list \
 CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} \
 CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
 CONFIG.PCW_EN_CLK0_PORT {1} \
 CONFIG.PCW_FPGA_FCLK0_ENABLE {1} \
 CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {32 Bit} \
 CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {533.333333} \
 CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41J256M16 RE-125} \
 CONFIG.PCW_USE_M_AXI_GP0 {1} \
 CONFIG.PCW_USE_S_AXI_HP0 {1} \
 CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
 CONFIG.PCW_USE_S_AXI_HP1 {1} \
 CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64} \
] $ps7

set rst_ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_100M]

set gemm_0 [create_bd_cell -type module -reference gemm_axi_wrapper gemm_0]
set_property -dict [list \
 CONFIG.MAX_TM {32} \
 CONFIG.MAX_TK {32} \
 CONFIG.MAX_TN {64} \
 CONFIG.P {64} \
 CONFIG.BEAT_BYTES {8} \
] $gemm_0

set sfu_0 [create_bd_cell -type module -reference sfu_axi_wrapper sfu_0]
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
 [get_bd_pins rst_ps7_100M/slowest_sync_clk] \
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

connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins rst_ps7_100M/ext_reset_in]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] \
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

set bd_file [get_files vit_soc_p64.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir vit_soc_p64.gen sources_1 bd vit_soc_p64 hdl vit_soc_p64_wrapper.v]
set_property top vit_soc_p64_wrapper [current_fileset]
update_compile_order -fileset sources_1

launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "vit_soc_p64 synth_1 failed" }

launch_runs impl_1 -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "vit_soc_p64 impl_1 failed" }

open_run impl_1
report_utilization -file [file join $proj_dir vit_soc_p64_routed_util.rpt]
report_timing_summary -file [file join $proj_dir vit_soc_p64_routed_timing.rpt]
report_power -file [file join $proj_dir vit_soc_p64_routed_power.rpt]
write_hw_platform -fixed -force -file [file join $proj_dir vit_soc_p64.xsa]

puts "VIT_SOC_P64_IMPL_DONE"
close_project
