# Clean, reproducible PS7 + gemm_axi_wrapper SoC build (BD -> Synth -> Impl -> XSA)
# Default target part: ALINX AX7Z035B V2.0 (XC7Z035-2FFG676I -> xc7z035ffg676-2; override via -tclargs <part>).
set root [file dirname [file normalize [info script]]]
set part "xc7z035ffg676-2"
if {$argc > 0} { set part [lindex $argv 0] }

set proj_dir [file join $root build gemm_soc]
create_project -force gemm_soc $proj_dir -part $part

add_files [list [file join $root rtl gemm_tiled_wide.v] [file join $root rtl gemm_axi_wrapper.v]]
update_compile_order -fileset sources_1

create_bd_design "gemm_soc"

# External PS7 DDR & FIXED_IO
set DDR_0      [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR_0]
set FIXED_IO_0 [create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO_0]

# Zynq PS7 (AX7Z035B manual parameters: 33.333333 MHz ref, MT41J256M16 RE-125 32b 533.333 MHz, 100 MHz FCLK0)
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
] $ps7

set rst_ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_100M]
set gemm_0  [create_bd_cell -type module -reference gemm_axi_wrapper gemm_0]

set ps7_periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps7_axi_periph]
set_property CONFIG.NUM_MI {1} $ps7_periph

set axi_mem [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem_intercon]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $axi_mem

# Interface connections
connect_bd_intf_net [get_bd_intf_ports DDR_0]      [get_bd_intf_pins ps7/DDR]
connect_bd_intf_net [get_bd_intf_ports FIXED_IO_0] [get_bd_intf_pins ps7/FIXED_IO]
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0]         [get_bd_intf_pins ps7_axi_periph/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ps7_axi_periph/M00_AXI] [get_bd_intf_pins gemm_0/S_AXI_CTRL]
connect_bd_intf_net [get_bd_intf_pins gemm_0/M_AXI_MEM]      [get_bd_intf_pins axi_mem_intercon/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]

# Clock & Reset connections (all PL on PS FCLK_CLK0 100 MHz)
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] \
 [get_bd_pins ps7/M_AXI_GP0_ACLK] \
 [get_bd_pins ps7/S_AXI_HP0_ACLK] \
 [get_bd_pins rst_ps7_100M/slowest_sync_clk] \
 [get_bd_pins ps7_axi_periph/ACLK] \
 [get_bd_pins ps7_axi_periph/S00_ACLK] \
 [get_bd_pins ps7_axi_periph/M00_ACLK] \
 [get_bd_pins axi_mem_intercon/ACLK] \
 [get_bd_pins axi_mem_intercon/S00_ACLK] \
 [get_bd_pins axi_mem_intercon/M00_ACLK] \
 [get_bd_pins gemm_0/aclk]

connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins rst_ps7_100M/ext_reset_in]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] \
 [get_bd_pins ps7_axi_periph/ARESETN] \
 [get_bd_pins ps7_axi_periph/S00_ARESETN] \
 [get_bd_pins ps7_axi_periph/M00_ARESETN] \
 [get_bd_pins axi_mem_intercon/ARESETN] \
 [get_bd_pins axi_mem_intercon/S00_ARESETN] \
 [get_bd_pins axi_mem_intercon/M00_ARESETN] \
 [get_bd_pins gemm_0/aresetn]

# Address map: CTRL @ 0x43C00000 (64KB), DDR @ 0x00000000 (1GB)
assign_bd_address -offset 0x43C00000 -range 0x00010000 -target_address_space [get_bd_addr_spaces ps7/Data] [get_bd_addr_segs gemm_0/S_AXI_CTRL/reg0] -force
assign_bd_address -offset 0x00000000 -range 0x40000000 -target_address_space [get_bd_addr_spaces gemm_0/M_AXI_MEM] [get_bd_addr_segs ps7/S_AXI_HP0/HP0_DDR_LOWOCM] -force

validate_bd_design
save_bd_design

# Generate HDL wrapper & set top
set bd_file [get_files gemm_soc.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $proj_dir gemm_soc.gen sources_1 bd gemm_soc hdl gemm_soc_wrapper.v]
set_property top gemm_soc_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Full Synthesis & Implementation (Place & Route)
launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "gemm_soc synth_1 failed" }

launch_runs impl_1 -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "gemm_soc impl_1 failed" }

open_run impl_1
report_utilization -file [file join $proj_dir gemm_soc_routed_util.rpt]
report_timing_summary -file [file join $proj_dir gemm_soc_routed_timing.rpt]
report_power -file [file join $proj_dir gemm_soc_routed_power.rpt]
write_hw_platform -fixed -force -file [file join $proj_dir gemm_soc.xsa]

puts "GEMM_SOC_IMPL_DONE"
close_project
