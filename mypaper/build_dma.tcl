set root [file dirname [file normalize [info script]]]
open_project [file join $root mypaper.xpr]
create_bd_design dma_system
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_EN_CLK0_PORT {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {33.333333} CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41J256M16 RE-125} CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {32 Bit} CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {533.333333}] [get_bd_cells ps7]
make_bd_intf_pins_external [get_bd_intf_pins ps7/DDR]
make_bd_intf_pins_external [get_bd_intf_pins ps7/FIXED_IO]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 dma
set_property -dict [list CONFIG.c_include_sg {0} CONFIG.c_sg_length_width {23} CONFIG.c_m_axis_mm2s_tdata_width {32} CONFIG.c_s_axis_s2mm_tdata_width {32}] [get_bd_cells dma]
create_bd_cell -type module -reference axis_loopback loopback
foreach {a b} {TDATA data TKEEP keep TLAST last TVALID valid TREADY ready} {
 connect_bd_net [get_bd_pins dma/m_axis_mm2s_[string tolower $a]] [get_bd_pins loopback/s_$b]
 connect_bd_net [get_bd_pins loopback/m_$b] [get_bd_pins dma/s_axis_s2mm_[string tolower $a]]
}
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Master {/ps7/M_AXI_GP0} Clk {Auto}} [get_bd_intf_pins dma/S_AXI_LITE]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Master {/dma/M_AXI_MM2S} Clk {Auto}} [get_bd_intf_pins ps7/S_AXI_HP0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Master {/dma/M_AXI_S2MM} Clk {Auto}} [get_bd_intf_pins ps7/S_AXI_HP0]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins loopback/clk]
set resets [get_bd_cells -filter {VLNV =~ *:proc_sys_reset:*}]
connect_bd_net [get_bd_pins [lindex $resets 0]/peripheral_aresetn] [get_bd_pins loopback/rstn]
assign_bd_address
validate_bd_design
save_bd_design
write_bd_tcl -force [file join $root dma_system_export.tcl]
generate_target all [get_files */dma_system.bd]
set wrapper [make_wrapper -files [get_files */dma_system.bd] -top]
add_files -norecurse $wrapper
set_property top dma_system_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
launch_runs synth_1 -jobs 2
wait_on_run synth_1
puts "SYNTH_STATUS=[get_property STATUS [get_runs synth_1]]"
close_project
