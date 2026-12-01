set root [file dirname [file normalize [info script]]]
open_project [file join $root mypaper.xpr]
add_files -norecurse [file join $root rtl axis_stream_buffer.v]
update_compile_order -fileset sources_1
open_bd_design [get_files */dma_system.bd]
foreach pin [get_bd_pins loopback/*] {
 if {[get_property NAME $pin] ni {clk rstn}} {
  foreach net [get_bd_nets -quiet -of_objects $pin] {delete_bd_objs $net}
 }
}
delete_bd_objs [get_bd_cells loopback]
create_bd_cell -type module -reference axis_stream_buffer loopback
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins loopback/clk]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] [get_bd_pins loopback/rstn]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins loopback/S_AXIS]
connect_bd_intf_net [get_bd_intf_pins loopback/M_AXIS] [get_bd_intf_pins dma/S_AXIS_S2MM]
delete_bd_objs [get_bd_cells axi_mem_intercon_1]
foreach net [get_bd_intf_nets -quiet -of_objects [get_bd_intf_pins dma/M_AXI_S2MM]] {delete_bd_objs $net}
set_property CONFIG.NUM_SI 2 [get_bd_cells axi_mem_intercon]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM] [get_bd_intf_pins axi_mem_intercon/S01_AXI]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins axi_mem_intercon/S01_ACLK]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] [get_bd_pins axi_mem_intercon/S01_ARESETN]
assign_bd_address
validate_bd_design
save_bd_design
write_bd_tcl -force [file join $root dma_system_export.tcl]
generate_target all [get_files */dma_system.bd]
reset_run synth_1
launch_runs synth_1 -jobs 2
wait_on_run synth_1
set status [get_property STATUS [get_runs synth_1]]
puts "SYNTH_STATUS=$status"
if {![string match {*Complete*} $status]} {error "Synthesis did not complete"}
close_project
