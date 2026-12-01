# Hypothetical synchronous module boundary budgets, not board timing.
create_clock -name axis_clk -period 10.000 [get_ports clk]
set_clock_uncertainty 0.200 [get_clocks axis_clk]
set data_inputs [get_ports {rstn s_data[*] s_keep[*] s_last s_valid m_ready}]
set_input_delay -clock axis_clk -max 2.000 $data_inputs
set_input_delay -clock axis_clk -min 0.500 $data_inputs
set_output_delay -clock axis_clk -max 2.000 [all_outputs]
set_output_delay -clock axis_clk -min 0.500 [all_outputs]
