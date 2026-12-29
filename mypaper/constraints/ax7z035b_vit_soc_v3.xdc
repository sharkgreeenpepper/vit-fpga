# ALINX AX7Z035B V2.0 (XC7Z035-2FFG676I / xc7z035ffg676-2) board constraints
# Verified against ALINX course_s1_fpga/12_ddr3_pl_test/ddr3_test.xdc & AX7Z035B User Manual p.55-56
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

# Cooling fan control (active-LOW MOSFET gate -> constant 0 keeps fan ON)
set_property PACKAGE_PIN Y15 [get_ports fan_pwm_n]
set_property IOSTANDARD LVCMOS33 [get_ports fan_pwm_n]
