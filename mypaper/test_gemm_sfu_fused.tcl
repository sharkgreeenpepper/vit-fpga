# Phase B3: 0-LSB XSim verification for gemm_sfu_fused_wrapper (modes 0/1/2 + boundary regressions)
set root [file dirname [file normalize [info script]]]
set name gemm_sfu_fused_sim
set hex_dir [file join $root build $name hex]
file mkdir $hex_dir

# Deterministically generate independent golden Q7.8 / UQ0.15 hex vectors before simulation
set gen_py [file join $root .. vit_z7035 gen_fused_golden_hex.py]
set env(KMP_DUPLICATE_LIB_OK) "TRUE"
puts "Generating fused golden hex vectors into $hex_dir ..."
exec python $gen_py --out-dir $hex_dir

set hex_files [list \
 [file join $hex_dir fused_m1_64x64x192_gold.hex] \
 [file join $hex_dir fused_m1_197x64x197_gold.hex] \
 [file join $hex_dir fused_m2_70x32x197_gold.hex] \
 [file join $hex_dir fused_m2_197x64x197_gold.hex] \
]
foreach hf $hex_files {
 if {![file exists $hf] || [file size $hf] == 0} {
  error "Missing or empty golden hex vector: $hf"
 }
}

create_project -force $name [file join $root build $name] -part xc7z035ffg676-2

add_files [list \
 [file join $root rtl gemm_tiled_bram.v] \
 [file join $root rtl sfu_gelu.v] \
 [file join $root rtl sfu_unified.v] \
 [file join $root rtl gemm_sfu_fused_wrapper.v] \
]
add_files -fileset sim_1 [concat [list [file join $root sim tb_gemm_sfu_fused.sv]] $hex_files]
set_property top tb_gemm_sfu_fused [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]

launch_simulation
close_sim

set f [open [file join $root build $name $name.sim sim_1 behav xsim simulate.log]]
set log [read $f]
close $f
if {![string match {*FUSED_ALL_PASS*} $log] || [string match {*Fatal*} $log]} {
 error "tb_gemm_sfu_fused failed; inspect simulate.log"
}
foreach line [split $log "\n"] {
 if {[string match {*FUSED_*} $line]} { puts $line }
}
close_project
