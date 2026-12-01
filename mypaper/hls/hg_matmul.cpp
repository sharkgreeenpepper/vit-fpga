// Adapter to unmodified HG-PIPE Matmul (MIT, Copyright 2024 hguq).
// See third_party/HG-PIPE/LICENSE. This is a reduced operator baseline.
#include "../third_party/HG-PIPE/src/matmul.h"
#include "hg_config.h"
void hg_top(hls::stream<input_vec>& a,
            hls::stream<weight_vec>& b,
            hls::stream<output_vec>& c){
#pragma HLS interface ap_fifo port=a
#pragma HLS interface ap_fifo port=b
#pragma HLS interface ap_fifo port=c
 Matmul<ap_int<8>,ap_int<8>,ap_int<32>,ap_int<32>,HG_M,1,HG_K,HG_P,HG_P,HG_N,HG_P,HG_P,4,4,4,4,BRAM_STYLE,true> kernel;
 kernel.do_matmul(a,b,c,false);
}
