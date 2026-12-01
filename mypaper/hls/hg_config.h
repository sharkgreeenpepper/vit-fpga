#pragma once
#include "../third_party/HG-PIPE/src/common.h"
#ifndef HG_M
#define HG_M 4
#endif
#ifndef HG_K
#define HG_K 8
#endif
#ifndef HG_N
#define HG_N 4
#endif
#ifndef HG_P
#define HG_P 2
#endif
static_assert(HG_K%HG_P==0 && HG_N%HG_P==0,"Tile must be divisible by parallelism");
using input_vec=hls::vector<ap_int<8>,HG_P>;
using weight_vec=hls::vector<ap_int<8>,HG_P*HG_P>;
using output_vec=hls::vector<ap_int<32>,HG_P>;
void hg_top(hls::stream<input_vec>&,hls::stream<weight_vec>&,hls::stream<output_vec>&);
