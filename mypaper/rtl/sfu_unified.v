// Phase B3: Resource-Shared Unified 0-LSB Fixed-Point SFU (GELU + Softmax + LayerNorm)
// Drop-in port-compatible replacement for sfu_unit.v (MAX_LEN <= 256).
// Time-multiplexes strictly mutually exclusive Softmax and LayerNorm onto:
//   1) ONE shared x_buf (16b) + ONE shared aux_buf (19b: e_buf for SM, diff_buf for LN)
//   2) ONE shared 48-bit unsigned sequential restoring divider (all 4 divisions)
//   3) ONE shared pipelined signed 25x25 multiplier (all 5 multiplications)
//   4) Reuse of streaming sfu_gelu (0 DSP) for mode == 0
// Matches vit_z7035/sfu_fixed.py 0-LSB bit-for-bit across all 3 operations.
module sfu_unified #(
 parameter integer MAX_LEN = 256
)(
 input  wire               clk,
 input  wire               rstn,
 input  wire               start,
 input  wire [1:0]         mode,
 input  wire [15:0]        vec_len,
 input  wire [15:0]        num_rows,
 // LayerNorm parameter preload ports (written before start when mode == 2)
 input  wire               gamma_we,
 input  wire [7:0]         gamma_addr,
 input  wire signed [15:0] gamma_wdata,
 input  wire               beta_we,
 input  wire [7:0]         beta_addr,
 input  wire signed [15:0] beta_wdata,
 // Unified tensor element input stream
 input  wire               in_valid,
 input  wire signed [15:0] in_data,
 output wire               in_ready,
 // Unified tensor element output stream
 output wire               out_valid,
 output wire [15:0]        out_data,
 input  wire               out_ready,
 // Status & performance counters
 output reg                busy,
 output reg                done,
 output reg                error,
 output reg  [63:0]        cycles,
 output reg  [31:0]        elems_done
);
 // -------- Streaming GELU (mode == 0, 0 DSP) --------
 localparam [3:0]
  S_IDLE        = 4'd0,
  S_GELU        = 4'd1,
  S_LOAD        = 4'd2,
  S_SM_EXP0     = 4'd3,
  S_SM_EXP1     = 4'd4,
  S_DIV_RUN     = 4'd5,
  S_SM_OUT0     = 4'd6,
  S_SM_OUT1     = 4'd7,
  S_LN_VAR0     = 4'd8,
  S_LN_VAR1     = 4'd9,
  S_LN_ISQRT    = 4'd10,
  S_LN_OUT0     = 4'd11,
  S_LN_OUT1     = 4'd12,
  S_LN_OUT2     = 4'd13,
  S_LN_OUT3     = 4'd14,
  S_OUT_WAIT    = 4'd15;

 reg [3:0]  state;
 reg [1:0]  div_kind; // 0=LN_MEAN, 1=LN_VAR, 2=LN_RECIP, 3=SM_RECIP
 reg [1:0]  mode_r;
 reg [15:0] vec_len_r, num_rows_r, row_idx;
 reg [8:0]  idx;
 reg [31:0] total_elems, in_cnt, out_cnt;

 // GELU holding buffer
 reg  [15:0] ge_hold_data;
 reg         ge_hold_valid;
 wire        ge_out_valid;
 wire signed [15:0] ge_out_data;
 wire        ge_ce = (!ge_hold_valid || out_ready);

 sfu_gelu u_gelu (
  .clk(clk), .rstn(rstn), .ce(ge_ce),
  .in_valid((state == S_GELU) && (in_cnt < total_elems) && in_valid), .in_data(in_data),
  .out_valid(ge_out_valid), .out_data(ge_out_data)
 );

 // -------- Shared row buffers (1 copy for both Softmax & LayerNorm) --------
 (* ram_style = "distributed" *) reg signed [15:0] x_buf     [0:MAX_LEN-1];
 (* ram_style = "distributed" *) reg signed [18:0] aux_buf   [0:MAX_LEN-1];
 (* ram_style = "distributed" *) reg signed [15:0] gamma_mem [0:MAX_LEN-1];
 (* ram_style = "distributed" *) reg signed [15:0] beta_mem  [0:MAX_LEN-1];

 always @(posedge clk) begin
  if (gamma_we) gamma_mem[gamma_addr] <= gamma_wdata;
  if (beta_we)  beta_mem[beta_addr]   <= beta_wdata;
 end

 // -------- Shared arithmetic state --------
 reg signed [15:0] x_max;
 reg        [27:0] sum_e;
 reg        [15:0] inv_sum;

 reg signed [24:0] sum_x;
 reg               mean_sign;
 reg signed [22:0] mean_q12;
 reg        [47:0] sum_sq;
 reg        [23:0] inv_std_q14;
 reg signed [23:0] norm_q12_r;
 reg signed [15:0] gamma_r, beta_r;

 // ONE shared 48-bit unsigned sequential restoring divider
 reg [47:0] div_rem, div_num, div_den, div_quot;
 reg [5:0]  div_cnt;
 wire [47:0] div_rem_next = {div_rem[46:0], div_num[47]};
 wire        div_ge       = (div_rem_next >= div_den);

 // 48-bit -> 24-bit restoring integer square root (LayerNorm)
 reg [47:0] isqrt_in, isqrt_rem;
 reg [23:0] isqrt_root;
 reg [4:0]  isqrt_cnt;
 wire [47:0] isqrt_rem_cand = {isqrt_rem[45:0], isqrt_in[47:46]};
 wire [47:0] isqrt_trial    = {22'd0, isqrt_root, 2'b01};
 wire        isqrt_ge       = (isqrt_rem_cand >= isqrt_trial);

 // ONE shared pipelined signed 25x25 multiplier (replaces 5 separate multipliers)
 wire [24:0] abs_sum_x = sum_x[24] ? (~sum_x + 25'd1) : sum_x;
 wire signed [15:0] cur_x   = x_buf[idx[7:0]];
 wire signed [18:0] cur_aux = aux_buf[idx[7:0]];
 wire signed [16:0] ad_diff = $signed({x_max[15], x_max}) - $signed({cur_x[15], cur_x});
 wire [16:0]        ad_u    = ad_diff[16:0];

 wire signed [22:0] cur_x_q12  = $signed({{3{cur_x[15]}}, cur_x, 4'b0000});
 wire signed [22:0] diff_q12_w = cur_x_q12 - mean_q12;
 wire signed [22:0] dq10_raw   = diff_q12_w >>> 2;
 wire signed [18:0] dq10_clamped =
  (dq10_raw > 23'sd262143)  ? 19'sd262143 :
  (dq10_raw < -23'sd262144) ? -19'sd262144 : dq10_raw[18:0];

 reg signed [24:0] mul_a, mul_b;
 reg signed [24:0] mul_a_r, mul_b_r;
 reg               mul_phase;
 (* use_dsp = "yes" *) reg signed [49:0] mul_p;

 always @(*) begin
  mul_a = 25'sd0;
  mul_b = 25'sd0;
  case (state)
   S_SM_EXP0: begin mul_a = {8'd0, ad_u}; mul_b = 25'sd378193; end
   S_SM_OUT0: begin mul_a = {9'd0, cur_aux[15:0]}; mul_b = {9'd0, inv_sum}; end
   S_LN_VAR0: begin mul_a = {{6{dq10_clamped[18]}}, dq10_clamped}; mul_b = {{6{dq10_clamped[18]}}, dq10_clamped}; end
   S_LN_OUT0: begin mul_a = {{6{cur_aux[18]}}, cur_aux}; mul_b = {1'b0, inv_std_q14}; end
   S_LN_OUT2: begin mul_a = {norm_q12_r[23], norm_q12_r}; mul_b = {{9{gamma_r[15]}}, gamma_r}; end
   default:   begin mul_a = 25'sd0; mul_b = 25'sd0; end
  endcase
 end

 // 256-entry EXP2_NEG_LUT ROM (exact match to sfu_fixed.py)
 wire [17:0] z_val = mul_p[35:18];
 wire [9:0]  k_val = z_val[17:8];
 wire [7:0]  f_val = z_val[7:0];
 (* rom_style = "distributed" *) reg [15:0] lut_val;
 always @(*) begin
  lut_val = 16'd0;
  case (f_val)
    8'd  0: lut_val = 16'd65535;
    8'd  1: lut_val = 16'd65358;
    8'd  2: lut_val = 16'd65181;
    8'd  3: lut_val = 16'd65005;
    8'd  4: lut_val = 16'd64829;
    8'd  5: lut_val = 16'd64654;
    8'd  6: lut_val = 16'd64479;
    8'd  7: lut_val = 16'd64305;
    8'd  8: lut_val = 16'd64131;
    8'd  9: lut_val = 16'd63957;
    8'd 10: lut_val = 16'd63784;
    8'd 11: lut_val = 16'd63612;
    8'd 12: lut_val = 16'd63440;
    8'd 13: lut_val = 16'd63268;
    8'd 14: lut_val = 16'd63097;
    8'd 15: lut_val = 16'd62927;
    8'd 16: lut_val = 16'd62757;
    8'd 17: lut_val = 16'd62587;
    8'd 18: lut_val = 16'd62418;
    8'd 19: lut_val = 16'd62249;
    8'd 20: lut_val = 16'd62081;
    8'd 21: lut_val = 16'd61913;
    8'd 22: lut_val = 16'd61745;
    8'd 23: lut_val = 16'd61578;
    8'd 24: lut_val = 16'd61412;
    8'd 25: lut_val = 16'd61246;
    8'd 26: lut_val = 16'd61080;
    8'd 27: lut_val = 16'd60915;
    8'd 28: lut_val = 16'd60750;
    8'd 29: lut_val = 16'd60586;
    8'd 30: lut_val = 16'd60422;
    8'd 31: lut_val = 16'd60259;
    8'd 32: lut_val = 16'd60096;
    8'd 33: lut_val = 16'd59933;
    8'd 34: lut_val = 16'd59771;
    8'd 35: lut_val = 16'd59610;
    8'd 36: lut_val = 16'd59449;
    8'd 37: lut_val = 16'd59288;
    8'd 38: lut_val = 16'd59127;
    8'd 39: lut_val = 16'd58968;
    8'd 40: lut_val = 16'd58808;
    8'd 41: lut_val = 16'd58649;
    8'd 42: lut_val = 16'd58491;
    8'd 43: lut_val = 16'd58332;
    8'd 44: lut_val = 16'd58175;
    8'd 45: lut_val = 16'd58017;
    8'd 46: lut_val = 16'd57860;
    8'd 47: lut_val = 16'd57704;
    8'd 48: lut_val = 16'd57548;
    8'd 49: lut_val = 16'd57392;
    8'd 50: lut_val = 16'd57237;
    8'd 51: lut_val = 16'd57082;
    8'd 52: lut_val = 16'd56928;
    8'd 53: lut_val = 16'd56774;
    8'd 54: lut_val = 16'd56621;
    8'd 55: lut_val = 16'd56468;
    8'd 56: lut_val = 16'd56315;
    8'd 57: lut_val = 16'd56163;
    8'd 58: lut_val = 16'd56011;
    8'd 59: lut_val = 16'd55859;
    8'd 60: lut_val = 16'd55708;
    8'd 61: lut_val = 16'd55558;
    8'd 62: lut_val = 16'd55407;
    8'd 63: lut_val = 16'd55258;
    8'd 64: lut_val = 16'd55108;
    8'd 65: lut_val = 16'd54959;
    8'd 66: lut_val = 16'd54811;
    8'd 67: lut_val = 16'd54662;
    8'd 68: lut_val = 16'd54515;
    8'd 69: lut_val = 16'd54367;
    8'd 70: lut_val = 16'd54220;
    8'd 71: lut_val = 16'd54074;
    8'd 72: lut_val = 16'd53927;
    8'd 73: lut_val = 16'd53781;
    8'd 74: lut_val = 16'd53636;
    8'd 75: lut_val = 16'd53491;
    8'd 76: lut_val = 16'd53346;
    8'd 77: lut_val = 16'd53202;
    8'd 78: lut_val = 16'd53058;
    8'd 79: lut_val = 16'd52915;
    8'd 80: lut_val = 16'd52772;
    8'd 81: lut_val = 16'd52629;
    8'd 82: lut_val = 16'd52487;
    8'd 83: lut_val = 16'd52345;
    8'd 84: lut_val = 16'd52203;
    8'd 85: lut_val = 16'd52062;
    8'd 86: lut_val = 16'd51921;
    8'd 87: lut_val = 16'd51781;
    8'd 88: lut_val = 16'd51641;
    8'd 89: lut_val = 16'd51501;
    8'd 90: lut_val = 16'd51362;
    8'd 91: lut_val = 16'd51223;
    8'd 92: lut_val = 16'd51085;
    8'd 93: lut_val = 16'd50947;
    8'd 94: lut_val = 16'd50809;
    8'd 95: lut_val = 16'd50671;
    8'd 96: lut_val = 16'd50534;
    8'd 97: lut_val = 16'd50398;
    8'd 98: lut_val = 16'd50261;
    8'd 99: lut_val = 16'd50126;
    8'd100: lut_val = 16'd49990;
    8'd101: lut_val = 16'd49855;
    8'd102: lut_val = 16'd49720;
    8'd103: lut_val = 16'd49586;
    8'd104: lut_val = 16'd49452;
    8'd105: lut_val = 16'd49318;
    8'd106: lut_val = 16'd49184;
    8'd107: lut_val = 16'd49051;
    8'd108: lut_val = 16'd48919;
    8'd109: lut_val = 16'd48787;
    8'd110: lut_val = 16'd48655;
    8'd111: lut_val = 16'd48523;
    8'd112: lut_val = 16'd48392;
    8'd113: lut_val = 16'd48261;
    8'd114: lut_val = 16'd48131;
    8'd115: lut_val = 16'd48000;
    8'd116: lut_val = 16'd47871;
    8'd117: lut_val = 16'd47741;
    8'd118: lut_val = 16'd47612;
    8'd119: lut_val = 16'd47483;
    8'd120: lut_val = 16'd47355;
    8'd121: lut_val = 16'd47227;
    8'd122: lut_val = 16'd47099;
    8'd123: lut_val = 16'd46972;
    8'd124: lut_val = 16'd46845;
    8'd125: lut_val = 16'd46718;
    8'd126: lut_val = 16'd46592;
    8'd127: lut_val = 16'd46466;
    8'd128: lut_val = 16'd46340;
    8'd129: lut_val = 16'd46215;
    8'd130: lut_val = 16'd46090;
    8'd131: lut_val = 16'd45965;
    8'd132: lut_val = 16'd45841;
    8'd133: lut_val = 16'd45717;
    8'd134: lut_val = 16'd45593;
    8'd135: lut_val = 16'd45470;
    8'd136: lut_val = 16'd45347;
    8'd137: lut_val = 16'd45225;
    8'd138: lut_val = 16'd45102;
    8'd139: lut_val = 16'd44980;
    8'd140: lut_val = 16'd44859;
    8'd141: lut_val = 16'd44737;
    8'd142: lut_val = 16'd44617;
    8'd143: lut_val = 16'd44496;
    8'd144: lut_val = 16'd44376;
    8'd145: lut_val = 16'd44256;
    8'd146: lut_val = 16'd44136;
    8'd147: lut_val = 16'd44017;
    8'd148: lut_val = 16'd43898;
    8'd149: lut_val = 16'd43779;
    8'd150: lut_val = 16'd43660;
    8'd151: lut_val = 16'd43542;
    8'd152: lut_val = 16'd43425;
    8'd153: lut_val = 16'd43307;
    8'd154: lut_val = 16'd43190;
    8'd155: lut_val = 16'd43073;
    8'd156: lut_val = 16'd42957;
    8'd157: lut_val = 16'd42841;
    8'd158: lut_val = 16'd42725;
    8'd159: lut_val = 16'd42609;
    8'd160: lut_val = 16'd42494;
    8'd161: lut_val = 16'd42379;
    8'd162: lut_val = 16'd42265;
    8'd163: lut_val = 16'd42150;
    8'd164: lut_val = 16'd42036;
    8'd165: lut_val = 16'd41923;
    8'd166: lut_val = 16'd41809;
    8'd167: lut_val = 16'd41696;
    8'd168: lut_val = 16'd41584;
    8'd169: lut_val = 16'd41471;
    8'd170: lut_val = 16'd41359;
    8'd171: lut_val = 16'd41247;
    8'd172: lut_val = 16'd41136;
    8'd173: lut_val = 16'd41024;
    8'd174: lut_val = 16'd40914;
    8'd175: lut_val = 16'd40803;
    8'd176: lut_val = 16'd40693;
    8'd177: lut_val = 16'd40583;
    8'd178: lut_val = 16'd40473;
    8'd179: lut_val = 16'd40363;
    8'd180: lut_val = 16'd40254;
    8'd181: lut_val = 16'd40145;
    8'd182: lut_val = 16'd40037;
    8'd183: lut_val = 16'd39929;
    8'd184: lut_val = 16'd39821;
    8'd185: lut_val = 16'd39713;
    8'd186: lut_val = 16'd39606;
    8'd187: lut_val = 16'd39498;
    8'd188: lut_val = 16'd39392;
    8'd189: lut_val = 16'd39285;
    8'd190: lut_val = 16'd39179;
    8'd191: lut_val = 16'd39073;
    8'd192: lut_val = 16'd38967;
    8'd193: lut_val = 16'd38862;
    8'd194: lut_val = 16'd38757;
    8'd195: lut_val = 16'd38652;
    8'd196: lut_val = 16'd38548;
    8'd197: lut_val = 16'd38443;
    8'd198: lut_val = 16'd38339;
    8'd199: lut_val = 16'd38236;
    8'd200: lut_val = 16'd38132;
    8'd201: lut_val = 16'd38029;
    8'd202: lut_val = 16'd37926;
    8'd203: lut_val = 16'd37824;
    8'd204: lut_val = 16'd37722;
    8'd205: lut_val = 16'd37620;
    8'd206: lut_val = 16'd37518;
    8'd207: lut_val = 16'd37416;
    8'd208: lut_val = 16'd37315;
    8'd209: lut_val = 16'd37214;
    8'd210: lut_val = 16'd37114;
    8'd211: lut_val = 16'd37013;
    8'd212: lut_val = 16'd36913;
    8'd213: lut_val = 16'd36813;
    8'd214: lut_val = 16'd36714;
    8'd215: lut_val = 16'd36615;
    8'd216: lut_val = 16'd36516;
    8'd217: lut_val = 16'd36417;
    8'd218: lut_val = 16'd36318;
    8'd219: lut_val = 16'd36220;
    8'd220: lut_val = 16'd36122;
    8'd221: lut_val = 16'd36025;
    8'd222: lut_val = 16'd35927;
    8'd223: lut_val = 16'd35830;
    8'd224: lut_val = 16'd35733;
    8'd225: lut_val = 16'd35637;
    8'd226: lut_val = 16'd35540;
    8'd227: lut_val = 16'd35444;
    8'd228: lut_val = 16'd35348;
    8'd229: lut_val = 16'd35253;
    8'd230: lut_val = 16'd35157;
    8'd231: lut_val = 16'd35062;
    8'd232: lut_val = 16'd34968;
    8'd233: lut_val = 16'd34873;
    8'd234: lut_val = 16'd34779;
    8'd235: lut_val = 16'd34685;
    8'd236: lut_val = 16'd34591;
    8'd237: lut_val = 16'd34497;
    8'd238: lut_val = 16'd34404;
    8'd239: lut_val = 16'd34311;
    8'd240: lut_val = 16'd34218;
    8'd241: lut_val = 16'd34126;
    8'd242: lut_val = 16'd34033;
    8'd243: lut_val = 16'd33941;
    8'd244: lut_val = 16'd33850;
    8'd245: lut_val = 16'd33758;
    8'd246: lut_val = 16'd33667;
    8'd247: lut_val = 16'd33576;
    8'd248: lut_val = 16'd33485;
    8'd249: lut_val = 16'd33394;
    8'd250: lut_val = 16'd33304;
    8'd251: lut_val = 16'd33214;
    8'd252: lut_val = 16'd33124;
    8'd253: lut_val = 16'd33035;
    8'd254: lut_val = 16'd32945;
    8'd255: lut_val = 16'd32856;
  endcase
 end
 wire [15:0] ev_val = (k_val >= 10'd16) ? 16'd0 : (lut_val >> k_val[3:0]);

 // Rounding & saturation helpers
 wire [31:0] sm_round = (mul_p[31:0] + 32'd32768) >> 16;
 wire [15:0] sm_y_out = (sm_round > 32'd32768) ? 16'd32768 : sm_round[15:0];

 wire signed [43:0] norm_round = ($signed(mul_p[43:0]) + 44'sd2048) >>> 12;
 wire signed [23:0] norm_clamp =
  (norm_round > 44'sd8388607)  ? 24'sd8388607 :
  (norm_round < -44'sd8388608) ? -24'sd8388608 : norm_round[23:0];

 wire signed [39:0] aff_term  = ($signed(mul_p[39:0]) + 40'sd2048) >>> 12;
 wire signed [39:0] aff_round = aff_term + $signed({{24{beta_r[15]}}, beta_r});
 wire signed [15:0] aff_sat =
  (aff_round > 40'sd32767)  ? 16'sd32767 :
  (aff_round < -40'sd32768) ? -16'sd32768 : aff_round[15:0];

 reg        row_out_valid;
 reg [15:0] row_out_data;

 assign in_ready  = (state == S_GELU) ? ((in_cnt < total_elems) && ge_ce) : (state == S_LOAD);
 assign out_valid = (state == S_GELU) ? ge_hold_valid : row_out_valid;
 assign out_data  = (state == S_GELU) ? ge_hold_data  : row_out_data;

 always @(posedge clk) begin
  if (!rstn) begin
   state         <= S_IDLE;
   div_kind      <= 2'd0;
   mode_r        <= 2'd0;
   vec_len_r     <= 16'd0;
   num_rows_r    <= 16'd0;
   row_idx       <= 16'd0;
   idx           <= 9'd0;
   total_elems   <= 32'd0;
   in_cnt        <= 32'd0;
   out_cnt       <= 32'd0;
   ge_hold_valid <= 1'b0;
   ge_hold_data  <= 16'd0;
   x_max         <= -16'sd32768;
   sum_e         <= 28'd0;
   inv_sum       <= 16'd0;
   sum_x         <= 25'sd0;
   mean_sign     <= 1'b0;
   mean_q12      <= 23'sd0;
   sum_sq        <= 48'd0;
   inv_std_q14   <= 24'd0;
   norm_q12_r    <= 24'sd0;
   gamma_r       <= 16'sd0;
   beta_r        <= 16'sd0;
   div_rem       <= 48'd0;
   div_num       <= 48'd0;
   div_den       <= 48'd1;
   div_quot      <= 48'd0;
   div_cnt       <= 6'd0;
   isqrt_in      <= 48'd0;
   isqrt_rem     <= 48'd0;
   isqrt_root    <= 24'd0;
   isqrt_cnt     <= 5'd0;
   mul_a_r       <= 25'sd0;
   mul_b_r       <= 25'sd0;
   mul_phase     <= 1'b0;
   mul_p         <= 50'sd0;
   row_out_valid <= 1'b0;
   row_out_data  <= 16'd0;
   busy          <= 1'b0;
   done          <= 1'b0;
   error         <= 1'b0;
   cycles        <= 64'd0;
   elems_done    <= 32'd0;
  end else begin
   done    <= 1'b0;
   mul_a_r <= mul_a;
   mul_b_r <= mul_b;
   mul_p   <= mul_a_r * mul_b_r;
   if (busy) cycles <= cycles + 64'd1;

   case (state)
    S_IDLE: begin
     ge_hold_valid <= 1'b0;
     row_out_valid <= 1'b0;
     if (start) begin
      error <= 1'b0;
      if (vec_len == 16'd0 || num_rows == 16'd0 || mode > 2'd2 ||
          ((mode != 2'd0) && (vec_len > MAX_LEN[15:0]))) begin
       error <= 1'b1;
       done  <= 1'b1;
      end else begin
       mode_r      <= mode;
       vec_len_r   <= vec_len;
       num_rows_r  <= num_rows;
       row_idx     <= 16'd0;
       idx         <= 9'd0;
       total_elems <= {16'd0, vec_len} * {16'd0, num_rows};
       in_cnt      <= 32'd0;
       out_cnt     <= 32'd0;
       cycles      <= 64'd0;
       elems_done  <= 32'd0;
       x_max       <= -16'sd32768;
       sum_e       <= 28'd0;
       sum_x       <= 25'sd0;
       mul_phase   <= 1'b0;
       busy        <= 1'b1;
       state       <= (mode == 2'd0) ? S_GELU : S_LOAD;
      end
     end
    end

    S_GELU: begin
     if (in_valid && in_ready) in_cnt <= in_cnt + 32'd1;
     if (ge_ce) begin
      ge_hold_valid <= ge_out_valid;
      ge_hold_data  <= ge_out_data[15:0];
     end
     if (ge_hold_valid && out_ready) begin
      out_cnt    <= out_cnt + 32'd1;
      elems_done <= elems_done + 32'd1;
      if (out_cnt + 32'd1 == total_elems) begin
       ge_hold_valid <= 1'b0;
       busy          <= 1'b0;
       done          <= 1'b1;
       state         <= S_IDLE;
      end
     end
    end

    S_LOAD: begin
     if (in_valid) begin
      x_buf[idx[7:0]] <= in_data;
      if (mode_r == 2'd1) begin
       if (idx == 9'd0 || $signed(in_data) > $signed(x_max)) x_max <= in_data;
      end else begin
       sum_x <= sum_x + {{9{in_data[15]}}, in_data};
      end
      if (idx + 9'd1 == vec_len_r[8:0]) begin
       idx <= 9'd0;
       if (mode_r == 2'd1) begin
        state <= S_SM_EXP0;
       end else begin
        div_cnt  <= 6'd0;
        div_kind <= 2'd0; // LN_MEAN_DIV
        state    <= S_DIV_RUN;
       end
      end else begin
       idx <= idx + 9'd1;
      end
     end
    end

    S_SM_EXP0: begin
     if (!mul_phase) begin
      mul_phase <= 1'b1;
     end else begin
      mul_phase <= 1'b0;
      state     <= S_SM_EXP1;
     end
    end

    S_SM_EXP1: begin
     aux_buf[idx[7:0]] <= {3'd0, ev_val};
     sum_e             <= sum_e + {12'd0, ev_val};
     if (idx + 9'd1 == vec_len_r[8:0]) begin
      div_cnt  <= 6'd0;
      div_kind <= 2'd3; // SM_RECIP
      state    <= S_DIV_RUN;
     end else begin
      idx   <= idx + 9'd1;
      state <= S_SM_EXP0;
     end
    end

    // Shared 48-bit unsigned sequential restoring divider
    S_DIV_RUN: begin
     if (div_cnt == 6'd0) begin
      div_rem  <= 48'd0;
      div_quot <= 48'd0;
      case (div_kind)
       2'd0: begin // LN_MEAN_DIV: (|sum_x| << 4) / D
        mean_sign <= sum_x[24];
        div_num   <= {abs_sum_x, 23'd0};
        div_den   <= {32'd0, vec_len_r};
        div_cnt   <= 6'd29;
       end
       2'd1: begin // LN_VAR_DIV: sum_sq / D
        div_num   <= sum_sq;
        div_den   <= {32'd0, vec_len_r};
        div_cnt   <= 6'd48;
       end
       2'd2: begin // LN_RECIP: (1 << 28) / std_q14
        div_num   <= 48'h8000_0000_0000;
        div_den   <= {24'd0, isqrt_root};
        div_cnt   <= 6'd29;
       end
       default: begin // SM_RECIP: (1 << 31) / sum_e
        div_num   <= 48'h8000_0000_0000;
        div_den   <= {20'd0, sum_e};
        div_cnt   <= 6'd32;
       end
      endcase
     end else begin
      div_rem  <= div_ge ? (div_rem_next - div_den) : div_rem_next;
      div_quot <= {div_quot[46:0], div_ge};
      div_num  <= {div_num[46:0], 1'b0};
      if (div_cnt == 6'd1) begin
       div_cnt <= 6'd0;
       case (div_kind)
        2'd0: begin
         mean_q12 <= mean_sign ?
          (-$signed({2'b00, div_quot[19:0], div_ge})) :
           $signed({2'b00, div_quot[19:0], div_ge});
         idx    <= 9'd0;
         sum_sq <= 48'd0;
         state  <= S_LN_VAR0;
        end
        2'd1: begin
         isqrt_in   <= {div_quot[38:0], div_ge, 8'd0} + 48'd256;
         isqrt_rem  <= 48'd0;
         isqrt_root <= 24'd0;
         isqrt_cnt  <= 5'd24;
         state      <= S_LN_ISQRT;
        end
        2'd2: begin
         inv_std_q14 <= (|{div_quot[46:23]} || ({div_quot[22:0], div_ge} > 24'hFFFFFF)) ?
          24'hFFFFFF : {div_quot[22:0], div_ge};
         idx   <= 9'd0;
         state <= S_LN_OUT0;
        end
        default: begin
         inv_sum <= {div_quot[14:0], div_ge};
         idx     <= 9'd0;
         state   <= S_SM_OUT0;
        end
       endcase
      end else begin
       div_cnt <= div_cnt - 6'd1;
      end
     end
    end

    S_SM_OUT0: begin
     if (!mul_phase) begin
      mul_phase <= 1'b1;
     end else begin
      mul_phase <= 1'b0;
      state     <= S_SM_OUT1;
     end
    end

    S_SM_OUT1: begin
     row_out_data  <= sm_y_out;
     row_out_valid <= 1'b1;
     state         <= S_OUT_WAIT;
    end

    S_LN_VAR0: begin
     if (!mul_phase) begin
      aux_buf[idx[7:0]] <= dq10_clamped;
      mul_phase         <= 1'b1;
     end else begin
      mul_phase <= 1'b0;
      state     <= S_LN_VAR1;
     end
    end

    S_LN_VAR1: begin
     sum_sq <= sum_sq + {10'd0, mul_p[37:0]};
     if (idx + 9'd1 == vec_len_r[8:0]) begin
      div_cnt  <= 6'd0;
      div_kind <= 2'd1; // LN_VAR_DIV
      state    <= S_DIV_RUN;
     end else begin
      idx   <= idx + 9'd1;
      state <= S_LN_VAR0;
     end
    end

    S_LN_ISQRT: begin
     isqrt_rem  <= isqrt_ge ? (isqrt_rem_cand - isqrt_trial) : isqrt_rem_cand;
     isqrt_root <= {isqrt_root[22:0], isqrt_ge};
     isqrt_in   <= {isqrt_in[45:0], 2'b00};
     if (isqrt_cnt == 5'd1) begin
      isqrt_cnt <= 5'd0;
      div_cnt   <= 6'd0;
      div_kind  <= 2'd2; // LN_RECIP
      state     <= S_DIV_RUN;
     end else begin
      isqrt_cnt <= isqrt_cnt - 5'd1;
     end
    end

    S_LN_OUT0: begin
     if (!mul_phase) begin
      gamma_r   <= gamma_mem[idx[7:0]];
      beta_r    <= beta_mem[idx[7:0]];
      mul_phase <= 1'b1;
     end else begin
      mul_phase <= 1'b0;
      state     <= S_LN_OUT1;
     end
    end

    S_LN_OUT1: begin
     norm_q12_r <= norm_clamp;
     state      <= S_LN_OUT2;
    end

    S_LN_OUT2: begin
     if (!mul_phase) begin
      mul_phase <= 1'b1;
     end else begin
      mul_phase <= 1'b0;
      state     <= S_LN_OUT3;
     end
    end

    S_LN_OUT3: begin
     row_out_data  <= aff_sat;
     row_out_valid <= 1'b1;
     state         <= S_OUT_WAIT;
    end

    S_OUT_WAIT: begin
     if (out_ready) begin
      row_out_valid <= 1'b0;
      elems_done    <= elems_done + 32'd1;
      if (idx + 9'd1 == vec_len_r[8:0]) begin
       if (row_idx + 16'd1 == num_rows_r) begin
        busy  <= 1'b0;
        done  <= 1'b1;
        state <= S_IDLE;
       end else begin
        row_idx <= row_idx + 16'd1;
        idx     <= 9'd0;
        x_max   <= -16'sd32768;
        sum_e   <= 28'd0;
        sum_x   <= 25'sd0;
        state   <= S_LOAD;
       end
      end else begin
       idx   <= idx + 9'd1;
       state <= (mode_r == 2'd1) ? S_SM_OUT0 : S_LN_OUT0;
      end
     end
    end

    default: state <= S_IDLE;
   endcase
  end
 end
endmodule
