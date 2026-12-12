// Synthesizable Pure Verilog-2001 Fixed-Point Row Softmax (Q7.8 -> UQ0.15)
// Matches vit_z7035/sfu_fixed.py::sfu_softmax_row_q78_to_uq015 0-LSB bit-for-bit:
// - Range reduction: z = (ad * 378193) >> 18, k = z >> 8, f = z & 0xFF
// - Exact 256-entry EXP2_NEG_LUT ROM (UQ0.16)
// - 32-cycle sequential restoring unsigned divider for inv_sum = (1 << 31) / sum_e
// - Supports arbitrary row lengths 1 <= vec_len <= MAX_LEN (including prime 197)
module sfu_softmax #(
 parameter integer MAX_LEN = 256
)(
 input  wire               clk,
 input  wire               rstn,
 input  wire               start,
 input  wire [15:0]        vec_len,
 input  wire               in_valid,
 input  wire signed [15:0] in_data,
 output wire               in_ready,
 output reg                out_valid,
 output reg  [15:0]        out_data,
 input  wire               out_ready,
 output reg                done
);
 localparam [2:0]
  S_IDLE     = 3'd0,
  S_LOAD     = 3'd1,
  S_EXP0     = 3'd2,
  S_EXP1     = 3'd3,
  S_RECIP    = 3'd4,
  S_OUT_CALC = 3'd5,
  S_OUT_WAIT = 3'd6;

 reg [2:0]  state;
 reg [15:0] len_r;
 reg [8:0]  idx;

 (* ram_style = "distributed" *) reg signed [15:0] x_buf [0:MAX_LEN-1];
 (* ram_style = "distributed" *) reg        [15:0] e_buf [0:MAX_LEN-1];

 reg signed [15:0] x_max;
 reg        [35:0] z_prod_r;
 reg        [27:0] sum_e;

 // 32-cycle sequential restoring divider: (1 << 31) / sum_e
 reg [31:0] div_rem;
 reg [31:0] div_num;
 reg [31:0] div_quot;
 reg [5:0]  div_cnt;
 reg [15:0] inv_sum;

 wire [31:0] div_rem_next = {div_rem[30:0], div_num[31]};
 wire [31:0] div_den      = {4'd0, sum_e};
 wire        div_ge       = (div_rem_next >= div_den);

 // 256-entry EXP2_NEG_LUT ROM
 wire [17:0] z_val = z_prod_r[35:18];
 wire [9:0]  k_val = z_val[17:8];
 wire [7:0]  f_val = z_val[7:0];
 reg  [15:0] lut_val;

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

 wire signed [16:0] ad_diff = $signed({x_max[15], x_max}) - $signed({x_buf[idx[7:0]][15], x_buf[idx[7:0]]});
 wire [16:0]        ad_u    = ad_diff[16:0];
 wire [15:0]        ev_val  = (k_val >= 10'd16) ? 16'd0 : (lut_val >> k_val[3:0]);

 wire [31:0] prod_out  = {16'd0, e_buf[idx[7:0]]} * {16'd0, inv_sum};
 wire [31:0] round_out = (prod_out + 32'd32768) >> 16;
 wire [15:0] y_out     = (round_out > 32'd32768) ? 16'd32768 : round_out[15:0];

 assign in_ready = (state == S_LOAD);

 always @(posedge clk) begin
  if (!rstn) begin
   state     <= S_IDLE;
   len_r     <= 16'd0;
   idx       <= 9'd0;
   x_max     <= -16'sd32768;
   z_prod_r  <= 36'd0;
   sum_e     <= 28'd0;
   div_rem   <= 32'd0;
   div_num   <= 32'd0;
   div_quot  <= 32'd0;
   div_cnt   <= 6'd0;
   inv_sum   <= 16'd0;
   out_valid <= 1'b0;
   out_data  <= 16'd0;
   done      <= 1'b0;
  end else begin
   done <= 1'b0;

   case (state)
    S_IDLE: begin
     out_valid <= 1'b0;
     if (start) begin
      len_r <= vec_len;
      idx   <= 9'd0;
      x_max <= -16'sd32768;
      sum_e <= 28'd0;
      state <= S_LOAD;
     end
    end

    S_LOAD: begin
     if (in_valid) begin
      x_buf[idx[7:0]] <= in_data;
      if (idx == 9'd0 || $signed(in_data) > $signed(x_max)) x_max <= in_data;
      if (idx + 9'd1 == len_r[8:0]) begin
       idx   <= 9'd0;
       state <= S_EXP0;
      end else begin
       idx <= idx + 9'd1;
      end
     end
    end

    S_EXP0: begin
     z_prod_r <= {19'd0, ad_u} * 36'd378193;
     state    <= S_EXP1;
    end

    S_EXP1: begin
     e_buf[idx[7:0]] <= ev_val;
     sum_e           <= sum_e + {12'd0, ev_val};
     if (idx + 9'd1 == len_r[8:0]) begin
      div_rem  <= 32'd0;
      div_num  <= 32'h8000_0000;
      div_quot <= 32'd0;
      div_cnt  <= 6'd32;
      state    <= S_RECIP;
     end else begin
      idx   <= idx + 9'd1;
      state <= S_EXP0;
     end
    end

    S_RECIP: begin
     div_rem  <= div_ge ? (div_rem_next - div_den) : div_rem_next;
     div_quot <= {div_quot[30:0], div_ge};
     div_num  <= {div_num[30:0], 1'b0};
     if (div_cnt == 6'd1) begin
      inv_sum <= {div_quot[14:0], div_ge};
      idx     <= 9'd0;
      state   <= S_OUT_CALC;
     end else begin
      div_cnt <= div_cnt - 6'd1;
     end
    end

    S_OUT_CALC: begin
     out_data  <= y_out;
     out_valid <= 1'b1;
     state     <= S_OUT_WAIT;
    end

    S_OUT_WAIT: begin
     if (out_ready) begin
      out_valid <= 1'b0;
      if (idx + 9'd1 == len_r[8:0]) begin
       done  <= 1'b1;
       state <= S_IDLE;
      end else begin
       idx   <= idx + 9'd1;
       state <= S_OUT_CALC;
      end
     end
    end

    default: state <= S_IDLE;
   endcase
  end
 end
endmodule
