// Synthesizable Pure Verilog-2001 Streaming Fixed-Point GELU (Q7.8 -> Q7.8)
// 2-stage pipelined with clock-enable backpressure (`ce`), matching
// vit_z7035/sfu_fixed.py::sfu_gelu_scalar_q78 0-LSB bit-for-bit.
module sfu_gelu (
 input  wire               clk,
 input  wire               rstn,
 input  wire               ce,
 input  wire               in_valid,
 input  wire signed [15:0] in_data,
 output reg                out_valid,
 output reg  signed [15:0] out_data
);
 wire signed [16:0] x_ext = {in_data[15], in_data};
 wire [16:0]        u_abs = in_data[15] ? (-x_ext) : x_ext;
 wire               ge_4  = (u_abs >= 17'd1024);
 wire [5:0]         idx   = u_abs[9:4];
 wire [3:0]         frac  = u_abs[3:0];

 reg        [11:0] base_q12;
 reg signed [11:0] slope_q12;

 always @(*) begin
  base_q12  = 12'd0;
  slope_q12 = 12'sd0;
  case (idx)
    6'd 0: begin base_q12 = 12'd0; slope_q12 = 12'sd122; end
    6'd 1: begin base_q12 = 12'd122; slope_q12 = 12'sd109; end
    6'd 2: begin base_q12 = 12'd231; slope_q12 = 12'sd96; end
    6'd 3: begin base_q12 = 12'd327; slope_q12 = 12'sd84; end
    6'd 4: begin base_q12 = 12'd411; slope_q12 = 12'sd72; end
    6'd 5: begin base_q12 = 12'd483; slope_q12 = 12'sd60; end
    6'd 6: begin base_q12 = 12'd543; slope_q12 = 12'sd50; end
    6'd 7: begin base_q12 = 12'd593; slope_q12 = 12'sd39; end
    6'd 8: begin base_q12 = 12'd632; slope_q12 = 12'sd29; end
    6'd 9: begin base_q12 = 12'd661; slope_q12 = 12'sd20; end
    6'd10: begin base_q12 = 12'd681; slope_q12 = 12'sd11; end
    6'd11: begin base_q12 = 12'd692; slope_q12 = 12'sd4; end
    6'd12: begin base_q12 = 12'd696; slope_q12 = -12'sd3; end
    6'd13: begin base_q12 = 12'd693; slope_q12 = -12'sd9; end
    6'd14: begin base_q12 = 12'd684; slope_q12 = -12'sd15; end
    6'd15: begin base_q12 = 12'd669; slope_q12 = -12'sd19; end
    6'd16: begin base_q12 = 12'd650; slope_q12 = -12'sd23; end
    6'd17: begin base_q12 = 12'd627; slope_q12 = -12'sd27; end
    6'd18: begin base_q12 = 12'd600; slope_q12 = -12'sd28; end
    6'd19: begin base_q12 = 12'd572; slope_q12 = -12'sd31; end
    6'd20: begin base_q12 = 12'd541; slope_q12 = -12'sd32; end
    6'd21: begin base_q12 = 12'd509; slope_q12 = -12'sd33; end
    6'd22: begin base_q12 = 12'd476; slope_q12 = -12'sd33; end
    6'd23: begin base_q12 = 12'd443; slope_q12 = -12'sd33; end
    6'd24: begin base_q12 = 12'd410; slope_q12 = -12'sd32; end
    6'd25: begin base_q12 = 12'd378; slope_q12 = -12'sd31; end
    6'd26: begin base_q12 = 12'd347; slope_q12 = -12'sd31; end
    6'd27: begin base_q12 = 12'd316; slope_q12 = -12'sd29; end
    6'd28: begin base_q12 = 12'd287; slope_q12 = -12'sd27; end
    6'd29: begin base_q12 = 12'd260; slope_q12 = -12'sd27; end
    6'd30: begin base_q12 = 12'd233; slope_q12 = -12'sd24; end
    6'd31: begin base_q12 = 12'd209; slope_q12 = -12'sd23; end
    6'd32: begin base_q12 = 12'd186; slope_q12 = -12'sd21; end
    6'd33: begin base_q12 = 12'd165; slope_q12 = -12'sd19; end
    6'd34: begin base_q12 = 12'd146; slope_q12 = -12'sd17; end
    6'd35: begin base_q12 = 12'd129; slope_q12 = -12'sd16; end
    6'd36: begin base_q12 = 12'd113; slope_q12 = -12'sd15; end
    6'd37: begin base_q12 = 12'd98; slope_q12 = -12'sd13; end
    6'd38: begin base_q12 = 12'd85; slope_q12 = -12'sd11; end
    6'd39: begin base_q12 = 12'd74; slope_q12 = -12'sd10; end
    6'd40: begin base_q12 = 12'd64; slope_q12 = -12'sd9; end
    6'd41: begin base_q12 = 12'd55; slope_q12 = -12'sd8; end
    6'd42: begin base_q12 = 12'd47; slope_q12 = -12'sd7; end
    6'd43: begin base_q12 = 12'd40; slope_q12 = -12'sd6; end
    6'd44: begin base_q12 = 12'd34; slope_q12 = -12'sd6; end
    6'd45: begin base_q12 = 12'd28; slope_q12 = -12'sd4; end
    6'd46: begin base_q12 = 12'd24; slope_q12 = -12'sd4; end
    6'd47: begin base_q12 = 12'd20; slope_q12 = -12'sd3; end
    6'd48: begin base_q12 = 12'd17; slope_q12 = -12'sd3; end
    6'd49: begin base_q12 = 12'd14; slope_q12 = -12'sd3; end
    6'd50: begin base_q12 = 12'd11; slope_q12 = -12'sd2; end
    6'd51: begin base_q12 = 12'd9; slope_q12 = -12'sd1; end
    6'd52: begin base_q12 = 12'd8; slope_q12 = -12'sd2; end
    6'd53: begin base_q12 = 12'd6; slope_q12 = -12'sd1; end
    6'd54: begin base_q12 = 12'd5; slope_q12 = -12'sd1; end
    6'd55: begin base_q12 = 12'd4; slope_q12 = -12'sd1; end
    6'd56: begin base_q12 = 12'd3; slope_q12 = 12'sd0; end
    6'd57: begin base_q12 = 12'd3; slope_q12 = -12'sd1; end
    6'd58: begin base_q12 = 12'd2; slope_q12 = 12'sd0; end
    6'd59: begin base_q12 = 12'd2; slope_q12 = -12'sd1; end
    6'd60: begin base_q12 = 12'd1; slope_q12 = 12'sd0; end
    6'd61: begin base_q12 = 12'd1; slope_q12 = 12'sd0; end
    6'd62: begin base_q12 = 12'd1; slope_q12 = 12'sd0; end
    6'd63: begin base_q12 = 12'd1; slope_q12 = 12'sd0; end
  endcase
 end

 // Pipeline stage 1
 reg               v1;
 reg signed [15:0] x1;
 reg               ge_4_1;
 reg        [11:0] base1;
 reg signed [16:0] prod_s1;

 wire signed [17:0] slope_term = prod_s1 >>> 4;
 wire signed [17:0] r_q12      = $signed({6'd0, base1}) + slope_term;
 wire signed [17:0] r_q12_p8   = r_q12 + 18'sd8;
 wire signed [17:0] r_q8_shift = r_q12_p8 >>> 4;
 wire signed [17:0] r_q8_raw   = ge_4_1 ? 18'sd0 : r_q8_shift;
 wire signed [17:0] r_q8       = (r_q8_raw < 18'sd0) ? 18'sd0 : r_q8_raw;
 wire signed [17:0] y_wide     = x1[15] ? (-r_q8) : ($signed({{2{x1[15]}}, x1}) - r_q8);
 wire signed [15:0] y_sat =
  (y_wide > 18'sd32767)  ? 16'sd32767 :
  (y_wide < -18'sd32768) ? -16'sd32768 : y_wide[15:0];

 always @(posedge clk) begin
  if (!rstn) begin
   v1        <= 1'b0;
   x1        <= 16'sd0;
   ge_4_1    <= 1'b0;
   base1     <= 12'd0;
   prod_s1   <= 17'sd0;
   out_valid <= 1'b0;
   out_data  <= 16'sd0;
  end else if (ce) begin
   v1        <= in_valid;
   x1        <= in_data;
   ge_4_1    <= ge_4;
   base1     <= base_q12;
   prod_s1   <= $signed(slope_q12) * $signed({1'b0, frac});
   out_valid <= v1;
   out_data  <= y_sat;
  end
 end
endmodule
