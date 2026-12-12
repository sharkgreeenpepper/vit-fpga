// Synthesizable Pure Verilog-2001 Fixed-Point LayerNorm (Q7.8 -> Q7.8)
// Matches vit_z7035/sfu_fixed.py::sfu_layernorm_row_q78 0-LSB bit-for-bit:
// - Preloads gamma[0..D-1] and beta[0..D-1] once per tensor dispatch
// - Exact sign-magnitude truncating-toward-zero mean division: mean_q12 = sdiv_trunc(sum_x << 4, D)
// - Variance: sum_sq = sum(diff_q10^2), var_q28 = (sum_sq / D) << 8 + 256 (eps ~= 9.54e-7)
// - 48-bit restoring isqrt -> std_q14, 29-cycle restoring div -> inv_std_q14
// - 4-stage pipelined affine output avoiding combinational multiplier chaining (100 MHz safe)
module sfu_layernorm #(
 parameter integer MAX_LEN = 256
)(
 input  wire               clk,
 input  wire               rstn,
 input  wire               start,
 input  wire [15:0]        vec_len,
 // Gamma / Beta preload ports
 input  wire               gamma_we,
 input  wire [7:0]         gamma_addr,
 input  wire signed [15:0] gamma_wdata,
 input  wire               beta_we,
 input  wire [7:0]         beta_addr,
 input  wire signed [15:0] beta_wdata,
 // Row data input stream
 input  wire               in_valid,
 input  wire signed [15:0] in_data,
 output wire               in_ready,
 // Row data output stream
 output reg                out_valid,
 output reg  signed [15:0] out_data,
 input  wire               out_ready,
 output reg                done
);
 localparam [3:0]
  LN_IDLE     = 4'd0,
  LN_LOAD     = 4'd1,
  LN_MEAN_DIV = 4'd2,
  LN_VAR0     = 4'd3,
  LN_VAR1     = 4'd4,
  LN_VAR_DIV  = 4'd5,
  LN_ISQRT    = 4'd6,
  LN_RECIP    = 4'd7,
  LN_OUT0     = 4'd8,
  LN_OUT1     = 4'd9,
  LN_OUT2     = 4'd10,
  LN_OUT3     = 4'd11,
  LN_OUT_WAIT = 4'd12;

 reg [3:0] state;
 reg [15:0] len_r;
 reg [8:0]  idx;

 (* ram_style = "distributed" *) reg signed [15:0] x_buf     [0:MAX_LEN-1];
 (* ram_style = "distributed" *) reg signed [18:0] diff_buf  [0:MAX_LEN-1];
 (* ram_style = "distributed" *) reg signed [15:0] gamma_mem [0:MAX_LEN-1];
 (* ram_style = "distributed" *) reg signed [15:0] beta_mem  [0:MAX_LEN-1];

 always @(posedge clk) begin
  if (gamma_we) gamma_mem[gamma_addr] <= gamma_wdata;
  if (beta_we)  beta_mem[beta_addr]   <= beta_wdata;
 end

 reg signed [24:0] sum_x;
 reg               mean_sign;
 reg signed [22:0] mean_q12;
 reg [47:0]        sum_sq;
 reg [37:0]        diff_sq_r;

 // Shared 48-bit unsigned restoring divider
 reg [47:0] div_rem;
 reg [47:0] div_num;
 reg [47:0] div_den;
 reg [47:0] div_quot;
 reg [5:0]  div_cnt;

 wire [47:0] div_rem_next = {div_rem[46:0], div_num[47]};
 wire        div_ge       = (div_rem_next >= div_den);

 // 48-bit -> 24-bit restoring integer square root
 reg [47:0] isqrt_in;
 reg [47:0] isqrt_rem;
 reg [23:0] isqrt_root;
 reg [4:0]  isqrt_cnt;

 wire [47:0] isqrt_rem_cand = {isqrt_rem[45:0], isqrt_in[47:46]};
 wire [47:0] isqrt_trial    = {22'd0, isqrt_root, 2'b01};
 wire        isqrt_ge       = (isqrt_rem_cand >= isqrt_trial);

 reg [23:0] inv_std_q14;

 // Output stage registers
 reg signed [43:0] prod1_r;
 reg signed [23:0] norm_q12_r;
 reg signed [15:0] gamma_r;
 reg signed [15:0] beta_r;
 reg signed [39:0] prod2_r;

 wire [24:0] abs_sum_x = sum_x[24] ? (~sum_x + 25'd1) : sum_x;

 wire signed [22:0] cur_x_q12  = $signed({{3{x_buf[idx[7:0]][15]}}, x_buf[idx[7:0]], 4'b0000});
 wire signed [22:0] diff_q12_w = cur_x_q12 - mean_q12;
 wire signed [22:0] dq10_raw   = diff_q12_w >>> 2;
 wire signed [18:0] dq10_clamped =
  (dq10_raw > 23'sd262143)  ? 19'sd262143 :
  (dq10_raw < -23'sd262144) ? -19'sd262144 : dq10_raw[18:0];

 wire signed [43:0] norm_round = (prod1_r + 44'sd2048) >>> 12;
 wire signed [23:0] norm_clamp =
  (norm_round > 44'sd8388607)  ? 24'sd8388607 :
  (norm_round < -44'sd8388608) ? -24'sd8388608 : norm_round[23:0];

 wire signed [39:0] aff_term  = (prod2_r + 40'sd2048) >>> 12;
 wire signed [39:0] aff_round = aff_term + $signed({{24{beta_r[15]}}, beta_r});
 wire signed [15:0] aff_sat =
  (aff_round > 40'sd32767)  ? 16'sd32767 :
  (aff_round < -40'sd32768) ? -16'sd32768 : aff_round[15:0];

 assign in_ready = (state == LN_LOAD);

 always @(posedge clk) begin
  if (!rstn) begin
   state       <= LN_IDLE;
   len_r       <= 16'd0;
   idx         <= 9'd0;
   sum_x       <= 25'sd0;
   mean_sign   <= 1'b0;
   mean_q12    <= 22'sd0;
   sum_sq      <= 48'd0;
   diff_sq_r   <= 38'd0;
   div_rem     <= 48'd0;
   div_num     <= 48'd0;
   div_den     <= 48'd1;
   div_quot    <= 48'd0;
   div_cnt     <= 6'd0;
   isqrt_in    <= 48'd0;
   isqrt_rem   <= 48'd0;
   isqrt_root  <= 24'd0;
   isqrt_cnt   <= 5'd0;
   inv_std_q14 <= 24'd0;
   prod1_r     <= 44'sd0;
   norm_q12_r  <= 24'sd0;
   gamma_r     <= 16'sd0;
   beta_r      <= 16'sd0;
   prod2_r     <= 40'sd0;
   out_valid   <= 1'b0;
   out_data    <= 16'sd0;
   done        <= 1'b0;
  end else begin
   done <= 1'b0;

   case (state)
    LN_IDLE: begin
     out_valid <= 1'b0;
     if (start) begin
      len_r <= vec_len;
      idx   <= 9'd0;
      sum_x <= 25'sd0;
      state <= LN_LOAD;
     end
    end

    LN_LOAD: begin
     if (in_valid) begin
      x_buf[idx[7:0]] <= in_data;
      sum_x <= sum_x + {{9{in_data[15]}}, in_data};
      if (idx + 9'd1 == len_r[8:0]) begin
       // Latch sign-magnitude dividend = abs(sum_x + in_data) << 4
       // Compute one cycle cleanly in LN_MEAN_DIV setup via next-cycle register:
       // Instead, transition to LN_MEAN_DIV after storing sum_x; check div_cnt == 0 init?
       // Cleanest: use LN_VAR_DIV style by preparing divider when entering LN_MEAN_DIV?
       // Actually we can compute new_sum_x directly in this block:
       state <= LN_MEAN_DIV;
      end else begin
       idx <= idx + 9'd1;
      end
     end
    end

    LN_MEAN_DIV: begin
     if (div_cnt == 6'd0) begin
      // First cycle in LN_MEAN_DIV: initialize divider from latched sum_x
      mean_sign <= sum_x[24];
      div_rem   <= 48'd0;
      div_num   <= {abs_sum_x, 23'd0}; // 29-bit dividend aligned to MSB [47:19]
      div_den   <= {32'd0, len_r};
      div_quot  <= 48'd0;
      div_cnt   <= 6'd29;
     end else begin
      div_rem  <= div_ge ? (div_rem_next - div_den) : div_rem_next;
      div_quot <= {div_quot[46:0], div_ge};
      div_num  <= {div_num[46:0], 1'b0};
      if (div_cnt == 6'd1) begin
       div_cnt <= 6'd0;
       mean_q12 <= mean_sign ?
        (-$signed({2'b00, div_quot[19:0], div_ge})) :
         $signed({2'b00, div_quot[19:0], div_ge});
       idx    <= 9'd0;
       sum_sq <= 48'd0;
       state  <= LN_VAR0;
      end else begin
       div_cnt <= div_cnt - 6'd1;
      end
     end
    end

    LN_VAR0: begin
     diff_buf[idx[7:0]] <= dq10_clamped;
     diff_sq_r          <= $signed(dq10_clamped) * $signed(dq10_clamped);
     state              <= LN_VAR1;
    end

    LN_VAR1: begin
     sum_sq <= sum_sq + {10'd0, diff_sq_r};
     if (idx + 9'd1 == len_r[8:0]) begin
      div_cnt <= 6'd0;
      state   <= LN_VAR_DIV;
     end else begin
      idx   <= idx + 9'd1;
      state <= LN_VAR0;
     end
    end

    LN_VAR_DIV: begin
     if (div_cnt == 6'd0) begin
      div_rem  <= 48'd0;
      div_num  <= sum_sq; // 48-bit dividend
      div_den  <= {32'd0, len_r};
      div_quot <= 48'd0;
      div_cnt  <= 6'd48;
     end else begin
      div_rem  <= div_ge ? (div_rem_next - div_den) : div_rem_next;
      div_quot <= {div_quot[46:0], div_ge};
      div_num  <= {div_num[46:0], 1'b0};
      if (div_cnt == 6'd1) begin
       div_cnt    <= 6'd0;
       isqrt_in   <= {div_quot[38:0], div_ge, 8'd0} + 48'd256;
       isqrt_rem  <= 48'd0;
       isqrt_root <= 24'd0;
       isqrt_cnt  <= 5'd24;
       state      <= LN_ISQRT;
      end else begin
       div_cnt <= div_cnt - 6'd1;
      end
     end
    end

    LN_ISQRT: begin
     isqrt_rem  <= isqrt_ge ? (isqrt_rem_cand - isqrt_trial) : isqrt_rem_cand;
     isqrt_root <= {isqrt_root[22:0], isqrt_ge};
     isqrt_in   <= {isqrt_in[45:0], 2'b00};
     if (isqrt_cnt == 5'd1) begin
      isqrt_cnt <= 5'd0;
      div_cnt   <= 6'd0;
      state     <= LN_RECIP;
     end else begin
      isqrt_cnt <= isqrt_cnt - 5'd1;
     end
    end

    LN_RECIP: begin
     if (div_cnt == 6'd0) begin
      div_rem  <= 48'd0;
      div_num  <= 48'h8000_0000_0000; // 29-bit dividend (1<<28) aligned at [47:19]
      div_den  <= {24'd0, isqrt_root};
      div_quot <= 48'd0;
      div_cnt  <= 6'd29;
     end else begin
      div_rem  <= div_ge ? (div_rem_next - div_den) : div_rem_next;
      div_quot <= {div_quot[46:0], div_ge};
      div_num  <= {div_num[46:0], 1'b0};
      if (div_cnt == 6'd1) begin
       div_cnt <= 6'd0;
       inv_std_q14 <= (|{div_quot[46:23]} || ({div_quot[22:0], div_ge} > 24'hFFFFFF)) ?
        24'hFFFFFF : {div_quot[22:0], div_ge};
       idx   <= 9'd0;
       state <= LN_OUT0;
      end else begin
       div_cnt <= div_cnt - 6'd1;
      end
     end
    end

    LN_OUT0: begin
     prod1_r <= $signed(diff_buf[idx[7:0]]) * $signed({1'b0, inv_std_q14});
     gamma_r <= gamma_mem[idx[7:0]];
     beta_r  <= beta_mem[idx[7:0]];
     state   <= LN_OUT1;
    end

    LN_OUT1: begin
     norm_q12_r <= norm_clamp;
     state      <= LN_OUT2;
    end

    LN_OUT2: begin
     prod2_r <= $signed(norm_q12_r) * $signed(gamma_r);
     state   <= LN_OUT3;
    end

    LN_OUT3: begin
     out_data  <= aff_sat;
     out_valid <= 1'b1;
     state     <= LN_OUT_WAIT;
    end

    LN_OUT_WAIT: begin
     if (out_ready) begin
      out_valid <= 1'b0;
      if (idx + 9'd1 == len_r[8:0]) begin
       done  <= 1'b1;
       state <= LN_IDLE;
      end else begin
       idx   <= idx + 9'd1;
       state <= LN_OUT0;
      end
     end
    end

    default: state <= LN_IDLE;
   endcase
  end
 end
endmodule
