// Unified Fixed-Point SFU Top Module (GELU + Softmax + LayerNorm)
// Wraps sfu_gelu, sfu_softmax, and sfu_layernorm for multi-row tensor dispatch.
// mode: 2'd0 = GELU (streaming Q7.8 -> Q7.8)
//       2'd1 = Softmax (row-wise Q7.8 -> UQ0.15, vec_len <= MAX_LEN)
//       2'd2 = LayerNorm (row-wise Q7.8 -> Q7.8 with preloaded gamma/beta, vec_len <= MAX_LEN)
module sfu_unit #(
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
 localparam [2:0]
  U_IDLE     = 3'd0,
  U_GELU     = 3'd1,
  U_ROW_KICK = 3'd2,
  U_ROW_RUN  = 3'd3;

 reg [2:0]  ustate;
 reg [1:0]  mode_r;
 reg [15:0] vec_len_r;
 reg [15:0] num_rows_r;
 reg [15:0] row_idx;
 reg [31:0] total_elems;
 reg [31:0] in_cnt;
 reg [31:0] out_cnt;

 // GELU 2-stage pipeline adapter with 1-word holding buffer for out_ready backpressure
 reg  [15:0] ge_hold_data;
 reg         ge_hold_valid;
 wire        ge_out_valid;
 wire signed [15:0] ge_out_data;
 reg         ge_pipe_ready;

 wire ge_ce = (!ge_hold_valid || out_ready);

 sfu_gelu u_gelu (
  .clk(clk), .rstn(rstn), .ce(ge_ce),
  .in_valid((ustate == U_GELU) && (in_cnt < total_elems) && in_valid), .in_data(in_data),
  .out_valid(ge_out_valid), .out_data(ge_out_data)
 );

 // Softmax & LayerNorm instances
 reg         sm_start, ln_start;
 wire        sm_in_ready, ln_in_ready;
 wire        sm_out_valid, ln_out_valid;
 wire [15:0] sm_out_data;
 wire signed [15:0] ln_out_data;
 wire        sm_done, ln_done;

 sfu_softmax #(.MAX_LEN(MAX_LEN)) u_softmax (
  .clk(clk), .rstn(rstn), .start(sm_start), .vec_len(vec_len_r),
  .in_valid((ustate == U_ROW_RUN) && (mode_r == 2'd1) && in_valid),
  .in_data(in_data), .in_ready(sm_in_ready),
  .out_valid(sm_out_valid), .out_data(sm_out_data),
  .out_ready(out_ready), .done(sm_done)
 );

 sfu_layernorm #(.MAX_LEN(MAX_LEN)) u_layernorm (
  .clk(clk), .rstn(rstn), .start(ln_start), .vec_len(vec_len_r),
  .gamma_we(gamma_we), .gamma_addr(gamma_addr), .gamma_wdata(gamma_wdata),
  .beta_we(beta_we), .beta_addr(beta_addr), .beta_wdata(beta_wdata),
  .in_valid((ustate == U_ROW_RUN) && (mode_r == 2'd2) && in_valid),
  .in_data(in_data), .in_ready(ln_in_ready),
  .out_valid(ln_out_valid), .out_data(ln_out_data),
  .out_ready(out_ready), .done(ln_done)
 );

 assign in_ready =
  (ustate == U_GELU)    ? ((in_cnt < total_elems) && ge_ce) :
  (ustate == U_ROW_RUN) ? ((mode_r == 2'd1) ? sm_in_ready : ln_in_ready) : 1'b0;

 assign out_valid =
  (ustate == U_GELU)    ? ge_hold_valid :
  (ustate == U_ROW_RUN) ? ((mode_r == 2'd1) ? sm_out_valid : ln_out_valid) : 1'b0;

 assign out_data =
  (mode_r == 2'd0) ? ge_hold_data :
  (mode_r == 2'd1) ? sm_out_data : ln_out_data[15:0];

 always @(posedge clk) begin
  if (!rstn) begin
   ustate        <= U_IDLE;
   mode_r        <= 2'd0;
   vec_len_r     <= 16'd0;
   num_rows_r    <= 16'd0;
   row_idx       <= 16'd0;
   total_elems   <= 32'd0;
   in_cnt        <= 32'd0;
   out_cnt       <= 32'd0;
   ge_hold_valid <= 1'b0;
   ge_hold_data  <= 16'd0;
   ge_pipe_ready <= 1'b1;
   sm_start      <= 1'b0;
   ln_start      <= 1'b0;
   busy          <= 1'b0;
   done          <= 1'b0;
   error         <= 1'b0;
   cycles        <= 64'd0;
   elems_done    <= 32'd0;
  end else begin
   done     <= 1'b0;
   sm_start <= 1'b0;
   ln_start <= 1'b0;

   if (busy) cycles <= cycles + 64'd1;

   case (ustate)
    U_IDLE: begin
     ge_hold_valid <= 1'b0;
     ge_pipe_ready <= 1'b1;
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
       total_elems <= {16'd0, vec_len} * {16'd0, num_rows};
       in_cnt      <= 32'd0;
       out_cnt     <= 32'd0;
       cycles      <= 64'd0;
       elems_done  <= 32'd0;
       busy        <= 1'b1;
       ustate      <= (mode == 2'd0) ? U_GELU : U_ROW_KICK;
      end
     end
    end

    U_GELU: begin
     if (in_valid && in_ready) in_cnt <= in_cnt + 32'd1;

     // sfu_gelu advances whenever ge_ce is 1; ge_out_valid feeds ge_hold_valid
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
       ustate        <= U_IDLE;
      end
     end
    end

    U_ROW_KICK: begin
     if (mode_r == 2'd1) sm_start <= 1'b1;
     else                ln_start <= 1'b1;
     ustate <= U_ROW_RUN;
    end

    U_ROW_RUN: begin
     if (out_valid && out_ready) elems_done <= elems_done + 32'd1;
     if ((mode_r == 2'd1 && sm_done) || (mode_r == 2'd2 && ln_done)) begin
      if (row_idx + 16'd1 == num_rows_r) begin
       busy   <= 1'b0;
       done   <= 1'b1;
       ustate <= U_IDLE;
      end else begin
       row_idx <= row_idx + 16'd1;
       ustate  <= U_ROW_KICK;
      end
     end
    end

    default: ustate <= U_IDLE;
   endcase
  end
 end
endmodule
