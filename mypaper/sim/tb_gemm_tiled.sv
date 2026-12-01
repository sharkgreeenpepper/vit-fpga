`timescale 1ns/1ps
// Verification testbench for gemm_tiled_core:
// - Synchronous 1-cycle latency memory model (BRAM-compatible)
// - Deterministic INT8 inputs matching vit_z7035/deit_tiny_spec.py
// - Exact 64-bit integer golden check + output backpressure + tail tiles + cross-K + DeiT-Tiny shapes
module tb_gemm_tiled;
 parameter integer TM = 16;
 parameter integer TK = 16;
 parameter integer TN = 16;
 parameter integer P  = 8;

 reg clk = 0;
 always #5 clk = ~clk;

 reg rstn = 0;
 reg start = 0;
 reg [15:0] M = 0, K = 0, N = 0;

 wire mem_req_valid, mem_req_sel;
 wire [31:0] mem_req_addr;
 reg  mem_req_ready = 1;
 reg  mem_rsp_valid = 0;
 reg  signed [7:0] mem_rsp_data = 0;

 wire out_valid, out_last;
 reg  out_ready = 1;
 wire signed [31:0] out_data;
 wire [15:0] out_row, out_col;

 wire busy, done, error;
 wire [63:0] cycles, load_a_cycles, load_b_cycles, compute_cycles, drain_cycles;
 wire [63:0] bytes_read_a, bytes_read_b;

 gemm_tiled_core #(.TM(TM), .TK(TK), .TN(TN), .P(P)) dut (
  .clk(clk), .rstn(rstn), .start(start),
  .M(M), .K(K), .N(N),
  .mem_req_valid(mem_req_valid), .mem_req_ready(mem_req_ready),
  .mem_req_sel(mem_req_sel), .mem_req_addr(mem_req_addr),
  .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
  .out_valid(out_valid), .out_ready(out_ready),
  .out_data(out_data), .out_row(out_row), .out_col(out_col), .out_last(out_last),
  .busy(busy), .done(done), .error(error),
  .cycles(cycles), .load_a_cycles(load_a_cycles), .load_b_cycles(load_b_cycles),
  .compute_cycles(compute_cycles), .drain_cycles(drain_cycles),
  .bytes_read_a(bytes_read_a), .bytes_read_b(bytes_read_b)
 );

 function automatic signed [7:0] av(input integer idx);
  integer v;
  begin
   v = ((idx * 17) % 256) - 128;
   av = v[7:0];
  end
 endfunction

 function automatic signed [7:0] bv(input integer idx);
  integer v;
  begin
   v = ((idx * 29) % 256) - 128;
   bv = v[7:0];
  end
 endfunction

 function automatic signed [63:0] gold(input integer r, input integer c, input integer k_dim, input integer n_dim);
  integer q;
  reg signed [63:0] sum;
  begin
   sum = 64'sd0;
   for (q = 0; q < k_dim; q = q + 1) begin
    sum = sum + ($signed(av(r * k_dim + q)) * $signed(bv(q * n_dim + c)));
   end
   gold = sum;
  end
 endfunction

 // 1-cycle synchronous read memory response (checks out-of-bounds!)
 always @(posedge clk) begin
  if (!rstn) begin
   mem_rsp_valid <= 1'b0;
   mem_rsp_data  <= 8'sd0;
  end else begin
   mem_rsp_valid <= 1'b0;
   if (mem_req_valid && mem_req_ready) begin
    if (!mem_req_sel) begin
     if (mem_req_addr >= M * K) $fatal(1, "OOB A read addr=%0d limit=%0d", mem_req_addr, M*K);
     mem_rsp_data <= av(mem_req_addr);
    end else begin
     if (mem_req_addr >= K * N) $fatal(1, "OOB B read addr=%0d limit=%0d", mem_req_addr, K*N);
     mem_rsp_data <= bv(mem_req_addr);
    end
    mem_rsp_valid <= 1'b1;
   end
  end
 end

 integer recv_cnt;
 reg backpressure_en;
 integer bp_cnt;

 always @(posedge clk) begin
  if (!rstn) begin
   bp_cnt <= 0;
   out_ready <= 1'b1;
  end else if (backpressure_en) begin
   bp_cnt <= bp_cnt + 1;
   out_ready <= (bp_cnt % 3 != 0);
  end else begin
   out_ready <= 1'b1;
  end
 end

 task run_case(input integer m_i, input integer k_i, input integer n_i, input reg bp_i, input string tag);
  reg signed [63:0] exp_val;
  integer exp_m_tiles, exp_n_tiles;
  integer saw_last;
  begin
   M = m_i[15:0];
   K = k_i[15:0];
   N = n_i[15:0];
   backpressure_en = bp_i;
   recv_cnt = 0;
   saw_last = 0;

   @(negedge clk); start = 1'b1;
   @(negedge clk); start = 1'b0;

   while (!done) begin
    @(posedge clk);
    if (out_valid && out_ready) begin
     if (out_row >= m_i || out_col >= n_i) $fatal(1, "[%s] OOB output (%0d,%0d)", tag, out_row, out_col);
     exp_val = gold(out_row, out_col, k_i, n_i);
     if ($signed(out_data) !== exp_val[31:0]) begin
      $fatal(1, "[%s] Mismatch at (%0d,%0d): got=%0d exp=%0d", tag, out_row, out_col, $signed(out_data), exp_val[31:0]);
     end
     if (out_last) saw_last = saw_last + 1;
     recv_cnt = recv_cnt + 1;
    end
   end

   if (error) $fatal(1, "[%s] Unexpected error flag", tag);
   if (recv_cnt != m_i * n_i) $fatal(1, "[%s] Output count mismatch got=%0d exp=%0d", tag, recv_cnt, m_i * n_i);
   if (saw_last != 1) $fatal(1, "[%s] out_last count got=%0d exp=1", tag, saw_last);

   exp_m_tiles = (m_i + TM - 1) / TM;
   exp_n_tiles = (n_i + TN - 1) / TN;
   if (bytes_read_a != exp_n_tiles * m_i * k_i)
    $fatal(1, "[%s] bytes_read_a got=%0d exp=%0d", tag, bytes_read_a, exp_n_tiles * m_i * k_i);
   if (bytes_read_b != exp_m_tiles * k_i * n_i)
    $fatal(1, "[%s] bytes_read_b got=%0d exp=%0d", tag, bytes_read_b, exp_m_tiles * k_i * n_i);

   $display("GEMM_TILED_PASS tag=%s M=%0d K=%0d N=%0d bp=%0d cycles=%0d loadA=%0d loadB=%0d comp=%0d drain=%0d bytesA=%0d bytesB=%0d",
            tag, m_i, k_i, n_i, bp_i, cycles, load_a_cycles, load_b_cycles, compute_cycles, drain_cycles, bytes_read_a, bytes_read_b);
   @(negedge clk);
  end
 endtask

 initial begin
  repeat(4) @(negedge clk); rstn = 1'b1;

  // 1) Zero dimension rejection test
  M = 0; K = 8; N = 8;
  @(negedge clk); start = 1'b1;
  @(negedge clk); start = 1'b0;
  @(posedge clk);
  if (!error || !done || busy) $fatal(1, "Zero-dimension rejection failed");
  $display("GEMM_TILED_PASS tag=zero_dim_reject");

  // 2) Edge, non-multiple tail tiles, cross-K, backpressure
  run_case(1, 1, 1, 1'b0, "edge_1x1x1");
  run_case(5, 7, 3, 1'b1, "tail_5x7x3_bp");
  run_case(17, 33, 19, 1'b1, "crossk_17x33x19_bp");
  run_case(32, 32, 32, 1'b0, "exact_32x32x32");

  // 3) Real DeiT-Tiny operator shapes (prime 197 + classification head)
  run_case(1, 192, 1000, 1'b0, "deit_cls_head");
  run_case(197, 64, 197, 1'b0, "deit_attn_qk");
  run_case(197, 197, 64, 1'b0, "deit_attn_av");

  $display("GEMM_TILED_ALL_PASS");
  $finish;
 end
endmodule
