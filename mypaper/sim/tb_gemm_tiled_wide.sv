`timescale 1ns/1ps
// Verification & multi-bandwidth/latency benchmark testbench for gemm_tiled_wide.
// Supports configurable beat acceptance rate (req_div: 1=8B/clk, 2=4B/clk, 4=2B/clk)
// and pipelined read latency (mem_lat cycles).
module tb_gemm_tiled_wide;
 parameter integer MAX_TM     = 32;
 parameter integer MAX_TK     = 32;
 parameter integer MAX_TN     = 32;
 parameter integer P          = 16;
 parameter integer BEAT_BYTES = 8;

 reg clk = 0;
 always #5 clk = ~clk;

 reg rstn = 0;
 reg start = 0;
 reg [15:0] M = 0, K = 0, N = 0;
 reg [7:0]  cfg_tm = 16, cfg_tk = 16, cfg_tn = 16;

 wire mem_req_valid, mem_req_sel;
 wire [31:0] mem_req_addr;
 wire [3:0]  mem_req_len;
 reg  mem_req_ready = 1;
 reg  mem_rsp_valid = 0;
 reg  [8*BEAT_BYTES-1:0] mem_rsp_data = 0;

 wire out_valid, out_last;
 reg  out_ready = 1;
 wire signed [31:0] out_data;
 wire [15:0] out_row, out_col;

 wire busy, done, error;
 wire [63:0] cycles, load_busy, comp_busy, drain_busy, overlap_cyc;
 wire [63:0] bytes_read_a, bytes_read_b;

 gemm_tiled_wide #(
  .MAX_TM(MAX_TM), .MAX_TK(MAX_TK), .MAX_TN(MAX_TN), .P(P), .BEAT_BYTES(BEAT_BYTES)
 ) dut (
  .clk(clk), .rstn(rstn), .start(start),
  .M(M), .K(K), .N(N),
  .cfg_tm(cfg_tm), .cfg_tk(cfg_tk), .cfg_tn(cfg_tn),
  .mem_req_valid(mem_req_valid), .mem_req_ready(mem_req_ready),
  .mem_req_sel(mem_req_sel), .mem_req_addr(mem_req_addr), .mem_req_len(mem_req_len),
  .mem_rsp_valid(mem_rsp_valid), .mem_rsp_data(mem_rsp_data),
  .out_valid(out_valid), .out_ready(out_ready),
  .out_data(out_data), .out_row(out_row), .out_col(out_col), .out_last(out_last),
  .busy(busy), .done(done), .error(error),
  .cycles(cycles), .load_busy_cycles(load_busy), .comp_busy_cycles(comp_busy),
  .drain_busy_cycles(drain_busy), .overlap_cycles(overlap_cyc),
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
   for (q = 0; q < k_dim; q = q + 1)
    sum = sum + ($signed(av(r * k_dim + q)) * $signed(bv(q * n_dim + c)));
   gold = sum;
  end
 endfunction

 // Pipelined bandwidth/latency memory model (max latency 16 cycles)
 integer mem_div = 1; // 1 => 8B/clk, 2 => 4B/clk, 4 => 2B/clk
 integer mem_lat = 1; // >= 1
 integer div_cnt = 0;
 reg [15:0] pipe_v;
 reg [8*BEAT_BYTES-1:0] pipe_d [0:15];
 integer s, bi;
 reg [8*BEAT_BYTES-1:0] cur_beat;

 always @(*) begin
  mem_req_ready = (div_cnt == 0);
 end

 always @(posedge clk) begin
  if (!rstn) begin
   div_cnt <= 0;
   pipe_v  <= 16'd0;
   mem_rsp_valid <= 1'b0;
   mem_rsp_data  <= {8*BEAT_BYTES{1'b0}};
   for (s = 0; s < 16; s = s + 1) pipe_d[s] <= {8*BEAT_BYTES{1'b0}};
  end else begin
   if (div_cnt + 1 >= mem_div) div_cnt <= 0;
   else div_cnt <= div_cnt + 1;

   // Shift pipeline
   for (s = 15; s > 0; s = s - 1) begin
    pipe_v[s] <= pipe_v[s-1];
    pipe_d[s] <= pipe_d[s-1];
   end

   if (mem_req_valid && mem_req_ready) begin
    cur_beat = {8*BEAT_BYTES{1'b0}};
    for (bi = 0; bi < BEAT_BYTES; bi = bi + 1) begin
     if (bi < mem_req_len) begin
      if (!mem_req_sel) begin
       if (mem_req_addr + bi >= M * K) $fatal(1, "OOB A read addr=%0d", mem_req_addr + bi);
       cur_beat[8*bi +: 8] = av(mem_req_addr + bi);
      end else begin
       if (mem_req_addr + bi >= K * N) $fatal(1, "OOB B read addr=%0d", mem_req_addr + bi);
       cur_beat[8*bi +: 8] = bv(mem_req_addr + bi);
      end
     end
    end
    pipe_v[0] <= 1'b1;
    pipe_d[0] <= cur_beat;
   end else begin
    pipe_v[0] <= 1'b0;
    pipe_d[0] <= {8*BEAT_BYTES{1'b0}};
   end

   mem_rsp_valid <= pipe_v[mem_lat - 1];
   mem_rsp_data  <= pipe_d[mem_lat - 1];
  end
 end

 reg backpressure_en = 0;
 integer bp_cnt = 0;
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

 task run_case(
  input integer m_i, input integer k_i, input integer n_i,
  input integer tm_i, input integer tk_i, input integer tn_i,
  input integer div_i, input integer lat_i, input reg bp_i, input string tag
 );
  reg signed [63:0] exp_val;
  integer recv_cnt, saw_last, exp_mt, exp_nt;
  begin
   // Flush pipeline cleanly
   repeat(20) @(negedge clk);
   M = m_i[15:0]; K = k_i[15:0]; N = n_i[15:0];
   cfg_tm = tm_i[7:0]; cfg_tk = tk_i[7:0]; cfg_tn = tn_i[7:0];
   mem_div = div_i;
   mem_lat = lat_i;
   backpressure_en = bp_i;
   recv_cnt = 0;
   saw_last = 0;

   @(negedge clk); start = 1'b1;
   @(negedge clk); start = 1'b0;

   while (!done) begin
    @(posedge clk);
    if (out_valid && out_ready) begin
     if (out_row >= m_i || out_col >= n_i) $fatal(1, "[%s] OOB out (%0d,%0d)", tag, out_row, out_col);
     exp_val = gold(out_row, out_col, k_i, n_i);
     if ($signed(out_data) !== exp_val[31:0])
      $fatal(1, "[%s] Mismatch (%0d,%0d) got=%0d exp=%0d", tag, out_row, out_col, $signed(out_data), exp_val[31:0]);
     if (out_last) saw_last = saw_last + 1;
     recv_cnt = recv_cnt + 1;
    end
   end

   if (error) $fatal(1, "[%s] unexpected error", tag);
   if (recv_cnt != m_i * n_i) $fatal(1, "[%s] count got=%0d exp=%0d", tag, recv_cnt, m_i * n_i);
   if (saw_last != 1) $fatal(1, "[%s] out_last count=%0d", tag, saw_last);

   exp_mt = (m_i + tm_i - 1) / tm_i;
   exp_nt = (n_i + tn_i - 1) / tn_i;
   if (bytes_read_a != exp_nt * m_i * k_i) $fatal(1, "[%s] bytesA got=%0d exp=%0d", tag, bytes_read_a, exp_nt*m_i*k_i);
   if (bytes_read_b != exp_mt * k_i * n_i) $fatal(1, "[%s] bytesB got=%0d exp=%0d", tag, bytes_read_b, exp_mt*k_i*n_i);

   $display("WIDE_PASS tag=%s M=%0d K=%0d N=%0d T=%0dx%0dx%0d BW=%0d LAT=%0d cycles=%0d load=%0d comp=%0d drain=%0d overlap=%0d bytesA=%0d bytesB=%0d",
            tag, m_i, k_i, n_i, tm_i, tk_i, tn_i, BEAT_BYTES/div_i, lat_i,
            cycles, load_busy, comp_busy, drain_busy, overlap_cyc, bytes_read_a, bytes_read_b);
   @(negedge clk);
  end
 endtask

 initial begin
  repeat(4) @(negedge clk); rstn = 1'b1;

  // Invalid config rejection
  M = 0; K = 8; N = 8; cfg_tm = 16; cfg_tk = 16; cfg_tn = 16;
  @(negedge clk); start = 1'b1; @(negedge clk); start = 1'b0;
  @(posedge clk);
  if (!error || !done) $fatal(1, "Zero-dim reject failed");
  $display("WIDE_PASS tag=invalid_cfg_reject");

  // Edge, tail, cross-K, backpressure
  run_case(1, 1, 1, 16, 16, 16, 1, 1, 1'b0, "edge_1x1x1");
  run_case(17, 33, 19, 16, 16, 16, 1, 1, 1'b1, "crossk_17x33x19_bp");

  // DeiT-Tiny shapes: Fixed 16x16x16 vs Runtime-Optimized 32x32x32 (and 1x32x32 for cls_head)
  // Across BW=8/LAT=1 (ideal 64b AXI) and BW=4/LAT=4 (bandwidth/latency constrained)
  run_case(1, 192, 1000, 16, 16, 16, 2, 4, 1'b0, "cls_f16_bw4_l4");
  run_case(1, 192, 1000,  1, 32, 32, 2, 4, 1'b0, "cls_opt_bw4_l4");

  run_case(197, 64, 197, 16, 16, 16, 1, 1, 1'b0, "qk_f16_bw8_l1");
  run_case(197, 64, 197, 32, 32, 32, 1, 1, 1'b0, "qk_f32_bw8_l1");
  run_case(197, 64, 197, 16, 16, 16, 2, 4, 1'b0, "qk_f16_bw4_l4");
  run_case(197, 64, 197, 32, 32, 32, 2, 4, 1'b0, "qk_f32_bw4_l4");

  run_case(197, 197, 64, 16, 16, 16, 2, 4, 1'b0, "av_f16_bw4_l4");
  run_case(197, 197, 64, 32, 32, 32, 2, 4, 1'b0, "av_f32_bw4_l4");

  $display("GEMM_TILED_WIDE_ALL_PASS");
  $finish;
 end
endmodule
