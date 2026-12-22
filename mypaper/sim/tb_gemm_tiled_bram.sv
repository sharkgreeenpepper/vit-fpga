`timescale 1ns/1ps
// Phase B2: 0-LSB Verification Testbench for gemm_tiled_bram (P=64, 64x32x64 AND P=128, 32x32x128)
module tb_gemm_tiled_bram;
 reg clk = 0; always #2.5 clk = ~clk; // 200 MHz
 reg rstn = 0;

 // Instance 1: P=64, MAX_TM=64, MAX_TK=32, MAX_TN=64
 reg s1 = 0; reg [15:0] M1=0, K1=0, N1=0; reg [7:0] tm1=0, tk1=0, tn1=0;
 wire rq_v1, rq_s1; wire [31:0] rq_a1; wire [3:0] rq_l1; reg rs_v1=0; reg [63:0] rs_d1=0;
 wire ov1, ol1, b1, d1, e1; reg or1=1; wire signed [31:0] od1; wire [15:0] owr1, owc1;
 wire [63:0] cyc1, ld1, cp1, dr1, ovlp1, ba1, bb1;

 gemm_tiled_bram #(.MAX_TM(64), .MAX_TK(32), .MAX_TN(64), .P(64), .BEAT_BYTES(8)) dut64 (
  .clk(clk), .rstn(rstn), .start(s1), .M(M1), .K(K1), .N(N1), .cfg_tm(tm1), .cfg_tk(tk1), .cfg_tn(tn1),
  .mem_req_valid(rq_v1), .mem_req_ready(1'b1), .mem_req_sel(rq_s1), .mem_req_addr(rq_a1), .mem_req_len(rq_l1),
  .mem_rsp_valid(rs_v1), .mem_rsp_data(rs_d1),
  .out_valid(ov1), .out_ready(or1), .out_data(od1), .out_row(owr1), .out_col(owc1), .out_last(ol1),
  .busy(b1), .done(d1), .error(e1),
  .cycles(cyc1), .load_busy_cycles(ld1), .comp_busy_cycles(cp1), .drain_busy_cycles(dr1), .overlap_cycles(ovlp1),
  .bytes_read_a(ba1), .bytes_read_b(bb1)
 );

 // Instance 2: P=128, MAX_TM=32, MAX_TK=32, MAX_TN=128
 reg s2 = 0; reg [15:0] M2=0, K2=0, N2=0; reg [7:0] tm2=0, tk2=0, tn2=0;
 wire rq_v2, rq_s2; wire [31:0] rq_a2; wire [3:0] rq_l2; reg rs_v2=0; reg [63:0] rs_d2=0;
 wire ov2, ol2, b2, d2, e2; reg or2=1; wire signed [31:0] od2; wire [15:0] owr2, owc2;
 wire [63:0] cyc2, ld2, cp2, dr2, ovlp2, ba2, bb2;

 gemm_tiled_bram #(.MAX_TM(32), .MAX_TK(32), .MAX_TN(128), .P(128), .BEAT_BYTES(8)) dut128 (
  .clk(clk), .rstn(rstn), .start(s2), .M(M2), .K(K2), .N(N2), .cfg_tm(tm2), .cfg_tk(tk2), .cfg_tn(tn2),
  .mem_req_valid(rq_v2), .mem_req_ready(1'b1), .mem_req_sel(rq_s2), .mem_req_addr(rq_a2), .mem_req_len(rq_l2),
  .mem_rsp_valid(rs_v2), .mem_rsp_data(rs_d2),
  .out_valid(ov2), .out_ready(or2), .out_data(od2), .out_row(owr2), .out_col(owc2), .out_last(ol2),
  .busy(b2), .done(d2), .error(e2),
  .cycles(cyc2), .load_busy_cycles(ld2), .comp_busy_cycles(cp2), .drain_busy_cycles(dr2), .overlap_cycles(ovlp2),
  .bytes_read_a(ba2), .bytes_read_b(bb2)
 );

 reg [7:0] mem_a [0:65535];
 reg [7:0] mem_b [0:65535];
 reg [31:0] out_c [0:197*197-1];

 function automatic signed [7:0] av(input integer idx);
  integer v; begin v = ((idx * 17 + 5) % 255) - 127; av = v[7:0]; end
 endfunction
 function automatic signed [7:0] bv(input integer idx);
  integer v; begin v = ((idx * 29 + 11) % 255) - 127; bv = v[7:0]; end
 endfunction

 // 1-cycle pipelined read responder for both DUTs
 integer bi;
 always @(posedge clk) begin
  if (!rstn) begin
   rs_v1 <= 1'b0; rs_d1 <= 64'd0;
   rs_v2 <= 1'b0; rs_d2 <= 64'd0;
  end else begin
   rs_v1 <= rq_v1;
   if (rq_v1) begin
    for (bi = 0; bi < 8; bi = bi + 1) begin
     if (bi < rq_l1) rs_d1[8*bi +: 8] <= rq_s1 ? mem_b[rq_a1 + bi] : mem_a[rq_a1 + bi];
     else            rs_d1[8*bi +: 8] <= 8'd0;
    end
   end
   rs_v2 <= rq_v2;
   if (rq_v2) begin
    for (bi = 0; bi < 8; bi = bi + 1) begin
     if (bi < rq_l2) rs_d2[8*bi +: 8] <= rq_s2 ? mem_b[rq_a2 + bi] : mem_a[rq_a2 + bi];
     else            rs_d2[8*bi +: 8] <= 8'd0;
    end
   end
  end
 end

 integer cnt1 = 0, cnt2 = 0;
 always @(posedge clk) begin
  if (ov1 && or1) begin
   out_c[owr1 * N1 + owc1] <= od1;
   cnt1 <= cnt1 + 1;
  end
  if (ov2 && or2) begin
   out_c[owr2 * N2 + owc2] <= od2;
   cnt2 <= cnt2 + 1;
  end
 end

 task check_golden(input [127:0] tag, input integer m, input integer k, input integer n, input integer got_cnt);
  integer r, c, q; reg signed [63:0] g;
  begin
   if (got_cnt !== m * n) $fatal(1, "%0s count mismatch: got=%0d exp=%0d", tag, got_cnt, m*n);
   for (r = 0; r < m; r = r + 1) begin
    for (c = 0; c < n; c = c + 1) begin
     g = 64'sd0;
     for (q = 0; q < k; q = q + 1) g = g + ($signed(av(r*k+q)) * $signed(bv(q*n+c)));
     if ($signed(out_c[r*n+c]) !== g[31:0])
      $fatal(1, "%0s 0-LSB mismatch (%0d,%0d): got=%0d exp=%0d", tag, r, c, $signed(out_c[r*n+c]), g[31:0]);
    end
   end
  end
 endtask

 task run_p64(input [127:0] tag, input integer m, input integer k, input integer n, input integer tm, input integer tk, input integer tn);
  integer i, t;
  begin
   for (i = 0; i < m*k; i = i + 1) mem_a[i] = av(i);
   for (i = 0; i < k*n; i = i + 1) mem_b[i] = bv(i);
   for (i = 0; i < m*n; i = i + 1) out_c[i] = 32'hDEAD_BEEF;
   cnt1 = 0;
   @(negedge clk); M1 = m; K1 = k; N1 = n; tm1 = tm; tk1 = tk; tn1 = tn; s1 = 1'b1;
   @(negedge clk); s1 = 1'b0;
   t = 0;
   while (!d1 && t < 200000) begin
    @(posedge clk);
    t = t + 1;
   end
   if (!d1) $fatal(1, "%0s timeout after %0d cycles (busy=%0d ld_k0=%0d cnt=%0d)", tag, t, b1, dut64.ld_k0, cnt1);
   #1;
   if (e1) $fatal(1, "%0s error asserted", tag);
   check_golden(tag, m, k, n, cnt1);
   $display("BRAM_GEMM_PASS tag=%0s P=64 M=%0d K=%0d N=%0d T=%0dx%0dx%0d cycles=%0d load=%0d comp=%0d drain=%0d overlap=%0d",
            tag, m, k, n, tm, tk, tn, cyc1, ld1, cp1, dr1, ovlp1);
  end
 endtask

 task run_p128(input [127:0] tag, input integer m, input integer k, input integer n, input integer tm, input integer tk, input integer tn);
  integer i, t;
  begin
   for (i = 0; i < m*k; i = i + 1) mem_a[i] = av(i);
   for (i = 0; i < k*n; i = i + 1) mem_b[i] = bv(i);
   for (i = 0; i < m*n; i = i + 1) out_c[i] = 32'hDEAD_BEEF;
   cnt2 = 0;
   @(negedge clk); M2 = m; K2 = k; N2 = n; tm2 = tm; tk2 = tk; tn2 = tn; s2 = 1'b1;
   @(negedge clk); s2 = 1'b0;
   t = 0;
   while (!d2 && t < 200000) begin
    @(posedge clk);
    t = t + 1;
   end
   if (!d2) $fatal(1, "%0s timeout after %0d cycles (busy=%0d ld_k0=%0d cnt=%0d)", tag, t, b2, dut128.ld_k0, cnt2);
   #1;
   if (e2) $fatal(1, "%0s error asserted", tag);
   check_golden(tag, m, k, n, cnt2);
   $display("BRAM_GEMM_PASS tag=%0s P=128 M=%0d K=%0d N=%0d T=%0dx%0dx%0d cycles=%0d load=%0d comp=%0d drain=%0d overlap=%0d",
            tag, m, k, n, tm, tk, tn, cyc2, ld2, cp2, dr2, ovlp2);
  end
 endtask

 initial begin
  // Wait past Xilinx unisims_ver glbl.GSR (100 ns) before releasing rstn
  repeat(25) @(negedge clk); rstn = 1'b1;
  run_p64("p64_edge_1x1x1",    1,  1,   1, 64, 32, 64);
  run_p64("p64_wrap_1x65535x1", 1, 65535, 1, 64, 32, 64);
  run_p64("p64_odd_17x33x65", 17, 33,  65, 16, 16, 64);
  run_p64("p64_qk_197x64x197",197, 64, 197, 64, 32, 64);
  run_p128("p128_edge_1x1x1",    1,  1,   1, 32, 32, 128);
  run_p128("p128_odd_19x37x129",19, 37, 129, 16, 32, 128);
  run_p128("p128_qk_197x64x197",197, 64, 197, 32, 32, 128);
  // Test backpressure on P=64 drain
  or1 = 1'b0;
  fork
   run_p64("p64_bp_19x33x70", 19, 33, 70, 32, 16, 64);
   begin
    integer t;
    for (t = 0; t < 2000; t = t + 1) begin
     @(negedge clk);
     or1 = (t % 3 == 0);
    end
    or1 = 1'b1;
   end
  join
  $display("BRAM_GEMM_ALL_PASS");
  $finish;
 end
endmodule
