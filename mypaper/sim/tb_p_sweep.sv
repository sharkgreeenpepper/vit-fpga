`timescale 1ns/1ps
// Parameterized P-sweep testbench for gemm_tiled_wide (MAX_TM=32, MAX_TK=32, MAX_TN=64, P=8/16/32/64).
module tb_p_sweep;
 parameter integer MAX_TM     = 32;
 parameter integer MAX_TK     = 32;
 parameter integer MAX_TN     = 64;
 parameter integer P          = 64;
 parameter integer BEAT_BYTES = 8;

 reg clk = 0; always #5 clk = ~clk;
 reg rstn = 0, start = 0;
 reg [15:0] M = 0, K = 0, N = 0;
 reg [7:0]  cfg_tm = 32, cfg_tk = 32, cfg_tn = 64;

 wire mem_req_valid, mem_req_sel;
 wire [31:0] mem_req_addr;
 wire [3:0]  mem_req_len;
 reg  mem_req_ready = 1, mem_rsp_valid = 0;
 reg  [8*BEAT_BYTES-1:0] mem_rsp_data = 0;

 wire out_valid, out_last;
 reg  out_ready = 1;
 wire signed [31:0] out_data;
 wire [15:0] out_row, out_col;
 wire busy, done, error;
 wire [63:0] cycles, load_busy, comp_busy, drain_busy, overlap_cyc, bytes_read_a, bytes_read_b;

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
  integer v; begin v = ((idx * 17) % 256) - 128; av = v[7:0]; end
 endfunction
 function automatic signed [7:0] bv(input integer idx);
  integer v; begin v = ((idx * 29) % 256) - 128; bv = v[7:0]; end
 endfunction
 function automatic signed [63:0] gold(input integer r, input integer c, input integer k_dim, input integer n_dim);
  integer q; reg signed [63:0] s;
  begin
   s = 64'sd0;
   for (q = 0; q < k_dim; q = q + 1) s = s + ($signed(av(r*k_dim+q)) * $signed(bv(q*n_dim+c)));
   gold = s;
  end
 endfunction

 integer mem_div = 1, mem_lat = 1, div_cnt = 0;
 reg [15:0] pipe_v;
 reg [8*BEAT_BYTES-1:0] pipe_d [0:15];
 integer s, bi;
 reg [8*BEAT_BYTES-1:0] cur_beat;
 always @(*) mem_req_ready = (div_cnt == 0);

 always @(posedge clk) begin
  if (!rstn) begin
   div_cnt <= 0; pipe_v <= 0; mem_rsp_valid <= 0; mem_rsp_data <= 0;
   for (s = 0; s < 16; s = s + 1) pipe_d[s] <= 0;
  end else begin
   if (div_cnt + 1 >= mem_div) div_cnt <= 0; else div_cnt <= div_cnt + 1;
   for (s = 15; s > 0; s = s - 1) begin pipe_v[s] <= pipe_v[s-1]; pipe_d[s] <= pipe_d[s-1]; end
   if (mem_req_valid && mem_req_ready) begin
    cur_beat = 0;
    for (bi = 0; bi < BEAT_BYTES; bi = bi + 1) if (bi < mem_req_len) begin
     if (!mem_req_sel) cur_beat[8*bi +: 8] = av(mem_req_addr + bi);
     else cur_beat[8*bi +: 8] = bv(mem_req_addr + bi);
    end
    pipe_v[0] <= 1'b1; pipe_d[0] <= cur_beat;
   end else begin
    pipe_v[0] <= 1'b0; pipe_d[0] <= 0;
   end
   mem_rsp_valid <= pipe_v[mem_lat - 1];
   mem_rsp_data  <= pipe_d[mem_lat - 1];
  end
 end

 task run_case(input integer m_i, input integer k_i, input integer n_i,
               input integer tm_i, input integer tk_i, input integer tn_i,
               input integer div_i, input integer lat_i, input string tag);
  reg signed [63:0] exp_val;
  integer recv_cnt;
  begin
   repeat(20) @(negedge clk);
   M = m_i[15:0]; K = k_i[15:0]; N = n_i[15:0];
   cfg_tm = tm_i[7:0]; cfg_tk = tk_i[7:0]; cfg_tn = tn_i[7:0];
   mem_div = div_i; mem_lat = lat_i; recv_cnt = 0;
   @(negedge clk); start = 1'b1; @(negedge clk); start = 1'b0;
   while (!done) begin
    @(posedge clk);
    if (out_valid && out_ready) begin
     exp_val = gold(out_row, out_col, k_i, n_i);
     if ($signed(out_data) !== exp_val[31:0])
      $fatal(1, "[P=%0d %s] Mismatch (%0d,%0d) got=%0d exp=%0d", P, tag, out_row, out_col, $signed(out_data), exp_val[31:0]);
     recv_cnt = recv_cnt + 1;
    end
   end
   if (error || recv_cnt != m_i * n_i) $fatal(1, "[P=%0d %s] err/cnt fail", P, tag);
   $display("PSWEEP_PASS P=%0d tag=%s M=%0d K=%0d N=%0d T=%0dx%0dx%0d BW=%0d LAT=%0d cycles=%0d load=%0d comp=%0d drain=%0d overlap=%0d bytesA=%0d bytesB=%0d",
            P, tag, m_i, k_i, n_i, tm_i, tk_i, tn_i, BEAT_BYTES/div_i, lat_i,
            cycles, load_busy, comp_busy, drain_busy, overlap_cyc, bytes_read_a, bytes_read_b);
  end
 endtask

 initial begin
  repeat(4) @(negedge clk); rstn = 1'b1;
  run_case(197, 64, 197, 32, 32, 64, 2, 4, "qk_bw4_l4");
  run_case(197, 64, 197, 32, 32, 64, 4, 4, "qk_bw2_l4");
  run_case(197, 197, 64, 32, 32, 64, 2, 4, "av_bw4_l4");
  run_case(197, 197, 64, 32, 32, 64, 4, 4, "av_bw2_l4");
  $display("PSWEEP_DONE P=%0d", P);
  $finish;
 end
endmodule
