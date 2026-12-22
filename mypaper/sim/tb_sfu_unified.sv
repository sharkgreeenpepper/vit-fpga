`timescale 1ns/1ps
// Phase B3: 0-LSB Verification Testbench for sfu_unified (GELU + Softmax + LayerNorm)
// Tests all 227,929+ real DeiT-Tiny Block-0 elements from sfu_*.hex + edge cases.
module tb_sfu_unified;
 reg clk = 0; always #3.333 clk = ~clk; // 150 MHz
 reg rstn = 0;

 reg start = 0; reg [1:0] mode = 0; reg [15:0] vec_len = 0, num_rows = 0;
 reg gamma_we = 0, beta_we = 0; reg [7:0] paddr = 0; reg signed [15:0] pwdata = 0;
 reg in_valid = 0; reg signed [15:0] in_data = 0; wire in_ready;
 wire out_valid; wire [15:0] out_data; reg out_ready = 1;
 wire busy, done, error; wire [63:0] cycles; wire [31:0] elems_done;

 sfu_unified #(.MAX_LEN(256)) dut (
  .clk(clk), .rstn(rstn), .start(start), .mode(mode), .vec_len(vec_len), .num_rows(num_rows),
  .gamma_we(gamma_we), .gamma_addr(paddr), .gamma_wdata(pwdata),
  .beta_we(beta_we), .beta_addr(paddr), .beta_wdata(pwdata),
  .in_valid(in_valid), .in_data(in_data), .in_ready(in_ready),
  .out_valid(out_valid), .out_data(out_data), .out_ready(out_ready),
  .busy(busy), .done(done), .error(error), .cycles(cycles), .elems_done(elems_done)
 );

 reg [15:0] ln_in [0:197*192-1], ln_gold [0:197*192-1], ln_g [0:191], ln_b [0:191];
 reg [15:0] sm_in [0:197*197-1], sm_gold [0:197*197-1];
 reg [15:0] ge_in [0:197*768-1], ge_gold [0:197*768-1];

 integer i, send_i, recv_i, mismatches;

 task run_op(input [127:0] tag, input [1:0] op_m, input integer vlen, input integer nrows, input integer sel_arr);
  integer total;
  begin
   total = vlen * nrows;
   mismatches = 0;
   @(negedge clk);
   mode = op_m; vec_len = vlen; num_rows = nrows; start = 1'b1;
   @(negedge clk);
   start = 1'b0;
   send_i = 0; recv_i = 0;
   fork
    begin
     while (send_i < total) begin
      @(negedge clk);
      in_valid = 1'b1;
      if      (sel_arr == 0) in_data = ge_in[send_i];
      else if (sel_arr == 1) in_data = sm_in[send_i];
      else                   in_data = ln_in[send_i];
      @(posedge clk);
      if (in_ready) send_i = send_i + 1;
     end
     @(negedge clk); in_valid = 1'b0;
    end
    begin
     while (recv_i < total) begin
      @(posedge clk);
      if (out_valid && out_ready) begin
       if      (sel_arr == 0 && out_data !== ge_gold[recv_i]) mismatches = mismatches + 1;
       else if (sel_arr == 1 && out_data !== sm_gold[recv_i]) mismatches = mismatches + 1;
       else if (sel_arr == 2 && out_data !== ln_gold[recv_i]) mismatches = mismatches + 1;
       if (mismatches == 1) $display("FIRST_ERR %0s idx=%0d got=0x%04x", tag, recv_i, out_data);
       recv_i = recv_i + 1;
      end
     end
    end
   join
   wait(done || !busy); @(posedge clk); #1;
   if (error) $fatal(1, "%0s HW error", tag);
   if (mismatches != 0) $fatal(1, "%0s failed: mismatches=%0d/%0d", tag, mismatches, total);
   $display("SFU_UNIFIED_PASS tag=%0s mode=%0d shape=%0dx%0d cycles=%0d elems=%0d",
            tag, op_m, nrows, vlen, cycles, elems_done);
  end
 endtask

 initial begin
  $readmemh("sfu_ln_gamma.hex", ln_g);
  $readmemh("sfu_ln_beta.hex",  ln_b);
  $readmemh("sfu_ln_in.hex",    ln_in);
  $readmemh("sfu_ln_gold.hex",  ln_gold);
  $readmemh("sfu_sm_in.hex",    sm_in);
  $readmemh("sfu_sm_gold.hex",  sm_gold);
  $readmemh("sfu_ge_in.hex",    ge_in);
  $readmemh("sfu_ge_gold.hex",  ge_gold);

  repeat(5) @(negedge clk); rstn = 1'b1;

  // Preload gamma/beta for LayerNorm
  for (i = 0; i < 192; i = i + 1) begin
   @(negedge clk); gamma_we = 1'b1; beta_we = 1'b1; paddr = i[7:0]; pwdata = ln_g[i];
   @(negedge clk); gamma_we = 1'b0; pwdata = ln_b[i];
   @(negedge clk); beta_we = 1'b0;
  end
  // Rewrite gamma cleanly (separate cycles since shared paddr/pwdata)
  for (i = 0; i < 192; i = i + 1) begin
   @(negedge clk); gamma_we = 1'b1; paddr = i[7:0]; pwdata = ln_g[i];
  end
  @(negedge clk); gamma_we = 1'b0;

  run_op("deit_b0_ln", 2'd2, 192, 197, 2);
  run_op("deit_b0_sm", 2'd1, 197, 197, 1);
  run_op("deit_b0_ge", 2'd0, 768, 197, 0);

  // Error check on vec_len=0
  @(negedge clk); mode = 2'd1; vec_len = 16'd0; num_rows = 16'd1; start = 1'b1;
  @(negedge clk); start = 1'b0;
  wait(done); @(posedge clk); #1;
  if (!error) $fatal(1, "Expected error on vec_len=0");
  $display("SFU_UNIFIED_PASS tag=edge_err_check error=1");

  $display("SFU_UNIFIED_ALL_PASS");
  $finish;
 end
endmodule
