`timescale 1ns/1ps
// Bit-exact Python-to-RTL AXI4 co-verification for sfu_axi_wrapper:
// Verifies real DeiT-Tiny Block-0 LayerNorm (197x192), Softmax (197x197),
// GELU (197x768) plus edge cases (var=0, D=1, L=1, extreme saturation)
// against sfu_fixed.py golden hex vectors with 0-LSB exact match.
module tb_sfu_axi;
 reg aclk = 0; always #5 aclk = ~aclk;
 reg aresetn = 0;

 reg  [5:0]  s_awaddr = 0; reg s_awvalid = 0; wire s_awready;
 reg  [31:0] s_wdata = 0;  reg [3:0] s_wstrb = 4'hF; reg s_wvalid = 0; wire s_wready;
 wire [1:0]  s_bresp;      wire s_bvalid;     reg s_bready = 0;
 reg  [5:0]  s_araddr = 0; reg s_arvalid = 0; wire s_arready;
 wire [31:0] s_rdata;      wire [1:0] s_rresp; wire s_rvalid; reg s_rready = 0;

 wire [0:0]  m_awid; wire [31:0] m_awaddr; wire [7:0] m_awlen; wire [2:0] m_awsize;
 wire [1:0]  m_awburst; wire m_awlock; wire [3:0] m_awcache; wire [2:0] m_awprot; wire [3:0] m_awqos;
 wire m_awvalid; reg m_awready = 1;
 wire [63:0] m_wdata; wire [7:0] m_wstrb; wire m_wlast; wire m_wvalid; reg m_wready = 1;
 reg  [0:0]  m_bid = 0; reg [1:0] m_bresp = 0; reg m_bvalid = 0; wire m_bready;

 wire [0:0]  m_arid; wire [31:0] m_araddr; wire [7:0] m_arlen; wire [2:0] m_arsize;
 wire [1:0]  m_arburst; wire m_arlock; wire [3:0] m_arcache; wire [2:0] m_arprot; wire [3:0] m_arqos;
 wire m_arvalid; reg m_arready = 1;
 reg  [0:0]  m_rid = 0; reg [63:0] m_rdata = 0; reg [1:0] m_rresp = 0; reg m_rlast = 0; reg m_rvalid = 0; wire m_rready;

 sfu_axi_wrapper #(.MAX_LEN(256)) dut (
  .aclk(aclk), .aresetn(aresetn),
  .s_axi_awaddr(s_awaddr), .s_axi_awvalid(s_awvalid), .s_axi_awready(s_awready),
  .s_axi_wdata(s_wdata), .s_axi_wstrb(s_wstrb), .s_axi_wvalid(s_wvalid), .s_axi_wready(s_wready),
  .s_axi_bresp(s_bresp), .s_axi_bvalid(s_bvalid), .s_axi_bready(s_bready),
  .s_axi_araddr(s_araddr), .s_axi_arvalid(s_arvalid), .s_axi_arready(s_arready),
  .s_axi_rdata(s_rdata), .s_axi_rresp(s_rresp), .s_axi_rvalid(s_rvalid), .s_axi_rready(s_rready),
  .m_axi_awid(m_awid), .m_axi_awaddr(m_awaddr), .m_axi_awlen(m_awlen), .m_axi_awsize(m_awsize),
  .m_axi_awburst(m_awburst), .m_axi_awlock(m_awlock), .m_axi_awcache(m_awcache), .m_axi_awprot(m_awprot), .m_axi_awqos(m_awqos),
  .m_axi_awvalid(m_awvalid), .m_axi_awready(m_awready),
  .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb), .m_axi_wlast(m_axi_wlast), .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready),
  .m_axi_bid(m_bid), .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid), .m_axi_bready(m_bready),
  .m_axi_arid(m_arid), .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
  .m_axi_arburst(m_arburst), .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache), .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos),
  .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
  .m_axi_rid(m_rid), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready)
 );

 localparam integer DDR_SIZE = 2 * 1024 * 1024;
 reg [7:0] ddr [0:DDR_SIZE-1];

 reg [15:0] ln_in    [0:197*192-1];
 reg [15:0] ln_gamma [0:191];
 reg [15:0] ln_beta  [0:191];
 reg [15:0] ln_gold  [0:197*192-1];
 reg [15:0] sm_in    [0:197*197-1];
 reg [15:0] sm_gold  [0:197*197-1];
 reg [15:0] ge_in    [0:197*768-1];
 reg [15:0] ge_gold  [0:197*768-1];

 // AXI4-Full Read Responder
 reg rd_act = 0; reg [31:0] rd_cur_addr = 0; reg [7:0] rd_rem = 0; integer k;
 always @(posedge aclk) begin
  if (!aresetn) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_rdata <= 64'd0; rd_act <= 1'b0;
  end else if (!rd_act) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0;
   if (m_arvalid && m_arready) begin
    m_arready <= 1'b0; rd_act <= 1'b1; rd_cur_addr <= m_araddr; rd_rem <= m_arlen;
    for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[m_araddr + k];
    m_rvalid <= 1'b1; m_rlast <= (m_arlen == 8'd0);
   end
  end else if (m_rvalid && m_rready) begin
   if (rd_rem == 8'd0) begin
    rd_act <= 1'b0; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_arready <= 1'b1;
   end else begin
    rd_rem <= rd_rem - 8'd1; rd_cur_addr <= rd_cur_addr + 32'd8;
    for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[rd_cur_addr + 32'd8 + k];
    m_rlast <= (rd_rem == 8'd1);
   end
  end
 end

 // AXI4-Full Write Responder
 reg wr_has_aw = 0, wr_has_w = 0;
 reg [31:0] wr_addr_q = 0; reg [63:0] wr_data_q = 0; reg [7:0] wr_strb_q = 0; integer wbi;
 always @(posedge aclk) begin
  if (!aresetn) begin
   m_awready <= 1'b1; m_wready <= 1'b1; m_bvalid <= 1'b0; wr_has_aw <= 1'b0; wr_has_w <= 1'b0;
  end else begin
   if (m_bvalid && m_bready) m_bvalid <= 1'b0;
   if (m_awvalid && m_awready) begin wr_addr_q <= m_awaddr; wr_has_aw <= 1'b1; m_awready <= 1'b0; end
   if (m_wvalid && m_wready) begin wr_data_q <= m_wdata; wr_strb_q <= m_wstrb; wr_has_w <= 1'b1; m_wready <= 1'b0; end
   if ((wr_has_aw || (m_awvalid && m_awready)) && (wr_has_w || (m_wvalid && m_wready)) && !m_bvalid) begin
    for (wbi = 0; wbi < 8; wbi = wbi + 1) begin
     if (wr_has_w ? wr_strb_q[wbi] : m_wstrb[wbi])
      ddr[(wr_has_aw ? wr_addr_q : m_awaddr) + wbi] <= (wr_has_w ? wr_data_q[8*wbi +: 8] : m_wdata[8*wbi +: 8]);
    end
    wr_has_aw <= 1'b0; wr_has_w <= 1'b0; m_awready <= 1'b1; m_wready <= 1'b1; m_bvalid <= 1'b1;
   end
  end
 end

 task axil_write(input [5:0] addr, input [31:0] data);
  begin
   @(negedge aclk);
   s_awaddr = addr; s_awvalid = 1'b1; s_wdata = data; s_wvalid = 1'b1; s_bready = 1'b1;
   fork
    begin wait(s_awready); @(posedge aclk); #1; s_awvalid = 1'b0; end
    begin wait(s_wready);  @(posedge aclk); #1; s_wvalid  = 1'b0; end
   join
   wait(s_bvalid); @(posedge aclk); #1; s_bready = 1'b0;
  end
 endtask

 task axil_read(input [5:0] addr, output [31:0] data);
  begin
   @(negedge aclk);
   s_araddr = addr; s_arvalid = 1'b1; s_rready = 1'b0;
   wait(s_arready); @(posedge aclk); #1; s_arvalid = 1'b0;
   s_rready = 1'b1;
   wait(s_rvalid); data = s_rdata; @(posedge aclk); #1; s_rready = 1'b0;
  end
 endtask

 task write_u16(input [31:0] byte_addr, input [15:0] val);
  begin
   ddr[byte_addr]     = val[7:0];
   ddr[byte_addr + 1] = val[15:8];
  end
 endtask

 function [15:0] read_u16(input [31:0] byte_addr);
  begin
   read_u16 = {ddr[byte_addr + 1], ddr[byte_addr]};
  end
 endfunction

 task run_sfu_job(
  input [1:0] mode, input [15:0] vec_len, input [15:0] num_rows,
  input [31:0] in_base, input [31:0] out_base, input [31:0] g_base, input [31:0] b_base,
  output [31:0] cyc_out, output [31:0] elems_out
 );
  reg [31:0] st;
  begin
   axil_write(6'h08, {30'd0, mode});
   axil_write(6'h0C, {16'd0, vec_len});
   axil_write(6'h10, {16'd0, num_rows});
   axil_write(6'h14, in_base);
   axil_write(6'h18, out_base);
   axil_write(6'h1C, g_base);
   axil_write(6'h20, b_base);
   axil_write(6'h00, 32'h1);
   st = 0;
   while (!st[1]) axil_read(6'h04, st);
   if (st[2]) $fatal(1, "SFU hardware error bit set! mode=%0d len=%0d rows=%0d", mode, vec_len, num_rows);
   axil_read(6'h24, cyc_out);
   axil_read(6'h2C, elems_out);
  end
 endtask

 integer i;
 reg [31:0] cyc, elems;
 reg [15:0] got, exp;

 localparam [31:0] IN_ADDR  = 32'h0001_0000;
 localparam [31:0] GAM_ADDR = 32'h000A_0002; // Intentionally 2-byte aligned (non-8B aligned)
 localparam [31:0] BET_ADDR = 32'h000B_0004;
 localparam [31:0] OUT_ADDR = 32'h0010_0006; // Intentionally 2-byte aligned (non-8B aligned)

 initial begin
  $readmemh("sfu_ln_in.hex",    ln_in);
  $readmemh("sfu_ln_gamma.hex", ln_gamma);
  $readmemh("sfu_ln_beta.hex",  ln_beta);
  $readmemh("sfu_ln_gold.hex",  ln_gold);
  $readmemh("sfu_sm_in.hex",    sm_in);
  $readmemh("sfu_sm_gold.hex",  sm_gold);
  $readmemh("sfu_ge_in.hex",    ge_in);
  $readmemh("sfu_ge_gold.hex",  ge_gold);

  repeat(5) @(negedge aclk); aresetn = 1'b1;

  // Case 1: Real DeiT-Tiny Block-0 LayerNorm (197 x 192 = 37,824 elems)
  for (i = 0; i < 192; i = i + 1) begin
   write_u16(GAM_ADDR + 2*i, ln_gamma[i]);
   write_u16(BET_ADDR + 2*i, ln_beta[i]);
  end
  for (i = 0; i < 197*192; i = i + 1) write_u16(IN_ADDR + 2*i, ln_in[i]);
  run_sfu_job(2'd2, 16'd192, 16'd197, IN_ADDR, OUT_ADDR, GAM_ADDR, BET_ADDR, cyc, elems);
  for (i = 0; i < 197*192; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = ln_gold[i];
   if (got !== exp) $fatal(1, "LayerNorm mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end
  $display("SFU_AXI_PASS layernorm rows=197 len=192 elems=%0d cycles=%0d", elems, cyc);

  // Case 2: Real DeiT-Tiny Block-0 Softmax (197 x 197 = 38,809 elems, prime odd stride)
  for (i = 0; i < 197*197; i = i + 1) write_u16(IN_ADDR + 2*i, sm_in[i]);
  run_sfu_job(2'd1, 16'd197, 16'd197, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, elems);
  for (i = 0; i < 197*197; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = sm_gold[i];
   if (got !== exp) $fatal(1, "Softmax mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end
  $display("SFU_AXI_PASS softmax rows=197 len=197 elems=%0d cycles=%0d", elems, cyc);

  // Case 3: Real DeiT-Tiny Block-0 GELU (197 x 768 = 151,296 elems)
  for (i = 0; i < 197*768; i = i + 1) write_u16(IN_ADDR + 2*i, ge_in[i]);
  run_sfu_job(2'd0, 16'd768, 16'd197, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, elems);
  for (i = 0; i < 197*768; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = ge_gold[i];
   if (got !== exp) $fatal(1, "GELU mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end
  $display("SFU_AXI_PASS gelu rows=197 len=768 elems=%0d cycles=%0d", elems, cyc);

  // Case 4: Edge cases (constant-row LN -> beta; L=1 Softmax -> 32768; GELU extreme saturation)
  for (i = 0; i < 192; i = i + 1) begin
   write_u16(IN_ADDR  + 2*i, 16'd1234);
   write_u16(GAM_ADDR + 2*i, 16'd256);
   write_u16(BET_ADDR + 2*i, -16'sd321);
  end
  run_sfu_job(2'd2, 16'd192, 16'd1, IN_ADDR, OUT_ADDR, GAM_ADDR, BET_ADDR, cyc, elems);
  for (i = 0; i < 192; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i);
   if (got !== 16'hFEBF) $fatal(1, "Const LN mismatch idx=%0d got=0x%04x exp=0xFEBF", i, got);
  end

  write_u16(IN_ADDR, -16'sd12345);
  run_sfu_job(2'd1, 16'd1, 16'd1, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, elems);
  if (read_u16(OUT_ADDR) !== 16'h8000) $fatal(1, "L=1 Softmax mismatch got=0x%04x", read_u16(OUT_ADDR));

  write_u16(IN_ADDR + 0, 16'h8000); // -32768 -> 0
  write_u16(IN_ADDR + 2, 16'h0000); // 0 -> 0
  write_u16(IN_ADDR + 4, 16'h7FFF); // 32767 -> 32767
  run_sfu_job(2'd0, 16'd3, 16'd1, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, elems);
  if (read_u16(OUT_ADDR + 0) !== 16'h0000 || read_u16(OUT_ADDR + 2) !== 16'h0000 || read_u16(OUT_ADDR + 4) !== 16'h7FFF)
   $fatal(1, "GELU edge mismatch");

  $display("SFU_AXI_PASS edges rows=1 len=edge elems=196 cycles=%0d", cyc);
  $display("SFU_AXI_ALL_PASS");
  $finish;
 end
 initial begin #200_000_000; $fatal(1, "tb_sfu_axi timeout"); end
endmodule
