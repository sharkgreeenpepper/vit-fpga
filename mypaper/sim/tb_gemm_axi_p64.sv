`timescale 1ns/1ps
// Bit-exact Python-to-RTL AXI4 co-verification for P=64 gemm_axi_wrapper:
// Loads real quantized DeiT-Tiny Block-0 attn_qk (197x64x197) INT8 inputs and INT32 golden
// exported by vit_z7035/deit_tiny_quant.py, runs via AXI4-Lite + 64-bit AXI4-Full DDR,
// and verifies 0-LSB match across all 38,809 INT32 outputs.
module tb_gemm_axi_p64;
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

 gemm_axi_wrapper #(
  .MAX_TM(32), .MAX_TK(32), .MAX_TN(64), .P(64), .BEAT_BYTES(8)
 ) dut (
  .aclk(aclk), .aresetn(aresetn),
  .s_axi_awaddr(s_awaddr), .s_axi_awvalid(s_awvalid), .s_axi_awready(s_awready),
  .s_axi_wdata(s_wdata), .s_axi_wstrb(s_wstrb), .s_axi_wvalid(s_wvalid), .s_axi_wready(s_wready),
  .s_axi_bresp(s_bresp), .s_axi_bvalid(s_bvalid), .s_axi_bready(s_bready),
  .s_axi_araddr(s_araddr), .s_axi_arvalid(s_arvalid), .s_axi_arready(s_arready),
  .s_axi_rdata(s_rdata), .s_axi_rresp(s_rresp), .s_axi_rvalid(s_rvalid), .s_axi_rready(s_rready),
  .m_axi_awid(m_awid), .m_axi_awaddr(m_awaddr), .m_axi_awlen(m_awlen), .m_axi_awsize(m_awsize),
  .m_axi_awburst(m_awburst), .m_axi_awlock(m_awlock), .m_axi_awcache(m_awcache), .m_axi_awprot(m_awprot), .m_axi_awqos(m_awqos),
  .m_axi_awvalid(m_awvalid), .m_axi_awready(m_awready),
  .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb), .m_axi_wlast(m_wlast), .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready),
  .m_axi_bid(m_bid), .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid), .m_axi_bready(m_bready),
  .m_axi_arid(m_arid), .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
  .m_axi_arburst(m_arburst), .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache), .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos),
  .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
  .m_axi_rid(m_rid), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready)
 );

 localparam integer DDR_SIZE = 1024 * 1024;
 reg [7:0]  ddr [0:DDR_SIZE-1];
 reg [7:0]  vec_a [0:197*64-1];
 reg [7:0]  vec_b [0:64*197-1];
 reg [31:0] vec_c [0:197*197-1];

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

 integer i;
 reg [31:0] st, cyc_lo, ld_lo, cp_lo, ov_lo, ba_lo, bb_lo;
 reg [31:0] got_val, exp_val;
 localparam [31:0] A_BASE = 32'h0001_0000;
 localparam [31:0] B_BASE = 32'h0002_0000;
 localparam [31:0] C_BASE = 32'h0004_0000;

 initial begin
  $readmemh("deit_b0_qk_a.hex", vec_a);
  $readmemh("deit_b0_qk_b.hex", vec_b);
  $readmemh("deit_b0_qk_c.hex", vec_c);

  for (i = 0; i < 197 * 64; i = i + 1) ddr[A_BASE + i] = vec_a[i];
  for (i = 0; i < 64 * 197; i = i + 1) ddr[B_BASE + i] = vec_b[i];
  for (i = 0; i < 197 * 197 * 4; i = i + 1) ddr[C_BASE + i] = 8'hAA;

  repeat(5) @(negedge aclk); aresetn = 1'b1;

  axil_write(6'h08, 197);
  axil_write(6'h0C, 64);
  axil_write(6'h10, 197);
  axil_write(6'h14, {8'd0, 8'd64, 8'd32, 8'd32}); // tm=32, tk=32, tn=64
  axil_write(6'h18, A_BASE);
  axil_write(6'h1C, B_BASE);
  axil_write(6'h20, C_BASE);
  axil_write(6'h00, 32'h1);

  st = 0;
  while (!st[1]) axil_read(6'h04, st);
  if (st[2]) $fatal(1, "Hardware error bit set");

  axil_read(6'h24, cyc_lo);
  axil_read(6'h2C, ld_lo);
  axil_read(6'h30, cp_lo);
  axil_read(6'h34, ov_lo);
  axil_read(6'h38, ba_lo);
  axil_read(6'h3C, bb_lo);

  for (i = 0; i < 197 * 197; i = i + 1) begin
   got_val = {ddr[C_BASE + 4*i + 3], ddr[C_BASE + 4*i + 2], ddr[C_BASE + 4*i + 1], ddr[C_BASE + 4*i]};
   exp_val = vec_c[i];
   if (got_val !== exp_val)
    $fatal(1, "Python-RTL mismatch idx=%0d got=0x%08x exp=0x%08x", i, got_val, exp_val);
  end

  $display("AXI_P64_DEIT_PASS M=197 K=64 N=197 T=32x32x64 P=64 elements=%0d cycles=%0d load=%0d comp=%0d overlap=%0d bytesA=%0d bytesB=%0d",
           197*197, cyc_lo, ld_lo, cp_lo, ov_lo, ba_lo, bb_lo);
  $finish;
 end
 initial begin #100_000_000; $fatal(1, "tb_gemm_axi_p64 timeout"); end
endmodule
