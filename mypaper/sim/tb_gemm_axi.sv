`timescale 1ns/1ps
// End-to-end AXI4-Lite + AXI4-Full 64-bit DDR testbench for gemm_axi_wrapper.
// Verifies unaligned DDR addresses, prime DeiT-Tiny shapes (197x64x197, 1x192x1000),
// byte-strobed INT32 DDR writes, and hardware register/counter readback.
module tb_gemm_axi;
 reg aclk = 0;
 always #5 aclk = ~aclk;
 reg aresetn = 0;

 // AXI4-Lite Control
 reg  [5:0]  s_awaddr = 0; reg s_awvalid = 0; wire s_awready;
 reg  [31:0] s_wdata = 0;  reg [3:0] s_wstrb = 4'hF; reg s_wvalid = 0; wire s_wready;
 wire [1:0]  s_bresp;      wire s_bvalid;     reg s_bready = 0;
 reg  [5:0]  s_araddr = 0; reg s_arvalid = 0; wire s_arready;
 wire [31:0] s_rdata;      wire [1:0] s_rresp; wire s_rvalid; reg s_rready = 0;

 // AXI4-Full 64-bit Master
 wire [0:0]  m_awid; wire [31:0] m_awaddr; wire [7:0] m_awlen; wire [2:0] m_awsize;
 wire [1:0]  m_awburst; wire m_awlock; wire [3:0] m_awcache; wire [2:0] m_awprot; wire [3:0] m_awqos;
 wire m_awvalid; reg m_awready = 1;
 wire [63:0] m_wdata; wire [7:0] m_wstrb; wire m_wlast; wire m_wvalid; reg m_wready = 1;
 reg  [0:0]  m_bid = 0; reg [1:0] m_bresp = 0; reg m_bvalid = 0; wire m_bready;

 wire [0:0]  m_arid; wire [31:0] m_araddr; wire [7:0] m_arlen; wire [2:0] m_arsize;
 wire [1:0]  m_arburst; wire m_arlock; wire [3:0] m_arcache; wire [2:0] m_arprot; wire [3:0] m_arqos;
 wire m_arvalid; reg m_arready = 1;
 reg  [0:0]  m_rid = 0; reg [63:0] m_rdata = 0; reg [1:0] m_rresp = 0; reg m_rlast = 0; reg m_rvalid = 0; wire m_rready;

 gemm_axi_wrapper dut (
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

 // 1 MB byte-addressed behavioral DDR3
 localparam integer DDR_SIZE = 1024 * 1024;
 reg [7:0] ddr [0:DDR_SIZE-1];

 // AXI4-Full Read Responder (supports 1- or 2-beat INCR bursts)
 reg        rd_act = 0;
 reg [31:0] rd_cur_addr = 0;
 reg [7:0]  rd_rem = 0;
 integer    k;

 always @(posedge aclk) begin
  if (!aresetn) begin
   m_arready <= 1'b1;
   m_rvalid  <= 1'b0;
   m_rlast   <= 1'b0;
   m_rdata   <= 64'd0;
   rd_act    <= 1'b0;
  end else begin
   if (!rd_act) begin
    m_arready <= 1'b1;
    m_rvalid  <= 1'b0;
    if (m_arvalid && m_arready) begin
     m_arready   <= 1'b0;
     rd_act      <= 1'b1;
     rd_cur_addr <= m_araddr;
     rd_rem      <= m_arlen;
     for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[m_araddr + k];
     m_rvalid    <= 1'b1;
     m_rlast     <= (m_arlen == 8'd0);
    end
   end else if (m_rvalid && m_rready) begin
    if (rd_rem == 8'd0) begin
     rd_act    <= 1'b0;
     m_rvalid  <= 1'b0;
     m_rlast   <= 1'b0;
     m_arready <= 1'b1;
    end else begin
     rd_rem      <= rd_rem - 8'd1;
     rd_cur_addr <= rd_cur_addr + 32'd8;
     for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[rd_cur_addr + 32'd8 + k];
     m_rlast     <= (rd_rem == 8'd1);
    end
   end
  end
 end

 // AXI4-Full Write Responder (single-beat byte-strobed writes)
 reg        wr_has_aw = 0, wr_has_w = 0;
 reg [31:0] wr_addr_q = 0;
 reg [63:0] wr_data_q = 0;
 reg [7:0]  wr_strb_q = 0;
 integer    wbi;

 always @(posedge aclk) begin
  if (!aresetn) begin
   m_awready <= 1'b1;
   m_wready  <= 1'b1;
   m_bvalid  <= 1'b0;
   wr_has_aw <= 1'b0;
   wr_has_w  <= 1'b0;
  end else begin
   if (m_bvalid && m_bready) m_bvalid <= 1'b0;

   if (m_awvalid && m_awready) begin
    wr_addr_q <= m_awaddr;
    wr_has_aw <= 1'b1;
    m_awready <= 1'b0;
   end
   if (m_wvalid && m_wready) begin
    wr_data_q <= m_wdata;
    wr_strb_q <= m_wstrb;
    wr_has_w  <= 1'b1;
    m_wready  <= 1'b0;
   end

   if ((wr_has_aw || (m_awvalid && m_awready)) &&
       (wr_has_w  || (m_wvalid  && m_wready))  && !m_bvalid) begin
    for (wbi = 0; wbi < 8; wbi = wbi + 1) begin
     if ((wr_has_w ? wr_strb_q[wbi] : m_wstrb[wbi])) begin
      ddr[(wr_has_aw ? wr_addr_q : m_awaddr) + wbi] <= (wr_has_w ? wr_data_q[8*wbi +: 8] : m_wdata[8*wbi +: 8]);
     end
    end
    wr_has_aw <= 1'b0;
    wr_has_w  <= 1'b0;
    m_awready <= 1'b1;
    m_wready  <= 1'b1;
    m_bvalid  <= 1'b1;
   end
  end
 end

 // AXI-Lite helper tasks
 task axil_write(input [5:0] addr, input [31:0] data);
  begin
   @(negedge aclk);
   s_awaddr = addr; s_awvalid = 1'b1;
   s_wdata  = data; s_wvalid  = 1'b1;
   s_bready = 1'b1;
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

 task run_axi_case(
  input integer m_i, input integer k_i, input integer n_i,
  input integer tm_i, input integer tk_i, input integer tn_i,
  input [31:0] a_base, input [31:0] b_base, input [31:0] c_base,
  input string tag
 );
  integer i, r, c;
  reg [31:0] st, cyc_lo, ld_lo, cp_lo, ov_lo, ba_lo, bb_lo;
  reg signed [31:0] got_val;
  reg signed [63:0] exp_val;
  begin
   // Populate DDR A & B
   for (i = 0; i < m_i * k_i; i = i + 1) ddr[a_base + i] = av(i);
   for (i = 0; i < k_i * n_i; i = i + 1) ddr[b_base + i] = bv(i);
   for (i = 0; i < m_i * n_i * 4; i = i + 1) ddr[c_base + i] = 8'hAA;

   axil_write(6'h08, m_i);
   axil_write(6'h0C, k_i);
   axil_write(6'h10, n_i);
   axil_write(6'h14, {8'd0, tn_i[7:0], tk_i[7:0], tm_i[7:0]});
   axil_write(6'h18, a_base);
   axil_write(6'h1C, b_base);
   axil_write(6'h20, c_base);
   axil_write(6'h00, 32'h1); // START

   // Poll STATUS.done (bit 1)
   st = 0;
   while (!st[1]) axil_read(6'h04, st);
   if (st[2]) $fatal(1, "[%s] Hardware error bit set", tag);

   axil_read(6'h24, cyc_lo);
   axil_read(6'h2C, ld_lo);
   axil_read(6'h30, cp_lo);
   axil_read(6'h34, ov_lo);
   axil_read(6'h38, ba_lo);
   axil_read(6'h3C, bb_lo);

   // Verify every INT32 written to DDR
   for (r = 0; r < m_i; r = r + 1) begin
    for (c = 0; c < n_i; c = c + 1) begin
     i = c_base + (r * n_i + c) * 4;
     got_val = {ddr[i+3], ddr[i+2], ddr[i+1], ddr[i]};
     exp_val = gold(r, c, k_i, n_i);
     if (got_val !== exp_val[31:0])
      $fatal(1, "[%s] DDR mismatch (%0d,%0d): got=%0d exp=%0d", tag, r, c, got_val, exp_val[31:0]);
    end
   end

   $display("AXI_PASS tag=%s M=%0d K=%0d N=%0d T=%0dx%0dx%0d cycles=%0d load=%0d comp=%0d overlap=%0d bytesA=%0d bytesB=%0d",
            tag, m_i, k_i, n_i, tm_i, tk_i, tn_i, cyc_lo, ld_lo, cp_lo, ov_lo, ba_lo, bb_lo);
  end
 endtask

 initial begin
  repeat(5) @(negedge aclk); aresetn = 1'b1;
  // 1) Intentionally unaligned DDR bases + non-multiple tail + cross-K
  run_axi_case(17, 33, 19, 16, 16, 16, 32'h0000_1003, 32'h0000_4005, 32'h0000_8004, "unaligned_17x33x19");
  // 2) DeiT-Tiny cls_head (1x192x1000)
  run_axi_case(1, 192, 1000, 1, 32, 32, 32'h0001_0000, 32'h0002_0000, 32'h0006_0000, "axi_deit_cls_head");
  // 3) DeiT-Tiny attn_qk (197x64x197, prime 197 unaligned rows!)
  run_axi_case(197, 64, 197, 32, 32, 32, 32'h0001_0000, 32'h0002_0000, 32'h0004_0000, "axi_deit_attn_qk");

  $display("GEMM_AXI_ALL_PASS");
  $finish;
 end
 initial begin #100_000_000; $fatal(1, "tb_gemm_axi timeout"); end
endmodule
