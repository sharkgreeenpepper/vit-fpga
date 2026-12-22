`timescale 1ns/1ps
// Phase B3: Independent 0-LSB Verification Testbench for gemm_sfu_fused_wrapper
// Compares RTL AXI DDR outputs directly against Python vit_z7035/sfu_fixed.py golden hex vectors:
//   mode 0: INT32 GEMM (197x64x197)
//   mode 1: Fused GEMM -> Requant -> GELU (Q7.8) (64x64x192 & 197x64x197)
//   mode 2: Fused GEMM -> Requant -> Softmax (UQ0.15) (70x32x197 & 197x64x197, multi-tile m & n, prime T=197)
module tb_gemm_sfu_fused;
 reg clk = 0; always #3.333 clk = ~clk; // ~150 MHz
 reg rstn = 0;

 reg  [6:0]  awaddr=0, araddr=0;
 reg         awvalid=0, wvalid=0, bready=0, arvalid=0, rready=0;
 wire        awready, wready, bvalid, arready, rvalid;
 reg  [31:0] wdata=0; reg [3:0] wstrb=4'hF;
 wire [1:0]  bresp, rresp; wire [31:0] rdata;

 wire [0:0]  m_awid, m_arid;
 wire [31:0] m_awaddr, m_araddr;
 wire [7:0]  m_awlen, m_arlen;
 wire [2:0]  m_awsize, m_arsize, m_awprot, m_arprot;
 wire [1:0]  m_awburst, m_arburst;
 wire        m_awlock, m_arlock;
 wire [3:0]  m_awcache, m_arcache, m_awqos, m_arqos;
 wire        m_awvalid, m_wlast, m_wvalid, m_bready, m_arvalid, m_rready;
 reg         m_awready=1, m_wready=1, m_bvalid=0, m_arready=1, m_rvalid=0, m_rlast=0;
 wire [63:0] m_wdata; wire [7:0] m_wstrb;
 reg  [63:0] m_rdata=0; reg [1:0] m_bresp=0, m_rresp=0;

 gemm_sfu_fused_wrapper #(
  .MAX_TM(64), .MAX_TK(32), .MAX_TN(64), .P(64), .BEAT_BYTES(8), .MAX_SFU_LEN(256)
 ) dut (
  .aclk(clk), .aresetn(rstn),
  .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
  .s_axi_wdata(wdata), .s_axi_wstrb(wstrb), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
  .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
  .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
  .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
  .m_axi_awid(m_awid), .m_axi_awaddr(m_awaddr), .m_axi_awlen(m_awlen), .m_axi_awsize(m_awsize),
  .m_axi_awburst(m_awburst), .m_axi_awlock(m_awlock), .m_axi_awcache(m_awcache),
  .m_axi_awprot(m_awprot), .m_axi_awqos(m_awqos), .m_axi_awvalid(m_awvalid), .m_axi_awready(m_awready),
  .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb), .m_axi_wlast(m_wlast), .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready),
  .m_axi_bid(1'b0), .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid), .m_axi_bready(m_bready),
  .m_axi_arid(m_arid), .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
  .m_axi_arburst(m_arburst), .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache),
  .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos), .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
  .m_axi_rid(1'b0), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast),
  .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready)
 );

 localparam integer MEM_SZ = 1048576;
 reg [7:0]  ddr [0:MEM_SZ-1];
 reg [15:0] gold16 [0:197*197-1];
 localparam [31:0] A_BASE = 32'h0000_0000;
 localparam [31:0] B_BASE = 32'h0001_0000;
 localparam [31:0] C_BASE = 32'h0002_0000;

 integer ar_cnt = 0, aw_cnt = 0, wr_bytes = 0, rd_bytes = 0;
 reg     e2e_run = 1'b0;
 integer e2e_cyc = 0;
 string  hex_dir = "";

 always @(posedge clk) begin
  if (!rstn) begin
   e2e_run <= 1'b0;
   e2e_cyc <= 0;
  end else if (dut.host_start) begin
   e2e_run <= 1'b1;
   e2e_cyc <= 1;
  end else if (e2e_run) begin
   if (dut.done_sticky) begin
    e2e_run <= 1'b0;
   end else begin
    e2e_cyc <= e2e_cyc + 1;
   end
  end
 end

 // AXI4-Full read burst responder
 reg        rd_act = 0;
 reg [31:0] rd_cur_addr = 0;
 reg [7:0]  rd_rem = 0;
 integer    bk;
 always @(posedge clk) begin
  if (!rstn) begin
   rd_act <= 0; m_rvalid <= 0; m_rlast <= 0; m_arready <= 1;
  end else begin
   if (!rd_act && m_arvalid && m_arready) begin
    rd_act      <= 1;
    rd_cur_addr <= m_araddr;
    rd_rem      <= m_arlen;
    m_arready   <= 0;
    ar_cnt      <= ar_cnt + 1;
    rd_bytes    <= rd_bytes + (m_arlen + 1) * 8;
   end
   if (rd_act) begin
    if (!m_rvalid) begin
     for (bk = 0; bk < 8; bk = bk + 1) m_rdata[8*bk +: 8] <= ddr[rd_cur_addr + bk];
     m_rvalid <= 1'b1;
     m_rlast  <= (rd_rem == 8'd0);
    end else if (m_rready) begin
     if (m_rlast) begin
      m_rvalid  <= 1'b0;
      m_rlast   <= 1'b0;
      rd_act    <= 1'b0;
      m_arready <= 1'b1;
     end else begin
      rd_cur_addr <= rd_cur_addr + 32'd8;
      rd_rem      <= rd_rem - 8'd1;
      for (bk = 0; bk < 8; bk = bk + 1) m_rdata[8*bk +: 8] <= ddr[rd_cur_addr + 32'd8 + bk];
      m_rlast     <= (rd_rem == 8'd1);
     end
    end
   end
  end
 end

 // AXI4-Full write responder (accepts AW & W independently, posts B)
 reg        aw_pend = 0, w_pend = 0;
 reg [31:0] aw_lat = 0;
 reg [63:0] w_lat = 0; reg [7:0] ws_lat = 0;
 reg [31:0] fa; reg [63:0] fd; reg [7:0] fs;
 reg [4:0]  b_q = 0;
 integer    wb, wb_inc;
 always @(posedge clk) begin
  if (!rstn) begin
   aw_pend <= 0; w_pend <= 0; b_q <= 0; m_bvalid <= 0; m_awready <= 1; m_wready <= 1;
  end else begin
   if (m_awvalid && m_awready) begin aw_lat <= m_awaddr; aw_pend <= 1; m_awready <= 0; end
   if (m_wvalid  && m_wready)  begin w_lat  <= m_wdata; ws_lat <= m_wstrb; w_pend <= 1; m_wready <= 0; end
   if ((aw_pend || (m_awvalid && m_awready)) && (w_pend || (m_wvalid && m_wready))) begin
    fa = aw_pend ? aw_lat : m_awaddr;
    fd = w_pend  ? w_lat  : m_wdata;
    fs = w_pend  ? ws_lat : m_wstrb;
    wb_inc = 0;
    for (wb = 0; wb < 8; wb = wb + 1) begin
     if (fs[wb]) begin
      ddr[fa + wb] <= fd[8*wb +: 8];
      wb_inc = wb_inc + 1;
     end
    end
    wr_bytes  <= wr_bytes + wb_inc;
    aw_cnt    <= aw_cnt + 1;
    aw_pend   <= 0; w_pend <= 0;
    m_awready <= 1; m_wready <= 1;
    if (!(m_bvalid && m_bready)) b_q <= b_q + 5'd1;
    m_bvalid  <= 1'b1;
   end else if (m_bvalid && m_bready) begin
    b_q      <= b_q - 5'd1;
    m_bvalid <= (b_q > 5'd1);
   end
  end
 end

 // AXI4-Lite tasks (explicit BREADY/RREADY handshakes with bounded timeouts)
 task axil_wr(input [6:0] a, input [31:0] d);
  integer t; reg aw_ok, w_ok;
  begin
   @(negedge clk);
   awaddr = a; awvalid = 1; wdata = d; wvalid = 1; bready = 0;
   t = 0;
   while ((awvalid || wvalid) && t < 100) begin
    @(posedge clk);
    aw_ok = awvalid && awready;
    w_ok  = wvalid  && wready;
    if (aw_ok || w_ok) begin
     @(negedge clk);
     if (aw_ok) awvalid = 0;
     if (w_ok)  wvalid  = 0;
    end
    t = t + 1;
   end
   if (t >= 100) $fatal(1, "axil_wr AW/W timeout addr=0x%h", a);
   @(negedge clk); bready = 1;
   t = 0;
   while (!bvalid && t < 100) begin @(posedge clk); t = t + 1; end
   if (t >= 100) $fatal(1, "axil_wr B timeout addr=0x%h", a);
   @(posedge clk);
   @(negedge clk); bready = 0;
  end
 endtask

 task axil_rd(input [6:0] a, output [31:0] d);
  integer t;
  begin
   @(negedge clk); araddr = a; arvalid = 1; rready = 0;
   t = 0;
   while (!arready && t < 100) begin @(posedge clk); t = t + 1; end
   if (t >= 100) $fatal(1, "axil_rd AR timeout addr=0x%h", a);
   @(negedge clk); arvalid = 0; rready = 1;
   t = 0;
   while (!rvalid && t < 100) begin @(posedge clk); t = t + 1; end
   if (t >= 100) $fatal(1, "axil_rd R timeout addr=0x%h", a);
   d = rdata;
   @(posedge clk);
   @(negedge clk); rready = 0;
  end
 endtask

 function automatic signed [7:0] av(input integer idx);
  integer v; begin v = ((idx * 17 + 5) % 255) - 127; av = v[7:0]; end
 endfunction
 function automatic signed [7:0] bv(input integer idx);
  integer v; begin v = ((idx * 29 + 11) % 255) - 127; bv = v[7:0]; end
 endfunction

 task check_illegal(
  input string tag,
  input integer fmode,
  input integer m, input integer k, input integer n,
  input integer tm, input integer tk, input integer tn
 );
  reg [31:0] st;
  begin
   axil_wr(7'h08, m);
   axil_wr(7'h0C, k);
   axil_wr(7'h10, n);
   axil_wr(7'h14, tm | (tk << 8) | (tn << 16));
   axil_wr(7'h18, A_BASE);
   axil_wr(7'h1C, B_BASE);
   axil_wr(7'h20, C_BASE);
   axil_wr(7'h40, fmode);
   axil_wr(7'h44, 32'sd32);
   axil_wr(7'h48, 10);
   axil_wr(7'h00, 32'd1);
   repeat(20) @(posedge clk);
   axil_rd(7'h04, st);
   if (st !== 32'h6)
    $fatal(1, "%0s expected STATUS=0x6 got=0x%0h (core_busy=%0d sfu_busy=%0d)", tag, st, dut.core_busy, dut.sfu_busy);
   if (dut.core_busy || dut.sfu_busy)
    $fatal(1, "%0s expected idle core/sfu after reject (core_busy=%0d sfu_busy=%0d)", tag, dut.core_busy, dut.sfu_busy);
   $display("FUSED_PASS tag=%0s mode=%0d st=0x%0h (rejected_cleanly)", tag, fmode, st);
  end
 endtask

 task run_case(
  input string tag,
  input integer fmode,
  input integer m, input integer k, input integer n,
  input integer tm, input integer tk, input integer tn,
  input signed [31:0] rq_m, input integer rq_s,
  input string hex_name
 );
  integer i, r, c, q, t, cyc_total, f_elems;
  reg [31:0] st, c_lo;
  reg signed [63:0] acc;
  reg [15:0] got16;
  reg signed [31:0] got32;
  string full_path;
  begin
   if (fmode != 0) begin
    if (hex_dir.len() > 0) full_path = {hex_dir, "/", hex_name};
    else                   full_path = hex_name;
    $readmemh(full_path, gold16, 0, m*n - 1);
   end
   for (i = 0; i < m*k; i = i + 1) ddr[A_BASE + i] = av(i);
   for (i = 0; i < k*n; i = i + 1) ddr[B_BASE + i] = bv(i);
   for (i = 0; i < m*n*4; i = i + 1) ddr[C_BASE + i] = 8'hA5;
   ar_cnt = 0; aw_cnt = 0; rd_bytes = 0; wr_bytes = 0; cyc_total = 0;

   axil_wr(7'h08, m);
   axil_wr(7'h0C, k);
   axil_wr(7'h10, n);
   axil_wr(7'h14, tm | (tk << 8) | (tn << 16));
   axil_wr(7'h18, A_BASE);
   axil_wr(7'h1C, B_BASE);
   axil_wr(7'h20, C_BASE);
   axil_wr(7'h40, fmode);
   axil_wr(7'h44, rq_m);
   axil_wr(7'h48, rq_s);
   axil_wr(7'h00, 32'd1);

   t = 0;
   st = 0;
   while (!st[1] && t < 800000) begin
    repeat(20) @(posedge clk);
    axil_rd(7'h04, st);
    t = t + 20;
   end
   if (!st[1]) $fatal(1, "%0s timeout! st=0x%h busy=%0d sm_st=%0d cf=%0d b_in=%0d", tag, st, dut.job_busy, dut.sm_state, dut.cf_cnt, dut.b_inflight);
   if (st[2])  $fatal(1, "%0s error bit set! st=0x%h", tag, st);

   axil_rd(7'h24, c_lo);
   axil_rd(7'h4C, f_elems);
   cyc_total = c_lo;

   // Independent 0-LSB check
   if (fmode == 0) begin
    for (r = 0; r < m; r = r + 1) begin
     for (c = 0; c < n; c = c + 1) begin
      acc = 0;
      for (q = 0; q < k; q = q + 1) acc = acc + $signed(av(r*k+q)) * $signed(bv(q*n+c));
      got32 = {ddr[C_BASE + (r*n+c)*4 + 3], ddr[C_BASE + (r*n+c)*4 + 2],
               ddr[C_BASE + (r*n+c)*4 + 1], ddr[C_BASE + (r*n+c)*4]};
      if (got32 !== acc[31:0])
       $fatal(1, "%0s GEMM 0-LSB mismatch (%0d,%0d): got=%0d exp=%0d", tag, r, c, got32, acc[31:0]);
     end
    end
   end else begin
    for (r = 0; r < m; r = r + 1) begin
     for (c = 0; c < n; c = c + 1) begin
      got16 = {ddr[C_BASE + (r*n+c)*2 + 1], ddr[C_BASE + (r*n+c)*2]};
      if (got16 !== gold16[r*n+c])
       $fatal(1, "%0s FUSED 0-LSB mismatch (%0d,%0d): got=0x%04h exp=0x%04h", tag, r, c, got16, gold16[r*n+c]);
     end
    end
    if (f_elems !== m*n)
     $fatal(1, "%0s f_elems mismatch: got=%0d exp=%0d", tag, f_elems, m*n);
   end

   $display("FUSED_PASS tag=%0s mode=%0d MxKxN=%0dx%0dx%0d core_cyc=%0d e2e_cyc=%0d ar=%0d aw=%0d rdB=%0d wrB=%0d fuse_elems=%0d",
            tag, fmode, m, k, n, cyc_total, e2e_cyc, ar_cnt, aw_cnt, rd_bytes, wr_bytes, f_elems);
  end
 endtask

 initial begin
  void'($value$plusargs("HEX_DIR=%s", hex_dir));
  // Wait past Xilinx unisims_ver glbl.GSR (100 ns) before releasing rstn
  repeat(25) @(negedge clk); rstn = 1'b1;

  // [P2] Directed 17-bit Softmax tile-boundary wraparound regression (M=65535, base=65472, TM=64)
  force dut.sm_tile_active   = 1'b1;
  force dut.sm_tile_row_base = 16'd65472;
  force dut.rq2_row          = 16'd65472;
  force dut.reg_tm           = 8'd64;
  #1;
  if (dut.sm_next_tile_hit !== 1'b0)
   $fatal(1, "edge_sm_17bit_wrap failed: sm_next_tile_hit=%b exp=0", dut.sm_next_tile_hit);
  release dut.sm_tile_active;
  release dut.sm_tile_row_base;
  release dut.rq2_row;
  release dut.reg_tm;
  #1;
  $display("FUSED_PASS tag=edge_sm_17bit_wrap sm_next_tile_hit=0");

  run_case("m0_gemm_197x64x197", 0, 197, 64, 197, 64, 32, 64, 32'sd256, 8, "");

  // [P1] Illegal parameter rejection + immediate legal recovery in mode=1
  check_illegal("err_mode1_k0", 1, 1, 0, 1, 64, 32, 64);
  run_case("m1_gelu_64x64x192",  1,  64, 64, 192, 64, 32, 64, 32'sd32, 10, "fused_m1_64x64x192_gold.hex");
  run_case("m1_gelu_197x64x197", 1, 197, 64, 197, 64, 32, 64, 32'sd32, 10, "fused_m1_197x64x197_gold.hex");

  // [P1] Illegal parameter rejection (K=0 and N>256) + immediate legal recovery in mode=2
  check_illegal("err_mode2_k0",   2, 1, 0,   1, 64, 32, 64);
  check_illegal("err_mode2_n257", 2, 1, 1, 257, 64, 32, 64);
  run_case("m2_sm_70x32x197",    2,  70, 32, 197, 64, 32, 64, 32'sd40, 10, "fused_m2_70x32x197_gold.hex");
  run_case("m2_sm_197x64x197",   2, 197, 64, 197, 64, 32, 64, 32'sd40, 10, "fused_m2_197x64x197_gold.hex");

  $display("FUSED_ALL_PASS");
  $finish;
 end
endmodule
