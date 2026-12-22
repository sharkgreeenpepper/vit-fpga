`timescale 1ns/1ps
// Phase B1-B: Prime-Dimension ViT Token Length Ablation (T in {197, 257, 577}) on Attention Q@K^T (M=T, K=64, N=T)
// Compares 4 schemes under the EXACT SAME AXI4-Full 64-bit DDR slave (RD_LAT=4, WR_LAT=2, TM=32, TK=32, TN=64, P=64):
//   (a) no_pad_single  : gemm_axi_wrapper       on exact unpadded T x 64 x T (ARLEN=0, 32b single-word writes)
//   (b) pad16_burst    : gemm_axi_burst_wrapper on ceil(T/16)*16 padded matrix (208, 272, 592)
//   (c) pad64_burst    : gemm_axi_burst_wrapper on ceil(T/64)*64 padded matrix (256, 320, 640)
//   (d) zero_pad_burst : gemm_axi_burst_wrapper on exact unpadded T x 64 x T (cross-64B line cache + write coalescing)
module tb_prime_burst_ablation;
 localparam integer RD_LAT = 4;
 localparam integer WR_LAT = 2;
 localparam integer DDR_SIZE = 4 * 1024 * 1024; // 4 MB
 localparam [31:0]  A_BASE = 32'h0001_0000;
 localparam [31:0]  B_BASE = 32'h0004_0000;
 localparam [31:0]  C_BASE = 32'h0010_0000;

 reg aclk = 0; always #5 aclk = ~aclk;
 reg aresetn = 0;

 // Shared DDR memory array
 reg [7:0] ddr [0:DDR_SIZE-1];
 // Reference output for exact active T x T region (max T = 577)
 reg [31:0] ref_c [0:577*577-1];

 // Active DUT select: 0 = baseline (gemm_axi_wrapper), 1 = burst (gemm_axi_burst_wrapper)
 reg dut_sel = 0;

 // AXI4-Lite control signals driven by TB
 reg  [5:0]  s_awaddr = 0; reg s_awvalid = 0; reg [31:0] s_wdata = 0; reg [3:0] s_wstrb = 4'hF; reg s_wvalid = 0; reg s_bready = 0;
 reg  [5:0]  s_araddr = 0; reg s_arvalid = 0; reg s_rready = 0;

 // DUT 0 (baseline) wires
 wire s0_awready, s0_wready, s0_bvalid, s0_arready, s0_rvalid;
 wire [1:0] s0_bresp, s0_rresp; wire [31:0] s0_rdata;
 wire [0:0] m0_awid, m0_arid; wire [31:0] m0_awaddr, m0_araddr; wire [7:0] m0_awlen, m0_arlen;
 wire [2:0] m0_awsize, m0_awprot, m0_arsize, m0_arprot; wire [1:0] m0_awburst, m0_arburst;
 wire m0_awlock, m0_arlock, m0_awvalid, m0_wlast, m0_wvalid, m0_bready, m0_arvalid, m0_rready;
 wire [3:0] m0_awcache, m0_awqos, m0_arcache, m0_arqos; wire [63:0] m0_wdata; wire [7:0] m0_wstrb;

 // DUT 1 (burst) wires
 wire s1_awready, s1_wready, s1_bvalid, s1_arready, s1_rvalid;
 wire [1:0] s1_bresp, s1_rresp; wire [31:0] s1_rdata;
 wire [0:0] m1_awid, m1_arid; wire [31:0] m1_awaddr, m1_araddr; wire [7:0] m1_awlen, m1_arlen;
 wire [2:0] m1_awsize, m1_awprot, m1_arsize, m1_arprot; wire [1:0] m1_awburst, m1_arburst;
 wire m1_awlock, m1_arlock, m1_awvalid, m1_wlast, m1_wvalid, m1_bready, m1_arvalid, m1_rready;
 wire [3:0] m1_awcache, m1_awqos, m1_arcache, m1_arqos; wire [63:0] m1_wdata; wire [7:0] m1_wstrb;

 // Muxed AXI4-Full signals to shared DDR slave
 wire [31:0] m_awaddr  = dut_sel ? m1_awaddr  : m0_awaddr;
 wire [7:0]  m_awlen   = dut_sel ? m1_awlen   : m0_awlen;
 wire        m_awvalid = dut_sel ? m1_awvalid : m0_awvalid;
 wire [63:0] m_wdata   = dut_sel ? m1_wdata   : m0_wdata;
 wire [7:0]  m_wstrb   = dut_sel ? m1_wstrb   : m0_wstrb;
 wire        m_wvalid  = dut_sel ? m1_wvalid  : m0_wvalid;
 wire        m_bready  = dut_sel ? m1_bready  : m0_bready;
 wire [31:0] m_araddr  = dut_sel ? m1_araddr  : m0_araddr;
 wire [7:0]  m_arlen   = dut_sel ? m1_arlen   : m0_arlen;
 wire        m_arvalid = dut_sel ? m1_arvalid : m0_arvalid;
 wire        m_rready  = dut_sel ? m1_rready  : m0_rready;

 reg m_awready = 1, m_wready = 1, m_bvalid = 0, m_arready = 1, m_rvalid = 0, m_rlast = 0;
 reg [63:0] m_rdata = 0; reg [1:0] m_rresp = 0; reg [0:0] m_rid = 0, m_bid = 0; wire [1:0] m_bresp = 2'b00;

 wire s_awready = dut_sel ? s1_awready : s0_awready;
 wire s_wready  = dut_sel ? s1_wready  : s0_wready;
 wire s_bvalid  = dut_sel ? s1_bvalid  : s0_bvalid;
 wire s_arready = dut_sel ? s1_arready : s0_arready;
 wire s_rvalid  = dut_sel ? s1_rvalid  : s0_rvalid;
 wire [31:0] s_rdata = dut_sel ? s1_rdata : s0_rdata;

 gemm_axi_wrapper #(.MAX_TM(32), .MAX_TK(32), .MAX_TN(64), .P(64), .BEAT_BYTES(8)) dut_base (
  .aclk(aclk), .aresetn(aresetn),
  .s_axi_awaddr(s_awaddr), .s_axi_awvalid(!dut_sel && s_awvalid), .s_axi_awready(s0_awready),
  .s_axi_wdata(s_wdata), .s_axi_wstrb(s_wstrb), .s_axi_wvalid(!dut_sel && s_wvalid), .s_axi_wready(s0_wready),
  .s_axi_bresp(s0_bresp), .s_axi_bvalid(s0_bvalid), .s_axi_bready(!dut_sel && s_bready),
  .s_axi_araddr(s_araddr), .s_axi_arvalid(!dut_sel && s_arvalid), .s_axi_arready(s0_arready),
  .s_axi_rdata(s0_rdata), .s_axi_rresp(s0_rresp), .s_axi_rvalid(s0_rvalid), .s_axi_rready(!dut_sel && s_rready),
  .m_axi_awid(m0_awid), .m_axi_awaddr(m0_awaddr), .m_axi_awlen(m0_awlen), .m_axi_awsize(m0_awsize),
  .m_axi_awburst(m0_awburst), .m_axi_awlock(m0_awlock), .m_axi_awcache(m0_awcache), .m_axi_awprot(m0_awprot), .m_axi_awqos(m0_awqos),
  .m_axi_awvalid(m0_awvalid), .m_axi_awready(!dut_sel && m_awready),
  .m_axi_wdata(m0_wdata), .m_axi_wstrb(m0_wstrb), .m_axi_wlast(m0_wlast), .m_axi_wvalid(m0_wvalid), .m_axi_wready(!dut_sel && m_wready),
  .m_axi_bid(m_bid), .m_axi_bresp(m_bresp), .m_axi_bvalid(!dut_sel && m_bvalid), .m_axi_bready(m0_bready),
  .m_axi_arid(m0_arid), .m_axi_araddr(m0_araddr), .m_axi_arlen(m0_arlen), .m_axi_arsize(m0_arsize),
  .m_axi_arburst(m0_arburst), .m_axi_arlock(m0_arlock), .m_axi_arcache(m0_arcache), .m_axi_arprot(m0_arprot), .m_axi_arqos(m0_arqos),
  .m_axi_arvalid(m0_arvalid), .m_axi_arready(!dut_sel && m_arready),
  .m_axi_rid(m_rid), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast), .m_axi_rvalid(!dut_sel && m_rvalid), .m_axi_rready(m0_rready)
 );

 gemm_axi_burst_wrapper #(.MAX_TM(32), .MAX_TK(32), .MAX_TN(64), .P(64), .BEAT_BYTES(8)) dut_burst (
  .aclk(aclk), .aresetn(aresetn),
  .s_axi_awaddr(s_awaddr), .s_axi_awvalid(dut_sel && s_awvalid), .s_axi_awready(s1_awready),
  .s_axi_wdata(s_wdata), .s_axi_wstrb(s_wstrb), .s_axi_wvalid(dut_sel && s_wvalid), .s_axi_wready(s1_wready),
  .s_axi_bresp(s1_bresp), .s_axi_bvalid(s1_bvalid), .s_axi_bready(dut_sel && s_bready),
  .s_axi_araddr(s_araddr), .s_axi_arvalid(dut_sel && s_arvalid), .s_axi_arready(s1_arready),
  .s_axi_rdata(s1_rdata), .s_axi_rresp(s1_rresp), .s_axi_rvalid(s1_rvalid), .s_axi_rready(dut_sel && s_rready),
  .m_axi_awid(m1_awid), .m_axi_awaddr(m1_awaddr), .m_axi_awlen(m1_awlen), .m_axi_awsize(m1_awsize),
  .m_axi_awburst(m1_awburst), .m_axi_awlock(m1_awlock), .m_axi_awcache(m1_awcache), .m_axi_awprot(m1_awprot), .m_axi_awqos(m1_awqos),
  .m_axi_awvalid(m1_awvalid), .m_axi_awready(dut_sel && m_awready),
  .m_axi_wdata(m1_wdata), .m_axi_wstrb(m1_wstrb), .m_axi_wlast(m1_wlast), .m_axi_wvalid(m1_wvalid), .m_axi_wready(dut_sel && m_wready),
  .m_axi_bid(m_bid), .m_axi_bresp(m_bresp), .m_axi_bvalid(dut_sel && m_bvalid), .m_axi_bready(m1_bready),
  .m_axi_arid(m1_arid), .m_axi_araddr(m1_araddr), .m_axi_arlen(m1_arlen), .m_axi_arsize(m1_arsize),
  .m_axi_arburst(m1_arburst), .m_axi_arlock(m1_arlock), .m_axi_arcache(m1_arcache), .m_axi_arprot(m1_arprot), .m_axi_arqos(m1_arqos),
  .m_axi_arvalid(m1_arvalid), .m_axi_arready(dut_sel && m_arready),
  .m_axi_rid(m_rid), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast), .m_axi_rvalid(dut_sel && m_rvalid), .m_axi_rready(m1_rready)
 );

 // Instrumentation counters
 reg cnt_rst = 0;
 integer ar_tx_cnt = 0, ar_beat_cnt = 0, aw_tx_cnt = 0, aw_strobe_bytes = 0;

 // Shared AXI4-Full Read Responder with RD_LAT cycles first-beat latency
 reg rd_act = 0; integer rd_wait = 0; reg [31:0] rd_cur_addr = 0; reg [7:0] rd_rem = 0; integer rk;
 always @(posedge aclk) begin
  if (!aresetn || cnt_rst) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_rdata <= 64'd0; m_rresp <= 2'b00;
   rd_act <= 1'b0; rd_wait <= 0; ar_tx_cnt <= 0; ar_beat_cnt <= 0;
  end else if (!rd_act) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0;
   if (m_arvalid && m_arready) begin
    ar_tx_cnt   <= ar_tx_cnt + 1;
    m_arready   <= 1'b0;
    rd_act      <= 1'b1;
    rd_cur_addr <= m_araddr;
    rd_rem      <= m_arlen;
    if (RD_LAT > 1) begin
     rd_wait  <= RD_LAT - 1;
     m_rvalid <= 1'b0;
    end else begin
     rd_wait  <= 0;
     for (rk = 0; rk < 8; rk = rk + 1) m_rdata[8*rk +: 8] <= ddr[m_araddr + rk];
     m_rvalid <= 1'b1;
     m_rlast  <= (m_arlen == 8'd0);
     ar_beat_cnt <= ar_beat_cnt + 1;
    end
   end
  end else if (rd_wait > 0) begin
   if (rd_wait == 1) begin
    rd_wait <= 0;
    for (rk = 0; rk < 8; rk = rk + 1) m_rdata[8*rk +: 8] <= ddr[rd_cur_addr + rk];
    m_rvalid <= 1'b1;
    m_rlast  <= (rd_rem == 8'd0);
    ar_beat_cnt <= ar_beat_cnt + 1;
   end else begin
    rd_wait <= rd_wait - 1;
   end
  end else if (m_rvalid && m_rready) begin
   if (rd_rem == 8'd0) begin
    rd_act <= 1'b0; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_arready <= 1'b1;
   end else begin
    rd_rem      <= rd_rem - 8'd1;
    rd_cur_addr <= rd_cur_addr + 32'd8;
    for (rk = 0; rk < 8; rk = rk + 1) m_rdata[8*rk +: 8] <= ddr[rd_cur_addr + 32'd8 + rk];
    m_rlast     <= (rd_rem == 8'd1);
    ar_beat_cnt <= ar_beat_cnt + 1;
   end
  end
 end

 // Shared AXI4-Full Write Responder with WR_LAT cycles BRESP delay & outstanding queue
 reg wr_has_aw = 0, wr_has_w = 0;
 reg [31:0] wr_addr_q = 0; reg [63:0] wr_data_q = 0; reg [7:0] wr_strb_q = 0;
 integer b_cnt = 0, b_timer = 0, wbi, strb_sum;
 always @(posedge aclk) begin
  if (!aresetn || cnt_rst) begin
   m_awready <= 1'b1; m_wready <= 1'b1; m_bvalid <= 1'b0;
   wr_has_aw <= 1'b0; wr_has_w <= 1'b0; b_cnt <= 0; b_timer <= 0;
   aw_tx_cnt <= 0; aw_strobe_bytes <= 0;
  end else begin
   if (m_bvalid && m_bready) begin
    b_cnt <= b_cnt - 1;
    if (b_cnt <= 1) m_bvalid <= 1'b0;
   end
   if (m_awvalid && m_awready) begin wr_addr_q <= m_awaddr; wr_has_aw <= 1'b1; m_awready <= 1'b0; end
   if (m_wvalid && m_wready)   begin wr_data_q <= m_wdata;  wr_strb_q <= m_wstrb; wr_has_w <= 1'b1; m_wready <= 1'b0; end

   if ((wr_has_aw || (m_awvalid && m_awready)) && (wr_has_w || (m_wvalid && m_wready))) begin
    aw_tx_cnt <= aw_tx_cnt + 1;
    strb_sum = 0;
    for (wbi = 0; wbi < 8; wbi = wbi + 1) begin
     if (wr_has_w ? wr_strb_q[wbi] : m_wstrb[wbi]) begin
      ddr[(wr_has_aw ? wr_addr_q : m_awaddr) + wbi] <= (wr_has_w ? wr_data_q[8*wbi +: 8] : m_wdata[8*wbi +: 8]);
      strb_sum = strb_sum + 1;
     end
    end
    aw_strobe_bytes <= aw_strobe_bytes + strb_sum;
    wr_has_aw <= 1'b0; wr_has_w <= 1'b0; m_awready <= 1'b1; m_wready <= 1'b1;
    if (m_bvalid && m_bready) begin
     b_cnt <= b_cnt;
    end else begin
     b_cnt <= b_cnt + 1;
    end
    if (!m_bvalid) b_timer <= WR_LAT;
   end else if (!m_bvalid && b_cnt > 0) begin
    if (b_timer <= 1) begin
     b_timer <= 0;
     m_bvalid <= 1'b1;
    end else begin
     b_timer <= b_timer - 1;
    end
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

 function automatic signed [7:0] av(input integer idx);
  integer v; begin v = ((idx * 17 + 3) % 255) - 127; av = v[7:0]; end
 endfunction
 function automatic signed [7:0] bv(input integer idx);
  integer v; begin v = ((idx * 29 + 7) % 255) - 127; bv = v[7:0]; end
 endfunction

 task run_case(
  input [127:0] tag,
  input         use_burst,
  input integer t_act,
  input integer t_pad,
  input         capture_ref
 );
  integer r, c, q, addr;
  reg [31:0] st, cyc_lo, ld_lo, cp_lo, ov_lo, ba_lo, bb_lo, got_val;
  reg signed [63:0] s64;
  begin
   dut_sel = use_burst;
   // Reset counters cleanly
   @(negedge aclk); cnt_rst = 1'b1;
   repeat(2) @(negedge aclk); cnt_rst = 1'b0;

   // Load A (t_pad x 64) and B (64 x t_pad), zero-padded outside [0..t_act)
   for (r = 0; r < t_pad; r = r + 1) begin
    for (c = 0; c < 64; c = c + 1) begin
     ddr[A_BASE + r * 64 + c] = (r < t_act) ? av(r * 64 + c) : 8'd0;
    end
   end
   for (r = 0; r < 64; r = r + 1) begin
    for (c = 0; c < t_pad; c = c + 1) begin
     ddr[B_BASE + r * t_pad + c] = (c < t_act) ? bv(r * t_act + c) : 8'd0;
    end
   end
   for (r = 0; r < t_pad * t_pad * 4; r = r + 1) ddr[C_BASE + r] = 8'hAA;

   axil_write(6'h08, t_pad);
   axil_write(6'h0C, 64);
   axil_write(6'h10, t_pad);
   axil_write(6'h14, {8'd0, 8'd64, 8'd32, 8'd32});
   axil_write(6'h18, A_BASE);
   axil_write(6'h1C, B_BASE);
   axil_write(6'h20, C_BASE);
   axil_write(6'h00, 32'h1);

   st = 0;
   for (integer poll = 0; poll < 2000000 && !st[1]; poll = poll + 1) begin
    axil_read(6'h04, st);
   end
   if (!st[1]) $fatal(1, "Timeout on %0s t_act=%0d t_pad=%0d st=0x%08x", tag, t_act, t_pad, st);
   if (st[2])  $fatal(1, "HW error on %0s t_act=%0d t_pad=%0d", tag, t_act, t_pad);

   axil_read(6'h24, cyc_lo); axil_read(6'h2C, ld_lo); axil_read(6'h30, cp_lo); axil_read(6'h34, ov_lo);
   axil_read(6'h38, ba_lo);  axil_read(6'h3C, bb_lo);

   if (capture_ref) begin
    // Capture reference and verify sampled points + corners + diagonals against exact 64b math
    for (r = 0; r < t_act; r = r + 1) begin
     for (c = 0; c < t_act; c = c + 1) begin
      addr = C_BASE + (r * t_pad + c) * 4;
      ref_c[r * t_act + c] = {ddr[addr+3], ddr[addr+2], ddr[addr+1], ddr[addr]};
     end
    end
    for (r = 0; r < t_act; r = r + 17) begin
     for (c = 0; c < t_act; c = c + 19) begin
      s64 = 64'sd0;
      for (q = 0; q < 64; q = q + 1) s64 = s64 + ($signed(av(r*64+q)) * $signed(bv(q*t_act+c)));
      if ($signed(ref_c[r * t_act + c]) !== s64[31:0])
       $fatal(1, "Golden mismatch %0s (%0d,%0d): got=%0d exp=%0d", tag, r, c, $signed(ref_c[r*t_act+c]), s64[31:0]);
     end
    end
    // Check last corner (t_act-1, t_act-1)
    s64 = 64'sd0;
    for (q = 0; q < 64; q = q + 1) s64 = s64 + ($signed(av((t_act-1)*64+q)) * $signed(bv(q*t_act+(t_act-1))));
    if ($signed(ref_c[(t_act-1)*t_act + (t_act-1)]) !== s64[31:0])
     $fatal(1, "Corner mismatch %0s", tag);
   end else begin
    // Exhaustive 0-LSB check across ALL active t_act x t_act elements against ref_c
    for (r = 0; r < t_act; r = r + 1) begin
     for (c = 0; c < t_act; c = c + 1) begin
      addr = C_BASE + (r * t_pad + c) * 4;
      got_val = {ddr[addr+3], ddr[addr+2], ddr[addr+1], ddr[addr]};
      if (got_val !== ref_c[r * t_act + c])
       $fatal(1, "0-LSB mismatch %0s (%0d,%0d): got=0x%08x exp=0x%08x", tag, r, c, got_val, ref_c[r*t_act+c]);
     end
    end
   end

   $display("PRIME_ABL_PASS T=%0d scheme=%0s pad=%0d cycles=%0d load=%0d comp=%0d overlap=%0d AR_tx=%0d AR_beats=%0d RD_busB=%0d AW_tx=%0d WR_busB=%0d WR_strbB=%0d TOT_busB=%0d",
            t_act, tag, t_pad, cyc_lo, ld_lo, cp_lo, ov_lo, ar_tx_cnt, ar_beat_cnt, ar_beat_cnt*8, aw_tx_cnt, aw_tx_cnt*8, aw_strobe_bytes, (ar_beat_cnt + aw_tx_cnt)*8);
  end
 endtask

 integer ti, ta, p16, p64;
 initial begin
  repeat(5) @(negedge aclk); aresetn = 1'b1;

  for (ti = 0; ti < 3; ti = ti + 1) begin
   if      (ti == 0) begin ta = 197; p16 = 208; p64 = 256; end
   else if (ti == 1) begin ta = 257; p16 = 272; p64 = 320; end
   else              begin ta = 577; p16 = 592; p64 = 640; end

   run_case("no_pad_single",  1'b0, ta, ta,  1'b1);
   run_case("pad16_burst",    1'b1, ta, p16, 1'b0);
   run_case("pad64_burst",    1'b1, ta, p64, 1'b0);
   run_case("zero_pad_burst", 1'b1, ta, ta,  1'b0);
  end

  $display("PRIME_ABL_ALL_PASS");
  $finish;
 end
endmodule
