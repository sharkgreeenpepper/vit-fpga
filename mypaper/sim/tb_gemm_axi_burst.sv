`timescale 1ns/1ps
// Verification & ablation testbench for gemm_axi_burst_wrapper (64B ARLEN=7 burst read cache
// + 64-bit write coalescing & pipelined BRESP).
// Tests: 1) Intentionally unaligned 17x33x19 crossing 64B line boundaries
//        2) Real DeiT-Tiny Block-0 attn_qk (197x64x197) hex vectors vs Python 0-LSB golden
module tb_gemm_axi_burst;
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
 reg  [0:0]  m_bid = 0; wire [1:0] m_bresp; reg m_bvalid = 0; wire m_bready;

 wire [0:0]  m_arid; wire [31:0] m_araddr; wire [7:0] m_arlen; wire [2:0] m_arsize;
 wire [1:0]  m_arburst; wire m_arlock; wire [3:0] m_arcache; wire [2:0] m_arprot; wire [3:0] m_arqos;
 wire m_arvalid; reg m_arready = 1;
 reg  [0:0]  m_rid = 0; reg [63:0] m_rdata = 0; reg [1:0] m_rresp = 0; reg m_rlast = 0; reg m_rvalid = 0; wire m_rready;

 gemm_axi_burst_wrapper #(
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
  .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb), .m_axi_wlast(m_axi_wlast), .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready),
  .m_axi_bid(m_bid), .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid), .m_axi_bready(m_bready),
  .m_axi_arid(m_arid), .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
  .m_axi_arburst(m_arburst), .m_axi_arlock(m_axi_arlock), .m_axi_arcache(m_arcache), .m_axi_arprot(m_axi_arprot), .m_axi_arqos(m_axi_arqos),
  .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
  .m_axi_rid(m_rid), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready)
 );

 localparam integer DDR_SIZE = 1024 * 1024;
 reg [7:0]  ddr [0:DDR_SIZE-1];
 reg [7:0]  vec_a [0:197*64-1];
 reg [7:0]  vec_b [0:64*197-1];
 reg [31:0] vec_c [0:197*197-1];

 integer ar_cnt = 0, aw_cnt = 0;

 // Error injection controls (driven only from initial block)
 reg     inj_rd_err_en     = 0;
 integer inj_rd_err_ar_idx = 0;
 integer inj_rd_err_beat   = 3;
 reg     inj_wr_err_en     = 0;
 integer inj_wr_err_aw_idx = 0;

 // Error/response counters (driven only from responder always blocks)
 integer inj_rd_err_fired = 0;
 integer inj_wr_err_fired = 0;
 integer b_resp_idx       = 0;

 assign m_bresp = (inj_wr_err_en && ((b_resp_idx + 1) == inj_wr_err_aw_idx)) ? 2'b10 : 2'b00;

 // AXI4-Full Read Responder (supports multi-beat ARLEN INCR bursts + optional SLVERR injection)
 reg rd_act = 0; reg [31:0] rd_cur_addr = 0; reg [7:0] rd_rem = 0; reg [2:0] rd_beat_cnt = 0; integer k;
 always @(posedge aclk) begin
  if (!aresetn) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_rdata <= 64'd0; m_rresp <= 2'b00;
   rd_act <= 1'b0; rd_beat_cnt <= 3'd0; inj_rd_err_fired <= 0;
  end else if (!rd_act) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0; m_rresp <= 2'b00;
   if (m_arvalid && m_arready) begin
    ar_cnt      <= ar_cnt + 1;
    m_arready   <= 1'b0;
    rd_act      <= 1'b1;
    rd_cur_addr <= m_araddr;
    rd_rem      <= m_arlen;
    rd_beat_cnt <= 3'd0;
    for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[m_araddr + k];
    m_rresp     <= (inj_rd_err_en && ((ar_cnt + 1) == inj_rd_err_ar_idx) && (inj_rd_err_beat == 0)) ? 2'b10 : 2'b00;
    m_rvalid    <= 1'b1;
    m_rlast     <= (m_arlen == 8'd0);
   end
  end else if (m_rvalid && m_rready) begin
   if (m_rresp[1]) inj_rd_err_fired <= inj_rd_err_fired + 1;
   if (rd_rem == 8'd0) begin
    rd_act <= 1'b0; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_rresp <= 2'b00; rd_beat_cnt <= 3'd0; m_arready <= 1'b1;
   end else begin
    rd_rem      <= rd_rem - 8'd1;
    rd_beat_cnt <= rd_beat_cnt + 3'd1;
    rd_cur_addr <= rd_cur_addr + 32'd8;
    for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[rd_cur_addr + 32'd8 + k];
    m_rresp     <= (inj_rd_err_en && (ar_cnt == inj_rd_err_ar_idx) && ((rd_beat_cnt + 1) == inj_rd_err_beat)) ? 2'b10 : 2'b00;
    m_rlast     <= (rd_rem == 8'd1);
   end
  end
 end

 // AXI4-Full Write Responder with outstanding BRESP queue + optional SLVERR injection
 reg wr_has_aw = 0, wr_has_w = 0;
 reg [31:0] wr_addr_q = 0; reg [63:0] wr_data_q = 0; reg [7:0] wr_strb_q = 0; integer wbi;
 integer b_pending = 0;

 always @(posedge aclk) begin
  if (!aresetn) begin
   m_awready <= 1'b1; m_wready <= 1'b1; m_bvalid <= 1'b0;
   wr_has_aw <= 1'b0; wr_has_w <= 1'b0; b_pending <= 0;
   b_resp_idx <= 0; inj_wr_err_fired <= 0;
  end else begin
   if (m_bvalid && m_bready) begin
    b_resp_idx <= b_resp_idx + 1;
    if (m_bresp[1]) inj_wr_err_fired <= inj_wr_err_fired + 1;
   end

   if (m_awvalid && m_awready) begin wr_addr_q <= m_awaddr; wr_has_aw <= 1'b1; m_awready <= 1'b0; end
   if (m_wvalid && m_wready) begin wr_data_q <= m_wdata; wr_strb_q <= m_wstrb; wr_has_w <= 1'b1; m_wready <= 1'b0; end

   if ((wr_has_aw || (m_awvalid && m_awready)) && (wr_has_w || (m_wvalid && m_wready))) begin
    aw_cnt <= aw_cnt + 1;
    for (wbi = 0; wbi < 8; wbi = wbi + 1) begin
     if (wr_has_w ? wr_strb_q[wbi] : m_wstrb[wbi])
      ddr[(wr_has_aw ? wr_addr_q : m_awaddr) + wbi] <= (wr_has_w ? wr_data_q[8*wbi +: 8] : m_wdata[8*wbi +: 8]);
    end
    wr_has_aw <= 1'b0; wr_has_w <= 1'b0; m_awready <= 1'b1; m_wready <= 1'b1;
    if (m_bvalid && m_bready) begin
     m_bvalid <= 1'b1;
    end else begin
     b_pending <= b_pending + 1;
     m_bvalid <= 1'b1;
    end
   end else if (m_bvalid && m_bready) begin
    if (b_pending > 1) begin
     b_pending <= b_pending - 1;
     m_bvalid  <= 1'b1;
    end else begin
     b_pending <= 0;
     m_bvalid  <= 1'b0;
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

 integer i, r, c;
 integer ar_base, aw_base, b_resp_base, rd_err_base, wr_err_base;
 reg [31:0] st, cyc_lo, ld_lo, cp_lo, ov_lo, ba_lo, bb_lo;
 reg [31:0] got_val, exp_val;
 reg signed [63:0] g64;
 localparam [31:0] A_BASE = 32'h0001_0000;
 localparam [31:0] B_BASE = 32'h0002_0000;
 localparam [31:0] C_BASE = 32'h0004_0000;

 initial begin
  repeat(5) @(negedge aclk); aresetn = 1'b1;

  // Case 1: Intentionally unaligned crossing 64B boundaries (0x103D -> 61 mod 64!)
  for (i = 0; i < 17 * 33; i = i + 1) ddr[32'h0000_103D + i] = av(i);
  for (i = 0; i < 33 * 19; i = i + 1) ddr[32'h0000_403B + i] = bv(i);
  for (i = 0; i < 17 * 19 * 4; i = i + 1) ddr[32'h0000_8004 + i] = 8'hAA;

  ar_cnt = 0; aw_cnt = 0;
  axil_write(6'h08, 17);
  axil_write(6'h0C, 33);
  axil_write(6'h10, 19);
  axil_write(6'h14, {8'd0, 8'd16, 8'd16, 8'd16});
  axil_write(6'h18, 32'h0000_103D);
  axil_write(6'h1C, 32'h0000_403B);
  axil_write(6'h20, 32'h0000_8004);
  axil_write(6'h00, 32'h1);
  st = 0;
  for (integer poll = 0; poll < 200000 && !st[1]; poll = poll + 1) begin
   axil_read(6'h04, st);
  end
  if (!st[1]) begin
   axil_read(6'h24, cyc_lo); axil_read(6'h2C, ld_lo); axil_read(6'h30, cp_lo);
   $fatal(1, "Case 1 poll timeout: st=0x%08x cyc=%0d ld=%0d cp=%0d ar=%0d aw=%0d rd_st=%0d wr_st=%0d coal=%0d binf=%0d core_done_seen=%0d",
          st, cyc_lo, ld_lo, cp_lo, ar_cnt, aw_cnt, dut.rd_state, dut.wr_state, dut.coal_valid, dut.b_inflight, dut.core_done_seen);
  end
  if (st[2]) $fatal(1, "Case 1 HW error");
  axil_read(6'h24, cyc_lo); axil_read(6'h2C, ld_lo); axil_read(6'h30, cp_lo); axil_read(6'h34, ov_lo);
  for (r = 0; r < 17; r = r + 1) for (c = 0; c < 19; c = c + 1) begin
   i = 32'h0000_8004 + (r * 19 + c) * 4;
   got_val = {ddr[i+3], ddr[i+2], ddr[i+1], ddr[i]};
   g64 = gold(r, c, 33, 19);
   if ($signed(got_val) !== g64[31:0]) $fatal(1, "Case 1 mismatch (%0d,%0d)", r, c);
  end
  $display("AXI_BURST_PASS tag=unaligned_64B_cross M=17 K=33 N=19 T=16x16x16 cycles=%0d load=%0d comp=%0d overlap=%0d AR=%0d AW=%0d",
           cyc_lo, ld_lo, cp_lo, ov_lo, ar_cnt, aw_cnt);

  // Case 2: Real DeiT-Tiny Block-0 attn_qk (197x64x197, P=64, T=32x32x64)
  $readmemh("deit_b0_qk_a.hex", vec_a);
  $readmemh("deit_b0_qk_b.hex", vec_b);
  $readmemh("deit_b0_qk_c.hex", vec_c);
  for (i = 0; i < 197 * 64; i = i + 1) ddr[A_BASE + i] = vec_a[i];
  for (i = 0; i < 64 * 197; i = i + 1) ddr[B_BASE + i] = vec_b[i];
  for (i = 0; i < 197 * 197 * 4; i = i + 1) ddr[C_BASE + i] = 8'hAA;

  ar_cnt = 0; aw_cnt = 0;
  axil_write(6'h08, 197);
  axil_write(6'h0C, 64);
  axil_write(6'h10, 197);
  axil_write(6'h14, {8'd0, 8'd64, 8'd32, 8'd32});
  axil_write(6'h18, A_BASE);
  axil_write(6'h1C, B_BASE);
  axil_write(6'h20, C_BASE);
  axil_write(6'h00, 32'h1);
  st = 0;
  for (integer poll = 0; poll < 50000 && !st[1]; poll = poll + 1) begin
   axil_read(6'h04, st);
  end
  if (!st[1]) begin
   axil_read(6'h24, cyc_lo); axil_read(6'h2C, ld_lo); axil_read(6'h30, cp_lo);
   $fatal(1, "Case 2 poll timeout: st=0x%08x cyc=%0d ld=%0d cp=%0d ar=%0d aw=%0d rd_st=%0d wr_st=%0d coal=%0d binf=%0d core_done_seen=%0d",
          st, cyc_lo, ld_lo, cp_lo, ar_cnt, aw_cnt, dut.rd_state, dut.wr_state, dut.coal_valid, dut.b_inflight, dut.core_done_seen);
  end
  if (st[2]) $fatal(1, "Case 2 HW error");
  axil_read(6'h24, cyc_lo); axil_read(6'h2C, ld_lo); axil_read(6'h30, cp_lo); axil_read(6'h34, ov_lo);
  axil_read(6'h38, ba_lo); axil_read(6'h3C, bb_lo);
  for (i = 0; i < 197 * 197; i = i + 1) begin
   got_val = {ddr[C_BASE + 4*i + 3], ddr[C_BASE + 4*i + 2], ddr[C_BASE + 4*i + 1], ddr[C_BASE + 4*i]};
   exp_val = vec_c[i];
   if (got_val !== exp_val) $fatal(1, "Case 2 mismatch idx=%0d got=0x%08x exp=0x%08x", i, got_val, exp_val);
  end
  $display("AXI_BURST_PASS tag=deit_b0_qk_p64 M=197 K=64 N=197 T=32x32x64 cycles=%0d load=%0d comp=%0d overlap=%0d AR=%0d AW=%0d bytesA=%0d bytesB=%0d",
           cyc_lo, ld_lo, cp_lo, ov_lo, ar_cnt, aw_cnt, ba_lo, bb_lo);

  // Prepare small 8x8x8 aligned matrices for Cases 3, 4, 5
  for (i = 0; i < 8 * 8; i = i + 1) begin
   ddr[32'h0008_0000 + i] = av(i);
   ddr[32'h0008_1000 + i] = bv(i);
  end
  for (i = 0; i < 8 * 8 * 4; i = i + 1) ddr[32'h0008_2000 + i] = 8'hAA;

  // Case 3: Intermediate Read Beat SLVERR injection
  ar_base = ar_cnt; aw_base = aw_cnt; b_resp_base = b_resp_idx;
  rd_err_base = inj_rd_err_fired; wr_err_base = inj_wr_err_fired;
  inj_rd_err_ar_idx = ar_base + 1;
  inj_rd_err_beat   = 3;
  inj_rd_err_en     = 1'b1;

  axil_write(6'h08, 8);
  axil_write(6'h0C, 8);
  axil_write(6'h10, 8);
  axil_write(6'h14, {8'd0, 8'd8, 8'd8, 8'd8});
  axil_write(6'h18, 32'h0008_0000);
  axil_write(6'h1C, 32'h0008_1000);
  axil_write(6'h20, 32'h0008_2000);
  axil_write(6'h00, 32'h1);
  st = 0;
  for (integer poll = 0; poll < 5000 && !st[1]; poll = poll + 1) axil_read(6'h04, st);
  inj_rd_err_en = 1'b0;
  if (!st[1]) $fatal(1, "Case 3 poll timeout: st=0x%08x rd_st=%0d wr_st=%0d coal=%0d binf=%0d",
                     st, dut.rd_state, dut.wr_state, dut.coal_valid, dut.b_inflight);
  if (st[0])  $fatal(1, "Case 3 busy still set after done: st=0x%08x", st);
  if (!st[2]) $fatal(1, "Case 3 expected STATUS.error=1 on read SLVERR, got st=0x%08x", st);
  if ((inj_rd_err_fired - rd_err_base) != 1)
   $fatal(1, "Case 3 expected 1 injected read error, got %0d", inj_rd_err_fired - rd_err_base);
  if (dut.rd_state != 0 || dut.wr_state != 0 || dut.coal_valid != 0 || dut.b_inflight != 0)
   $fatal(1, "Case 3 pipelines not drained: rd=%0d wr=%0d coal=%0d binf=%0d",
          dut.rd_state, dut.wr_state, dut.coal_valid, dut.b_inflight);
  $display("AXI_BURST_PASS tag=err_inj_rd_beat3 st=0x%08x rd_err_fired=%0d AR=%0d AW=%0d line_valid=%0d",
           st, inj_rd_err_fired - rd_err_base, ar_cnt - ar_base, aw_cnt - aw_base, dut.line_valid);

  // Case 4: Final Write BRESP SLVERR injection (8x8x8 -> 32 coalesced 64-bit AW writes)
  ar_base = ar_cnt; aw_base = aw_cnt; b_resp_base = b_resp_idx;
  rd_err_base = inj_rd_err_fired; wr_err_base = inj_wr_err_fired;
  inj_wr_err_aw_idx = b_resp_base + 32;
  inj_wr_err_en     = 1'b1;

  axil_write(6'h00, 32'h1);
  st = 0;
  for (integer poll = 0; poll < 5000 && !st[1]; poll = poll + 1) axil_read(6'h04, st);
  inj_wr_err_en = 1'b0;
  if (!st[1]) $fatal(1, "Case 4 poll timeout: st=0x%08x rd_st=%0d wr_st=%0d coal=%0d binf=%0d",
                     st, dut.rd_state, dut.wr_state, dut.coal_valid, dut.b_inflight);
  if (st[0])  $fatal(1, "Case 4 busy still set after done: st=0x%08x", st);
  if (!st[2]) $fatal(1, "Case 4 expected STATUS.error=1 on final BRESP SLVERR, got st=0x%08x", st);
  if ((aw_cnt - aw_base) != 32 || (b_resp_idx - b_resp_base) != 32)
   $fatal(1, "Case 4 expected AW=32 BRESP=32, got AW=%0d BRESP=%0d", aw_cnt - aw_base, b_resp_idx - b_resp_base);
  if ((inj_wr_err_fired - wr_err_base) != 1)
   $fatal(1, "Case 4 expected 1 injected write error, got %0d", inj_wr_err_fired - wr_err_base);
  if (dut.rd_state != 0 || dut.wr_state != 0 || dut.coal_valid != 0 || dut.b_inflight != 0)
   $fatal(1, "Case 4 pipelines not drained: rd=%0d wr=%0d coal=%0d binf=%0d",
          dut.rd_state, dut.wr_state, dut.coal_valid, dut.b_inflight);
  $display("AXI_BURST_PASS tag=err_inj_wr_last_bresp st=0x%08x wr_err_fired=%0d AW=%0d BRESP=%0d",
           st, inj_wr_err_fired - wr_err_base, aw_cnt - aw_base, b_resp_idx - b_resp_base);

  // Case 5: Next-start clears sticky error and produces 0-LSB exact output
  for (i = 0; i < 8 * 8 * 4; i = i + 1) ddr[32'h0008_2000 + i] = 8'h55;
  axil_write(6'h00, 32'h1);
  st = 0;
  for (integer poll = 0; poll < 5000 && !st[1]; poll = poll + 1) axil_read(6'h04, st);
  if (!st[1]) $fatal(1, "Case 5 poll timeout: st=0x%08x", st);
  if (st[2])  $fatal(1, "Case 5 sticky error not cleared on next start: st=0x%08x", st);
  for (r = 0; r < 8; r = r + 1) for (c = 0; c < 8; c = c + 1) begin
   i = 32'h0008_2000 + (r * 8 + c) * 4;
   got_val = {ddr[i+3], ddr[i+2], ddr[i+1], ddr[i]};
   g64 = gold(r, c, 8, 8);
   if ($signed(got_val) !== g64[31:0]) $fatal(1, "Case 5 mismatch (%0d,%0d) got=%0d exp=%0d", r, c, $signed(got_val), g64[31:0]);
  end
  $display("AXI_BURST_PASS tag=err_clear_next_start M=8 K=8 N=8 st=0x%08x", st);

  $display("AXI_BURST_ALL_PASS");
  $finish;
 end
 initial begin #100_000_000; $fatal(1, "tb_gemm_axi_burst timeout"); end
endmodule
