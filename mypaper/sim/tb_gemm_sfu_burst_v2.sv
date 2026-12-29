`timescale 1ns/1ps
// Phase B6: 0-LSB Verification Testbench for gemm_sfu_burst_wrapper_v2 (P=128, 64x32x128)
// Uses a realistic multi-outstanding DDR3-latency AXI4 responder (RD_LAT=26, WR_LAT=12, up to 8 ARs)
// Verifies:
//   - Mode 0: INT32 GEMM (197x64x197 & 64x64x260)
//   - Mode 1: Fused GEMM -> Requant -> GELU (Q7.8) (64x64x192 & 197x64x197) vs Python golden hex
//   - Mode 2: Fused GEMM -> Requant -> Softmax (UQ0.15) (70x32x197 & 197x64x197) vs Python golden hex
//   - Non-64B-aligned output base + canary guards + illegal param reject
module tb_gemm_sfu_burst_v2;
 localparam integer RD_LAT = 26;
 localparam integer WR_LAT = 12;

 reg clk = 0; always #3.333 clk = ~clk; // 150 MHz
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

 wire [31:0] h_araddr;
 wire [7:0] h_arlen;
 wire h_arvalid, h_rready;
 reg h_arready=1, h_rlast=0, h_rvalid=0;
 reg [63:0] h_rdata=0;
 reg [1:0] h_rresp=0;
 integer both_reads=0;
 always @(posedge clk) begin
  if (m_arvalid && m_araddr >= (B_BASE & ~63)) $fatal(1,"B read on HP0");
  if (h_arvalid && h_araddr < (B_BASE & ~63)) $fatal(1,"A read on HP2");
  if (m_rvalid && m_rready && h_rvalid && h_rready) both_reads <= both_reads+1;
 end
 gemm_sfu_burst_wrapper_v2 #(
  .MAX_TM(64), .MAX_TK(32), .MAX_TN(128), .P(128), .BEAT_BYTES(8), .MAX_SFU_LEN(256), .MAX_OUTST_RD(8)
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
  .hp2_araddr(h_araddr), .hp2_arlen(h_arlen),
  .hp2_arvalid(h_arvalid), .hp2_arready(h_arready), .hp2_rready(h_rready),
  .hp2_rdata(h_rdata), .hp2_rlast(h_rlast), .hp2_rvalid(h_rvalid), .hp2_rresp(h_rresp), .hp2_rid(1'b0),
  .m_axi_arid(m_arid), .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize),
  .m_axi_arburst(m_arburst), .m_axi_arlock(m_arlock), .m_axi_arcache(m_arcache),
  .m_axi_arprot(m_arprot), .m_axi_arqos(m_arqos), .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready),
  .m_axi_rid(1'b0), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp), .m_axi_rlast(m_rlast),
  .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready)
 );

 localparam integer MEM_SZ = 2 * 1024 * 1024;
 reg [7:0]  ddr [0:MEM_SZ-1];
 reg [15:0] gold16 [0:197*197-1];
 localparam [31:0] A_BASE = 32'h0000_0003;
 localparam [31:0] B_BASE = 32'h0002_0005;
 // Intentionally non-64B aligned C_BASE (+4 bytes) to stress partial leading/trailing write bursts
 localparam [31:0] C_BASE = 32'h0006_0004;

 integer ar_cnt = 0, aw_cnt = 0, wr_bytes = 0, rd_bytes = 0, max_ar_os = 0;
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

 // Pipelined Multi-Outstanding AXI4-Full Read Burst Responder (up to 16 queued ARs with RD_LAT)
 reg [31:0] rq_addr [0:15];
 reg [7:0]  rq_len  [0:15];
 integer    rq_wait [0:15];
 integer    rq_head = 0, rq_tail = 0, rq_cnt = 0;
 reg        rd_streaming = 0;
 reg [31:0] rd_cur_addr = 0;
 reg [7:0]  rd_rem = 0;
 integer    bk, rqi;
 reg        ar_acc, r_done_now;

 always @(posedge clk) begin
  if (!rstn) begin
   rq_head <= 0; rq_tail <= 0; rq_cnt <= 0;
   rd_streaming <= 0; m_rvalid <= 0; m_rlast <= 0; m_arready <= 1;
  end else begin
   // Decrement latency timers on all queued ARs
   for (rqi = 0; rqi < rq_cnt; rqi = rqi + 1) begin
    if (rq_wait[(rq_head + rqi) & 15] > 0)
     rq_wait[(rq_head + rqi) & 15] <= rq_wait[(rq_head + rqi) & 15] - 1;
   end

   ar_acc = m_arvalid && m_arready;
   if (ar_acc) begin
    if (m_araddr[11:0] + ((m_arlen + 1) * 8) > 4096)
     $fatal(1, "AXI4 4KB read boundary violation addr=0x%08x len=%0d", m_araddr, m_arlen);
    rq_addr[rq_tail] <= m_araddr;
    rq_len[rq_tail]  <= m_arlen;
    rq_wait[rq_tail] <= RD_LAT;
    rq_tail          <= (rq_tail + 1) & 15;
    ar_cnt           <= ar_cnt + 1;
    rd_bytes         <= rd_bytes + (m_arlen + 1) * 8;
   end

   r_done_now = 1'b0;
   if (rd_streaming) begin
    if (m_rvalid && m_rready) begin
     if (m_rlast) begin
      m_rvalid     <= 1'b0;
      m_rlast      <= 1'b0;
      rd_streaming <= 1'b0;
      r_done_now   = 1'b1;
     end else begin
      rd_cur_addr <= rd_cur_addr + 32'd8;
      rd_rem      <= rd_rem - 8'd1;
      for (bk = 0; bk < 8; bk = bk + 1) m_rdata[8*bk +: 8] <= ddr[rd_cur_addr + 32'd8 + bk];
      m_rlast     <= (rd_rem == 8'd1);
     end
    end
   end

   // Start next ready burst back-to-back if possible
   if ((!rd_streaming || r_done_now) && ((rq_cnt - (r_done_now ? 1 : 0)) > 0)) begin
    if (rq_wait[(rq_head + (r_done_now ? 1 : 0)) & 15] <= 1) begin
     rd_streaming <= 1'b1;
     rd_cur_addr  <= rq_addr[(rq_head + (r_done_now ? 1 : 0)) & 15];
     rd_rem       <= rq_len[(rq_head + (r_done_now ? 1 : 0)) & 15];
     for (bk = 0; bk < 8; bk = bk + 1)
      m_rdata[8*bk +: 8] <= ddr[rq_addr[(rq_head + (r_done_now ? 1 : 0)) & 15] + bk];
     m_rvalid     <= 1'b1;
     m_rlast      <= (rq_len[(rq_head + (r_done_now ? 1 : 0)) & 15] == 8'd0);
    end
   end

   if (r_done_now) rq_head <= (rq_head + 1) & 15;
   case ({ar_acc, r_done_now})
    2'b10: begin
     rq_cnt <= rq_cnt + 1;
     if (rq_cnt + 1 > max_ar_os) max_ar_os <= rq_cnt + 1;
    end
    2'b01: rq_cnt <= rq_cnt - 1;
    default: begin end
   endcase
   m_arready <= ((rq_cnt + (ar_acc ? 1 : 0) - (r_done_now ? 1 : 0)) < 14);
  end
 end

 integer h_ar_cnt=0, h_rd_bytes=0, h_max_ar_os=0;
 // Pipelined Multi-Outstanding AXI4-Full Read Burst Responder (up to 16 queued ARs with RD_LAT)
 reg [31:0] h_rq_addr [0:15];
 reg [7:0]  h_rq_len  [0:15];
 integer    h_rq_wait [0:15];
 integer    h_rq_head = 0, h_rq_tail = 0, h_rq_cnt = 0;
 reg        h_rd_streaming = 0;
 reg [31:0] h_rd_cur_addr = 0;
 reg [7:0]  h_rd_rem = 0;
 integer    h_bk, h_rqi;
 reg        h_ar_acc, h_r_done_now;

 always @(posedge clk) begin
  if (!rstn) begin
   h_rq_head <= 0; h_rq_tail <= 0; h_rq_cnt <= 0;
   h_rd_streaming <= 0; h_rvalid <= 0; h_rlast <= 0; h_arready <= 1;
  end else begin
   // Decrement latency timers on all queued ARs
   for (h_rqi = 0; h_rqi < h_rq_cnt; h_rqi = h_rqi + 1) begin
    if (h_rq_wait[(h_rq_head + h_rqi) & 15] > 0)
     h_rq_wait[(h_rq_head + h_rqi) & 15] <= h_rq_wait[(h_rq_head + h_rqi) & 15] - 1;
   end

   h_ar_acc = h_arvalid && h_arready;
   if (h_ar_acc) begin
    if (h_araddr[11:0] + ((h_arlen + 1) * 8) > 4096)
     $fatal(1, "AXI4 4KB read boundary violation addr=0x%08x len=%0d", h_araddr, h_arlen);
    h_rq_addr[h_rq_tail] <= h_araddr;
    h_rq_len[h_rq_tail]  <= h_arlen;
    h_rq_wait[h_rq_tail] <= RD_LAT;
    h_rq_tail          <= (h_rq_tail + 1) & 15;
    h_ar_cnt           <= h_ar_cnt + 1;
    h_rd_bytes         <= h_rd_bytes + (h_arlen + 1) * 8;
   end

   h_r_done_now = 1'b0;
   if (h_rd_streaming) begin
    if (h_rvalid && h_rready) begin
     if (h_rlast) begin
      h_rvalid     <= 1'b0;
      h_rlast      <= 1'b0;
      h_rd_streaming <= 1'b0;
      h_r_done_now   = 1'b1;
     end else begin
      h_rd_cur_addr <= h_rd_cur_addr + 32'd8;
      h_rd_rem      <= h_rd_rem - 8'd1;
      for (h_bk = 0; h_bk < 8; h_bk = h_bk + 1) h_rdata[8*h_bk +: 8] <= ddr[h_rd_cur_addr + 32'd8 + h_bk];
      h_rlast     <= (h_rd_rem == 8'd1);
     end
    end
   end

   // Start next ready burst back-to-back if possible
   if ((!h_rd_streaming || h_r_done_now) && ((h_rq_cnt - (h_r_done_now ? 1 : 0)) > 0)) begin
    if (h_rq_wait[(h_rq_head + (h_r_done_now ? 1 : 0)) & 15] <= 1) begin
     h_rd_streaming <= 1'b1;
     h_rd_cur_addr  <= h_rq_addr[(h_rq_head + (h_r_done_now ? 1 : 0)) & 15];
     h_rd_rem       <= h_rq_len[(h_rq_head + (h_r_done_now ? 1 : 0)) & 15];
     for (h_bk = 0; h_bk < 8; h_bk = h_bk + 1)
      h_rdata[8*h_bk +: 8] <= ddr[h_rq_addr[(h_rq_head + (h_r_done_now ? 1 : 0)) & 15] + h_bk];
     h_rvalid     <= 1'b1;
     h_rlast      <= (h_rq_len[(h_rq_head + (h_r_done_now ? 1 : 0)) & 15] == 8'd0);
    end
   end

   if (h_r_done_now) h_rq_head <= (h_rq_head + 1) & 15;
   case ({h_ar_acc, h_r_done_now})
    2'b10: begin
     h_rq_cnt <= h_rq_cnt + 1;
     if (h_rq_cnt + 1 > h_max_ar_os) h_max_ar_os <= h_rq_cnt + 1;
    end
    2'b01: h_rq_cnt <= h_rq_cnt - 1;
    default: begin end
   endcase
   h_arready <= ((h_rq_cnt + (h_ar_acc ? 1 : 0) - (h_r_done_now ? 1 : 0)) < 14);
  end
 end

 // Pipelined Multi-Beat AXI4-Full Write Burst Responder
 reg        wr_aw_active = 0;
 reg [31:0] wr_cur_addr = 0;
 reg [7:0]  wr_rem_beats = 0;
 integer    b_delay_q [0:31];
 integer    bq_head = 0, bq_tail = 0, bq_cnt = 0;
 integer    wbi, qi, wb_inc;
 reg        aw_taken, w_last_taken;
 reg [31:0] w_addr_use;
 always @(posedge clk) begin
  if (!rstn) begin
   m_awready <= 1'b1; m_wready <= 1'b1; m_bvalid <= 1'b0;
   wr_aw_active <= 1'b0; wr_cur_addr <= 32'd0; wr_rem_beats <= 8'd0;
   bq_head <= 0; bq_tail <= 0; bq_cnt <= 0;
  end else begin
   for (qi = 0; qi < bq_cnt; qi = qi + 1) begin
    if (b_delay_q[(bq_head + qi) & 31] > 0)
     b_delay_q[(bq_head + qi) & 31] <= b_delay_q[(bq_head + qi) & 31] - 1;
   end

   m_wready <= dut.reg_K!=5 || (e2e_cyc%5!=2);
   aw_taken = m_awvalid && m_awready;
   if (aw_taken) begin
    if (m_awaddr[11:0] + ((m_awlen + 1) * 8) > 4096)
     $fatal(1, "AXI4 4KB write boundary violation addr=0x%08x len=%0d", m_awaddr, m_awlen);
    aw_cnt       <= aw_cnt + 1;
    wr_cur_addr  <= m_awaddr;
    wr_rem_beats <= m_awlen;
    wr_aw_active <= 1'b1;
    m_awready    <= 1'b0;
   end

   w_last_taken = 1'b0;
   if (m_wvalid && m_wready && (wr_aw_active || aw_taken)) begin
    w_addr_use = aw_taken ? m_awaddr : wr_cur_addr;
    wb_inc = 0;
    for (wbi = 0; wbi < 8; wbi = wbi + 1) begin
     if (m_wstrb[wbi]) begin
      ddr[w_addr_use + wbi] <= m_wdata[8*wbi +: 8];
      wb_inc = wb_inc + 1;
     end
    end
    wr_bytes <= wr_bytes + wb_inc;
    if (m_wlast) begin
     if ((aw_taken ? m_awlen : wr_rem_beats) != 8'd0)
      $fatal(1, "AXI4 WLAST asserted early! rem=%0d", aw_taken ? m_awlen : wr_rem_beats);
     wr_aw_active <= 1'b0;
     m_awready    <= 1'b1;
     w_last_taken = 1'b1;
    end else begin
     if ((aw_taken ? m_awlen : wr_rem_beats) == 8'd0)
      $fatal(1, "AXI4 WLAST missing on final beat!");
     wr_cur_addr  <= w_addr_use + 32'd8;
     wr_rem_beats <= (aw_taken ? m_awlen : wr_rem_beats) - 8'd1;
    end
   end

   if (m_bvalid && m_bready) begin
    bq_head <= (bq_head + 1) & 31;
    if (w_last_taken) begin
     b_delay_q[bq_tail] <= WR_LAT;
     bq_tail            <= (bq_tail + 1) & 31;
     m_bvalid           <= (bq_cnt > 1) && (b_delay_q[(bq_head + 1) & 31] <= 1);
    end else begin
     bq_cnt   <= bq_cnt - 1;
     m_bvalid <= (bq_cnt > 1) && (b_delay_q[(bq_head + 1) & 31] <= 1);
    end
   end else begin
    if (w_last_taken) begin
     b_delay_q[bq_tail] <= WR_LAT;
     bq_tail            <= (bq_tail + 1) & 31;
     bq_cnt             <= bq_cnt + 1;
    end
    if (bq_cnt > 0 && b_delay_q[bq_head] <= 1) m_bvalid <= 1'b1;
   end
  end
 end

 // AXI4-Lite tasks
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
  input string tag, input integer fmode,
  input integer m, input integer k, input integer n,
  input integer tm, input integer tk, input integer tn
 );
  reg [31:0] st;
  begin
   axil_wr(7'h08, m); axil_wr(7'h0C, k); axil_wr(7'h10, n);
   axil_wr(7'h14, tm | (tk << 8) | (tn << 16));
   axil_wr(7'h18, A_BASE); axil_wr(7'h1C, B_BASE); axil_wr(7'h20, C_BASE);
   axil_wr(7'h40, fmode); axil_wr(7'h44, 32'sd32); axil_wr(7'h48, 10);
   axil_wr(7'h00, 32'd1);
   repeat(20) @(posedge clk);
   axil_rd(7'h04, st);
   if (st !== 32'h6 || dut.core_busy || dut.fuse_busy_all)
    $fatal(1, "%0s expected clean reject STATUS=0x6 got=0x%0h", tag, st);
   $display("B6_FUSED_PASS tag=%0s mode=%0d st=0x%0h (rejected_cleanly)", tag, fmode, st);
  end
 endtask

 task run_case(
  input string tag, input integer fmode,
  input integer m, input integer k, input integer n,
  input integer tm, input integer tk, input integer tn,
  input signed [31:0] rq_m, input integer rq_s,
  input string hex_name
 );
  integer i, r, c, q, t, cyc_total, f_elems, out_bytes;
  reg [31:0] st, c_lo, load_c, svc, stall, ov, wall;
  reg signed [63:0] acc;
  reg [15:0] got16;
  reg signed [31:0] got32;
  string full_path;
  begin
   if (fmode==1 && m==1 && k==1 && n==1) begin
    gold16[0]=16'd14152; // GELU saturates to identity at this positive input.
   end else if (fmode==2 && rq_m==0) begin
    for (i=0;i<m*n;i=i+1) gold16[i]=16'd128;
   end else if (fmode != 0) begin
    if (hex_dir.len() > 0) full_path = {hex_dir, "/", hex_name};
    else                   full_path = hex_name;
    $readmemh(full_path, gold16, 0, m*n - 1);
   end
   out_bytes = m * n * ((fmode == 0) ? 4 : 2);
   for (i = 0; i < m*k; i = i + 1) ddr[A_BASE + i] = av(i);
   for (i = 0; i < k*n; i = i + 1) ddr[B_BASE + i] = bv(i);
   for (i = 0; i < out_bytes; i = i + 1) ddr[C_BASE + i] = 8'hA5;
   // Canary guards immediately before and after output region
   ddr[C_BASE - 4] = 8'hDE; ddr[C_BASE - 3] = 8'hAD; ddr[C_BASE - 2] = 8'hBE; ddr[C_BASE - 1] = 8'hEF;
   ddr[C_BASE + out_bytes + 0] = 8'hCA; ddr[C_BASE + out_bytes + 1] = 8'hFE;
   ddr[C_BASE + out_bytes + 2] = 8'hBA; ddr[C_BASE + out_bytes + 3] = 8'hBE;

   h_ar_cnt=0; h_rd_bytes=0; h_max_ar_os=0; both_reads=0;
   ar_cnt = 0; aw_cnt = 0; rd_bytes = 0; wr_bytes = 0; max_ar_os = 0;

   axil_wr(7'h08, m); axil_wr(7'h0C, k); axil_wr(7'h10, n);
   axil_wr(7'h14, tm | (tk << 8) | (tn << 16));
   axil_wr(7'h18, A_BASE); axil_wr(7'h1C, B_BASE); axil_wr(7'h20, C_BASE);
   axil_wr(7'h40, fmode); axil_wr(7'h44, rq_m); axil_wr(7'h48, rq_s);
   axil_wr(7'h00, 32'd1);

   t = 0; st = 0;
   while (!st[1] && t < 3000000) begin
    axil_rd(7'h04, st);
    t = t + 1;
   end
   if (!st[1] || st[2]) $fatal(1, "%0s failed status=0x%0h t=%0d", tag, st, t);
   axil_rd(7'h24, c_lo);
   axil_rd(7'h2C, load_c);
   axil_rd(7'h4C, f_elems);
   cyc_total = c_lo;
   axil_rd(7'h50,svc); axil_rd(7'h54,stall); axil_rd(7'h58,ov); axil_rd(7'h5c,wall);
   if (!both_reads || !ar_cnt || !h_ar_cnt) $fatal(1,"dual HP overlap missing");
   if (wall<c_lo || wall+1!=e2e_cyc || ov>svc || svc+stall>wall ||
       (fmode==2 && (!svc || !ov)) || (fmode!=2 && (svc || stall || ov)))
    $fatal(1,"bad counters %d %d %d %d e2e=%d",svc,stall,ov,wall,e2e_cyc);
   $display("B6_FUSED_METRICS %s service=%d blocked=%d overlap=%d wall=%d hp2_ar=%d concurrent=%d",
             tag,svc,stall,ov,wall,h_ar_cnt,both_reads);

   if (ddr[C_BASE - 4] !== 8'hDE || ddr[C_BASE - 3] !== 8'hAD ||
       ddr[C_BASE - 2] !== 8'hBE || ddr[C_BASE - 1] !== 8'hEF ||
       ddr[C_BASE + out_bytes + 0] !== 8'hCA || ddr[C_BASE + out_bytes + 1] !== 8'hFE ||
       ddr[C_BASE + out_bytes + 2] !== 8'hBA || ddr[C_BASE + out_bytes + 3] !== 8'hBE)
    $fatal(1, "%0s canary corrupted around C_BASE!", tag);

   if (fmode == 0) begin
    for (r = 0; r < m; r = r + 1) begin
     for (c = 0; c < n; c = c + 1) begin
      acc = 0;
      for (q = 0; q < k; q = q + 1) begin
       acc = acc + $signed(ddr[A_BASE + r*k + q]) * $signed(ddr[B_BASE + q*n + c]);
      end
      got32 = {ddr[C_BASE + (r*n + c)*4 + 3], ddr[C_BASE + (r*n + c)*4 + 2],
               ddr[C_BASE + (r*n + c)*4 + 1], ddr[C_BASE + (r*n + c)*4 + 0]};
      if (got32 !== acc[31:0])
       $fatal(1, "%0s mode0 mismatch (%0d,%0d) got=%0d exp=%0d", tag, r, c, got32, acc[31:0]);
     end
    end
   end else begin
    if (f_elems !== m*n) $fatal(1, "%0s fuse_elems=%0d exp=%0d", tag, f_elems, m*n);
    for (i = 0; i < m*n; i = i + 1) begin
     got16 = {ddr[C_BASE + i*2 + 1], ddr[C_BASE + i*2 + 0]};
     if (got16 !== gold16[i])
      $fatal(1, "%0s mode%0d mismatch idx=%0d got=0x%04x exp=0x%04x", tag, fmode, i, got16, gold16[i]);
    end
   end

   if (wr_bytes !== out_bytes)
    $fatal(1, "%0s wr_bytes=%0d exp=%0d", tag, wr_bytes, out_bytes);

   $display("B6_FUSED_PASS tag=%0s mode=%0d %0dx%0dx%0d core_cyc=%0d load_cyc=%0d e2e_cyc=%0d hp0_ar=%0d max_ar_os=%0d aw=%0d hp0_rdB=%0d wrB=%0d",
            tag, fmode, m, k, n, cyc_total, load_c, e2e_cyc, ar_cnt, max_ar_os, aw_cnt, rd_bytes, wr_bytes);
  end
 endtask

 task bus_fault(input integer port);
  reg [31:0] status;
  integer t;
  begin
   m_rresp = port==0 ? 3 : 0;
   h_rresp = port==2 ? 2 : 0;
   m_bresp = port==1 ? 2 : 0;
   axil_wr(7'h08,70); axil_wr(7'h0c,32); axil_wr(7'h10,197);
   axil_wr(7'h40,2); axil_wr(7'h00,1);
   status=0;
   for (t=0; t<30000 && !status[1]; t=t+1) axil_rd(7'h04,status);
   if (status!==6 || rq_cnt || h_rq_cnt || bq_cnt || dut.wr_pipeline_busy)
    $fatal(1,"abort port=%d st=%h",port,status);
   m_rresp=0; h_rresp=0; m_bresp=0;
   $display("B6_FUSED_PASS error_recovery port=%d",port);
  end
 endtask

 initial begin
  if (!$value$plusargs("HEX_DIR=%s", hex_dir)) hex_dir = "";
  repeat(30) @(posedge clk); // wait past glbl.GSR 100 ns
  rstn = 1;
  repeat(5) @(posedge clk);

  // Illegal parameter rejection checks
  check_illegal("err_mode1_k0", 1, 1, 0, 1, 64, 32, 128);
  check_illegal("err_mode2_n257", 2, 1, 1, 257, 64, 32, 128);

  bus_fault(0); bus_fault(2);
  run_case("m0_single",0,1,1,1,64,32,128,1,0,"");
  run_case("m1_single",1,1,1,1,64,32,128,1,0,"");
  run_case("m1_repeat",1,1,1,1,64,32,128,1,0,"");
  // Mode 0: INT32 GEMM (197x64x197 with 64x32x128 tile, P=128)
  run_case("m0_qk_197x64x197",    0, 197, 64, 197, 64, 32, 128, 32'sd1, 0, "");
  // Mode 0: Multi-N-tile (>2*P=256) odd tail + multi-K-tile (64x64x260)
  run_case("m0_multi_n_64x64x260", 0,  64, 64, 260, 64, 32, 128, 32'sd1, 0, "");

  // Mode 1: Fused GEMM -> Requant -> GELU (Q7.8) against Python golden hex
  run_case("m1_gelu_64x64x192",   1,  64, 64, 192, 64, 32, 128, 32'sd32, 10, "fused_m1_64x64x192_gold.hex");
  run_case("m1_gelu_197x64x197",  1, 197, 64, 197, 64, 32, 128, 32'sd32, 10, "fused_m1_197x64x197_gold.hex");

  // Mode 2: Fused GEMM -> Requant -> Softmax (UQ0.15) against Python golden hex (rq_mult=40, rq_shift=10)
  bus_fault(1);
  run_case("m2_sm_70x32x197",     2,  70, 32, 197, 64, 32, 128, 32'sd40, 10, "fused_m2_70x32x197_gold.hex");
  run_case("m2_sm_197x64x197",    2, 197, 64, 197, 64, 32, 128, 32'sd40, 10, "fused_m2_197x64x197_gold.hex");

  // 128 equal maxima per half-tree, non-power-of-two TM, stalled W channel.
  run_case("m2_equal_7x5x256", 2, 7, 5, 256, 3, 5, 128, 0, 0, "");
  $display("B6_FUSED_ALL_PASS");
  $finish;
 end
endmodule
