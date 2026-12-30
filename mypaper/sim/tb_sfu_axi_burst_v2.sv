`timescale 1ns/1ps
// Phase B6: 0-LSB AXI4 Burst Co-Verification for sfu_axi_burst_wrapper_v2
// Uses a realistic DDR3-latency multi-beat AXI4 responder (RD_LAT=26, WR_LAT=12)
// and verifies:
//   - All 227,929 real DeiT-Tiny Block-0 elements (LayerNorm 197x192, Softmax 197x197, GELU 197x768)
//   - Non-64B / non-8B aligned 2-byte base addresses + canary guards around output tensor
//   - Edge cases (const-row LN, L=1 Softmax, extreme GELU) + illegal parameter rejection
module tb_sfu_axi_burst_v2;
 localparam integer RD_LAT = 26;
 localparam integer WR_LAT = 12;

 reg aclk = 0; always #3.333 aclk = ~aclk; // 150 MHz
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

 sfu_axi_burst_wrapper_v2 #(.MAX_LEN(256)) dut (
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

 integer ar_cnt = 0, aw_cnt = 0, rd_beats = 0, wr_beats = 0;

 // Read error injection controls (driven only from initial block)
 reg        inj_rd_force_decerr = 1'b0;
 reg        inj_rd_addr_err_en  = 1'b0;
 reg [31:0] inj_rd_err_addr     = 32'd0;
 reg [2:0]  inj_rd_err_beat     = 3'd3;

 // Read error tracking (driven only from Read Responder always block)
 reg [31:0] rd_burst_base     = 32'd0;
 reg [2:0]  rd_beat_cnt       = 3'd0;
 integer    rd_err_beats_seen = 0;

 // Latency-modeled AXI4-Full Read Burst Responder
 reg        rd_act = 0;
 reg [31:0] rd_cur_addr = 0;
 reg [7:0]  rd_rem = 0;
 integer    rd_wait = 0, k;
 always @(posedge aclk) begin
  if (!aresetn) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_rdata <= 64'd0; m_rresp <= 2'b00;
   rd_act <= 1'b0; rd_wait <= 0; rd_burst_base <= 32'd0; rd_beat_cnt <= 3'd0; rd_err_beats_seen <= 0;
  end else if (!rd_act) begin
   m_arready <= 1'b1; m_rvalid <= 1'b0; m_rresp <= 2'b00;
   if (m_arvalid && m_arready) begin
    if (m_araddr[11:0] + ((m_arlen + 1) * 8) > 4096)
     $fatal(1, "AXI4 4KB read boundary violation addr=0x%08x len=%0d", m_araddr, m_arlen);
    m_arready     <= 1'b0;
    rd_act        <= 1'b1;
    rd_burst_base <= m_araddr;
    rd_cur_addr   <= m_araddr;
    rd_rem        <= m_arlen;
    rd_beat_cnt   <= 3'd0;
    rd_wait       <= RD_LAT;
    ar_cnt        <= ar_cnt + 1;
   end
  end else if (rd_wait > 0) begin
   rd_wait <= rd_wait - 1;
   if (rd_wait == 1) begin
    for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[rd_cur_addr + k];
    m_rresp  <= (inj_rd_force_decerr ||
                 (inj_rd_addr_err_en && (rd_burst_base == inj_rd_err_addr) && (inj_rd_err_beat == 3'd0)))
                ? 2'b11 : 2'b00;
    m_rvalid <= 1'b1;
    m_rlast  <= (rd_rem == 8'd0);
   end
  end else if (m_rvalid && m_rready) begin
   rd_beats <= rd_beats + 1;
   if (m_rresp[1]) rd_err_beats_seen <= rd_err_beats_seen + 1;
   if (rd_rem == 8'd0) begin
    rd_act <= 1'b0; m_rvalid <= 1'b0; m_rlast <= 1'b0; m_rresp <= 2'b00; rd_beat_cnt <= 3'd0; m_arready <= 1'b1;
   end else begin
    rd_rem      <= rd_rem - 8'd1;
    rd_beat_cnt <= rd_beat_cnt + 3'd1;
    rd_cur_addr <= rd_cur_addr + 32'd8;
    for (k = 0; k < 8; k = k + 1) m_rdata[8*k +: 8] <= ddr[rd_cur_addr + 32'd8 + k];
    m_rresp     <= (inj_rd_force_decerr ||
                    (inj_rd_addr_err_en && (rd_burst_base == inj_rd_err_addr) && ((rd_beat_cnt + 3'd1) == inj_rd_err_beat)))
                   ? 2'b11 : 2'b00;
    m_rlast     <= (rd_rem == 8'd1);
   end
  end
 end

 // Pipelined Multi-Beat AXI4-Full Write Burst Responder (AW/W independent + WR_LAT BRESP queue)
 reg        wr_aw_active = 0;
 reg [31:0] wr_cur_addr = 0;
 reg [7:0]  wr_rem_beats = 0;
 integer    b_delay_q [0:31];
 integer    bq_head = 0, bq_tail = 0, bq_cnt = 0;
 integer    wbi, qi;
 reg        aw_taken, w_last_taken;
 reg [31:0] w_addr_use;
 always @(posedge aclk) begin
  if (!aresetn) begin
   m_awready    <= 1'b1;
   m_wready     <= 1'b1;
   m_bvalid     <= 1'b0;
   wr_aw_active <= 1'b0;
   wr_cur_addr  <= 32'd0;
   wr_rem_beats <= 8'd0;
   bq_head      <= 0;
   bq_tail      <= 0;
   bq_cnt       <= 0;
  end else begin
   // Tick pending BRESP delays
   for (qi = 0; qi < bq_cnt; qi = qi + 1) begin
    if (b_delay_q[(bq_head + qi) & 31] > 0)
     b_delay_q[(bq_head + qi) & 31] <= b_delay_q[(bq_head + qi) & 31] - 1;
   end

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
    for (wbi = 0; wbi < 8; wbi = wbi + 1) begin
     if (m_wstrb[wbi]) ddr[w_addr_use + wbi] <= m_wdata[8*wbi +: 8];
    end
    wr_beats <= wr_beats + 1;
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

   // Update BRESP queue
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
  output [31:0] cyc_out, output [31:0] core_cyc_out, output [31:0] elems_out
 );
  reg [31:0] st;
  begin
   ar_cnt = 0; aw_cnt = 0; rd_beats = 0; wr_beats = 0;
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
   if (st[2]) $fatal(1, "SFU burst error bit set! mode=%0d len=%0d rows=%0d", mode, vec_len, num_rows);
   axil_read(6'h24, cyc_out);
   axil_read(6'h30, core_cyc_out);
   axil_read(6'h2C, elems_out);
   if (elems_out !== vec_len*num_rows || st!==2 || core_cyc_out>cyc_out)
    $fatal(1,"invalid SFU mode=%d len=%d rows=%d st=%h el=%d cyc=%d core=%d",mode,vec_len,num_rows,st,elems_out,cyc_out,core_cyc_out);
  end
 endtask

 integer i, ar_before, err_before, poll;
 reg [31:0] cyc, ccyc, elems, st_chk;
 reg [15:0] got, exp;

 // Intentionally non-64B, non-8B aligned 2-byte addresses + canary bytes before/after output
 localparam [31:0] IN_ADDR  = 32'h0001_0006;
 localparam [31:0] GAM_ADDR = 32'h000A_0002;
 localparam [31:0] BET_ADDR = 32'h000B_003C;
 localparam [31:0] OUT_ADDR = 32'h0010_0006;

 initial begin
  $readmemh("sfu_ln_in.hex",    ln_in);
  $readmemh("sfu_ln_gamma.hex", ln_gamma);
  $readmemh("sfu_ln_beta.hex",  ln_beta);
  $readmemh("sfu_ln_gold.hex",  ln_gold);
  $readmemh("sfu_sm_in.hex",    sm_in);
  $readmemh("sfu_sm_gold.hex",  sm_gold);
  $readmemh("sfu_ge_in.hex",    ge_in);
  $readmemh("sfu_ge_gold.hex",  ge_gold);

  for (i = 0; i < DDR_SIZE; i = i + 1) ddr[i] = 8'h5A;
  repeat(10) @(negedge aclk); aresetn = 1'b1;

  // Case 1: Real DeiT-Tiny Block-0 LayerNorm (197 x 192 = 37,824 elems)
  for (i = 0; i < 192; i = i + 1) begin
   write_u16(GAM_ADDR + 2*i, ln_gamma[i]);
   write_u16(BET_ADDR + 2*i, ln_beta[i]);
  end
  for (i = 0; i < 197*192; i = i + 1) write_u16(IN_ADDR + 2*i, ln_in[i]);
  write_u16(OUT_ADDR - 2, 16'hBEEF);
  write_u16(OUT_ADDR + 2*197*192, 16'hCAFE);
  run_sfu_job(2'd2, 16'd192, 16'd197, IN_ADDR, OUT_ADDR, GAM_ADDR, BET_ADDR, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR - 2) !== 16'hBEEF || read_u16(OUT_ADDR + 2*197*192) !== 16'hCAFE)
   $fatal(1, "LayerNorm canary corrupted!");
  for (i = 0; i < 197*192; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = ln_gold[i];
   if (got !== exp) $fatal(1, "LayerNorm mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end
  $display("B6_SFU_PASS layernorm rows=197 len=192 elems=%0d total_cyc=%0d core_cyc=%0d ar=%0d aw=%0d",
           elems, cyc, ccyc, ar_cnt, aw_cnt);

  // Case 2: Real DeiT-Tiny Block-0 Softmax (197 x 197 = 38,809 elems)
  for (i = 0; i < 197*197; i = i + 1) write_u16(IN_ADDR + 2*i, sm_in[i]);
  write_u16(OUT_ADDR - 2, 16'hBEEF);
  write_u16(OUT_ADDR + 2*197*197, 16'hCAFE);
  run_sfu_job(2'd1, 16'd197, 16'd197, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR - 2) !== 16'hBEEF || read_u16(OUT_ADDR + 2*197*197) !== 16'hCAFE)
   $fatal(1, "Softmax canary corrupted!");
  for (i = 0; i < 197*197; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = sm_gold[i];
   if (got !== exp) $fatal(1, "Softmax mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end
  $display("B6_SFU_PASS softmax rows=197 len=197 elems=%0d total_cyc=%0d core_cyc=%0d ar=%0d aw=%0d",
           elems, cyc, ccyc, ar_cnt, aw_cnt);

  // Case 3: Real DeiT-Tiny Block-0 GELU (197 x 768 = 151,296 elems)
  for (i = 0; i < 197*768; i = i + 1) write_u16(IN_ADDR + 2*i, ge_in[i]);
  write_u16(OUT_ADDR - 2, 16'hBEEF);
  write_u16(OUT_ADDR + 2*197*768, 16'hCAFE);
  run_sfu_job(2'd0, 16'd768, 16'd197, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR - 2) !== 16'hBEEF || read_u16(OUT_ADDR + 2*197*768) !== 16'hCAFE)
   $fatal(1, "GELU canary corrupted!");
  for (i = 0; i < 197*768; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = ge_gold[i];
   if (got !== exp) $fatal(1, "GELU mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end
  $display("B6_SFU_PASS gelu rows=197 len=768 elems=%0d total_cyc=%0d core_cyc=%0d ar=%0d aw=%0d",
           elems, cyc, ccyc, ar_cnt, aw_cnt);

  // Case 4: Edge cases (const LN, L=1 Softmax, extreme GELU, illegal param reject)
  for (i = 0; i < 192; i = i + 1) begin
   write_u16(IN_ADDR  + 2*i, 16'd1234);
   write_u16(GAM_ADDR + 2*i, 16'd256);
   write_u16(BET_ADDR + 2*i, -16'sd321);
  end
  run_sfu_job(2'd2, 16'd192, 16'd1, IN_ADDR, OUT_ADDR, GAM_ADDR, BET_ADDR, cyc, ccyc, elems);
  for (i = 0; i < 192; i = i + 1) begin
   if (read_u16(OUT_ADDR + 2*i) !== 16'hFEBF) $fatal(1, "Const LN mismatch idx=%0d", i);
  end

  // Consecutive odd rows cross a 64B line; each row has a single-lane tail.
  for (i=0;i<65;i=i+1) write_u16(IN_ADDR+2*i, i/5-12345);
  for (i=0;i<5;i=i+1) write_u16(BET_ADDR+2*i, i+3);
  write_u16(OUT_ADDR-2,16'hBEEF);
  write_u16(OUT_ADDR+130,16'hCAFE);
  run_sfu_job(2,5,13,IN_ADDR,OUT_ADDR,GAM_ADDR,BET_ADDR,cyc,ccyc,elems);
  for (i=0;i<65;i=i+1)
   if (read_u16(OUT_ADDR+2*i)!==i%5+3) $fatal(1,"LN odd tail idx=%d",i);
  if (read_u16(OUT_ADDR-2)!==16'hBEEF || read_u16(OUT_ADDR+130)!==16'hCAFE)
   $fatal(1,"LN odd tail guard");
  $display("B6_SFU_PASS ln_odd_tail");
  write_u16(IN_ADDR, -16'sd12345);
  run_sfu_job(2'd1, 16'd1, 16'd1, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR) !== 16'h8000) $fatal(1, "L=1 Softmax mismatch");

  write_u16(IN_ADDR + 0, 16'h8000);
  write_u16(IN_ADDR + 2, 16'h0000);
  write_u16(IN_ADDR + 4, 16'h7FFF);
  run_sfu_job(2'd0, 16'd3, 16'd1, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR + 0) !== 16'h0000 || read_u16(OUT_ADDR + 2) !== 16'h0000 || read_u16(OUT_ADDR + 4) !== 16'h7FFF)
   $fatal(1, "GELU edge mismatch");

  axil_write(6'h08, 32'd1);
  axil_write(6'h0C, 32'd257);
  axil_write(6'h10, 32'd1);
  axil_write(6'h00, 32'd1);
  repeat(10) @(posedge aclk);
  axil_read(6'h04, st_chk);
  if (st_chk !== 32'h6) $fatal(1, "Expected STATUS=0x6 got 0x%0h", st_chk);

  $display("B6_SFU_PASS edges=ok illegal_reject=0x%0h", st_chk);

  // Case 5: Persistent read DECERR on 1x1 GELU @ 0x10006 (must abort without infinite retries)
  ar_before  = ar_cnt;
  err_before = rd_err_beats_seen;
  inj_rd_force_decerr = 1'b1;
  axil_write(6'h08, 32'd0);
  axil_write(6'h0C, 32'd1);
  axil_write(6'h10, 32'd1);
  axil_write(6'h14, IN_ADDR);
  axil_write(6'h18, OUT_ADDR);
  axil_write(6'h00, 32'd1);
  st_chk = 32'd0;
  for (poll = 0; poll < 500 && !st_chk[1]; poll = poll + 1) axil_read(6'h04, st_chk);
  if (st_chk !== 32'h6)
   $fatal(1, "Case 5 persistent DECERR failed: st=0x%0h ar_delta=%0d err_beats=%0d mstate=%0d axr=%0d",
          st_chk, ar_cnt - ar_before, rd_err_beats_seen - err_before, dut.mstate, dut.axr_state);
  if ((ar_cnt - ar_before) != 1)
   $fatal(1, "Case 5 expected exactly 1 AR (no retry), got %0d", ar_cnt - ar_before);
  if ((rd_err_beats_seen - err_before) != 8)
   $fatal(1, "Case 5 expected 8 drained DECERR beats, got %0d", rd_err_beats_seen - err_before);
  if (dut.mstate != 0 || dut.axr_state != 0 || dut.writer.st_valid != 0 || dut.writer.tx_state != 0 ||
      dut.writer.b_inflight != 0 || dut.core_busy != 0)
   $fatal(1, "Case 5 state not clean: mstate=%0d axr=%0d st_v=%0d tx=%0d binf=%0d sfu=%0d",
          dut.mstate, dut.axr_state, dut.writer.st_valid, dut.writer.tx_state, dut.writer.b_inflight, dut.core_busy);
  inj_rd_force_decerr = 1'b0;
  $display("B6_SFU_PASS err_persist_decerr st=0x%0h ar=%0d err_beats=%0d",
           st_chk, ar_cnt - ar_before, rd_err_beats_seen - err_before);

  // Case 6a: Prefetch read DECERR in GELU (1x64 @ 0x10000, error on prefetched line 0x10040 beat 3)
  for (i = 0; i < 64; i = i + 1) write_u16(32'h0001_0000 + 2*i, ge_in[i]);
  ar_before  = ar_cnt;
  err_before = rd_err_beats_seen;
  inj_rd_addr_err_en = 1'b1;
  inj_rd_err_addr    = 32'h0001_0040;
  inj_rd_err_beat    = 3'd3;
  axil_write(6'h08, 32'd0);
  axil_write(6'h0C, 32'd64);
  axil_write(6'h10, 32'd1);
  axil_write(6'h14, 32'h0001_0000);
  axil_write(6'h18, OUT_ADDR);
  axil_write(6'h00, 32'd1);
  st_chk = 32'd0;
  for (poll = 0; poll < 500 && !st_chk[1]; poll = poll + 1) axil_read(6'h04, st_chk);
  if (st_chk !== 32'h6)
   $fatal(1, "Case 6a GELU prefetch DECERR failed: st=0x%0h ar_delta=%0d err_beats=%0d mstate=%0d axr=%0d",
          st_chk, ar_cnt - ar_before, rd_err_beats_seen - err_before, dut.mstate, dut.axr_state);
  if ((ar_cnt - ar_before) != 2)
   $fatal(1, "Case 6a expected 2 ARs (line0 + prefetch line1), got %0d", ar_cnt - ar_before);
  if ((rd_err_beats_seen - err_before) != 1)
   $fatal(1, "Case 6a expected 1 DECERR beat, got %0d", rd_err_beats_seen - err_before);
  if (dut.mstate != 0 || dut.axr_state != 0 || dut.writer.st_valid != 0 || dut.writer.tx_state != 0 ||
      dut.writer.b_inflight != 0 || dut.core_busy != 0)
   $fatal(1, "Case 6a state not clean: mstate=%0d axr=%0d st_v=%0d tx=%0d binf=%0d sfu=%0d",
          dut.mstate, dut.axr_state, dut.writer.st_valid, dut.writer.tx_state, dut.writer.b_inflight, dut.core_busy);
  $display("B6_SFU_PASS err_prefetch_gelu st=0x%0h ar=%0d err_beats=%0d",
           st_chk, ar_cnt - ar_before, rd_err_beats_seen - err_before);

  // Case 6b: Prefetch read DECERR in Softmax (2x64 @ 0x10000, error on prefetched line 0x10040 beat 3)
  for (i = 0; i < 2*64; i = i + 1) write_u16(32'h0001_0000 + 2*i, sm_in[i]);
  ar_before  = ar_cnt;
  err_before = rd_err_beats_seen;
  axil_write(6'h08, 32'd1);
  axil_write(6'h0C, 32'd64);
  axil_write(6'h10, 32'd2);
  axil_write(6'h14, 32'h0001_0000);
  axil_write(6'h18, OUT_ADDR);
  axil_write(6'h00, 32'd1);
  st_chk = 32'd0;
  for (poll = 0; poll < 500 && !st_chk[1]; poll = poll + 1) axil_read(6'h04, st_chk);
  inj_rd_addr_err_en = 1'b0;
  if (st_chk !== 32'h6)
   $fatal(1, "Case 6b Softmax prefetch DECERR failed: st=0x%0h ar_delta=%0d err_beats=%0d mstate=%0d axr=%0d",
          st_chk, ar_cnt - ar_before, rd_err_beats_seen - err_before, dut.mstate, dut.axr_state);
  if ((ar_cnt - ar_before) != 2)
   $fatal(1, "Case 6b expected 2 ARs (line0 + prefetch line1), got %0d", ar_cnt - ar_before);
  if ((rd_err_beats_seen - err_before) != 1)
   $fatal(1, "Case 6b expected 1 DECERR beat, got %0d", rd_err_beats_seen - err_before);
  if (dut.mstate != 0 || dut.axr_state != 0 || dut.writer.st_valid != 0 || dut.writer.tx_state != 0 ||
      dut.writer.b_inflight != 0 || dut.core_busy != 0)
   $fatal(1, "Case 6b state not clean: mstate=%0d axr=%0d st_v=%0d tx=%0d binf=%0d sfu=%0d",
          dut.mstate, dut.axr_state, dut.writer.st_valid, dut.writer.tx_state, dut.writer.b_inflight, dut.core_busy);
  $display("B6_SFU_PASS err_prefetch_softmax st=0x%0h ar=%0d err_beats=%0d",
           st_chk, ar_cnt - ar_before, rd_err_beats_seen - err_before);

  // BRESP failure with a following job, without a global reset.
  m_bresp = 2'b10;
  axil_write(6'h08, 2);
  axil_write(6'h0C, 192);
  axil_write(6'h10, 3);
  axil_write(6'h1C, GAM_ADDR);
  axil_write(6'h20, BET_ADDR);
  axil_write(6'h00, 1);
  st_chk = 0;
  for (poll=0;poll<3000 && !st_chk[1];poll=poll+1) axil_read(6'h04,st_chk);
  if (st_chk!==6 || dut.wr_busy_all || dut.rd_busy) $fatal(1,"LN BRESP abort");
  m_bresp = 0;
  $display("B6_SFU_PASS ln_bresp_abort");
  // Case 7: No-global-reset recovery across legal GELU, Softmax, and LayerNorm (0-LSB exact)
  for (i = 0; i < 64; i = i + 1) write_u16(IN_ADDR + 2*i, ge_in[i]);
  write_u16(OUT_ADDR - 2, 16'hBEEF);
  write_u16(OUT_ADDR + 2*64, 16'hCAFE);
  run_sfu_job(2'd0, 16'd64, 16'd1, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR - 2) !== 16'hBEEF || read_u16(OUT_ADDR + 2*64) !== 16'hCAFE)
   $fatal(1, "Case 7 GELU recovery canary corrupted!");
  for (i = 0; i < 64; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = ge_gold[i];
   if (got !== exp) $fatal(1, "Case 7 GELU recovery mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end

  for (i = 0; i < 197; i = i + 1) write_u16(IN_ADDR + 2*i, sm_in[i]);
  write_u16(OUT_ADDR - 2, 16'hBEEF);
  write_u16(OUT_ADDR + 2*197, 16'hCAFE);
  run_sfu_job(2'd1, 16'd197, 16'd1, IN_ADDR, OUT_ADDR, 32'd0, 32'd0, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR - 2) !== 16'hBEEF || read_u16(OUT_ADDR + 2*197) !== 16'hCAFE)
   $fatal(1, "Case 7 Softmax recovery canary corrupted!");
  for (i = 0; i < 197; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = sm_gold[i];
   if (got !== exp) $fatal(1, "Case 7 Softmax recovery mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end

  for (i = 0; i < 192; i = i + 1) begin
   write_u16(GAM_ADDR + 2*i, ln_gamma[i]);
   write_u16(BET_ADDR + 2*i, ln_beta[i]);
   write_u16(IN_ADDR  + 2*i, ln_in[i]);
  end
  write_u16(OUT_ADDR - 2, 16'hBEEF);
  write_u16(OUT_ADDR + 2*192, 16'hCAFE);
  run_sfu_job(2'd2, 16'd192, 16'd1, IN_ADDR, OUT_ADDR, GAM_ADDR, BET_ADDR, cyc, ccyc, elems);
  if (read_u16(OUT_ADDR - 2) !== 16'hBEEF || read_u16(OUT_ADDR + 2*192) !== 16'hCAFE)
   $fatal(1, "Case 7 LayerNorm recovery canary corrupted!");
  for (i = 0; i < 192; i = i + 1) begin
   got = read_u16(OUT_ADDR + 2*i); exp = ln_gold[i];
   if (got !== exp) $fatal(1, "Case 7 LayerNorm recovery mismatch idx=%0d got=0x%04x exp=0x%04x", i, got, exp);
  end
  $display("B6_SFU_PASS recovery_no_global_reset=ok");

  $display("B6_SFU_ALL_PASS");
  $finish;
 end
 initial begin #200_000_000; $fatal(1, "tb_sfu_axi_burst_v2 timeout"); end
endmodule
