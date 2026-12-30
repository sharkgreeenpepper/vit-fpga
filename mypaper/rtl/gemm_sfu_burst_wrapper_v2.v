// B6: HP0 A+C, HP2 B. Control registers 0x00..0x4c retain B5 semantics.
module gemm_sfu_burst_wrapper_v2 #(
 parameter integer ONLINE_FLASH = 0,
 parameter integer MAX_TM       = 64,
 parameter integer MAX_TK       = 32,
 parameter integer MAX_TN       = 128,
 parameter integer P            = 128,
 parameter integer BEAT_BYTES   = 8,
 parameter integer MAX_SFU_LEN  = 256,
 parameter integer MAX_OUTST_RD = 8
)(
 (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI_CTRL:M_AXI_MEM:M_AXI_B, ASSOCIATED_RESET aresetn" *)
 (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
 input  wire        aclk,
 (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
 (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
 input  wire        aresetn,

 // ---------------- AXI4-Lite Control Slave ----------------
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL AWADDR" *)  input  wire [6:0]  s_axi_awaddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL AWVALID" *) input  wire        s_axi_awvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL AWREADY" *) output reg         s_axi_awready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WDATA" *)   input  wire [31:0] s_axi_wdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WSTRB" *)   input  wire [3:0]  s_axi_wstrb,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WVALID" *)  input  wire        s_axi_wvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WREADY" *)  output reg         s_axi_wready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL BRESP" *)   output wire [1:0]  s_axi_bresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL BVALID" *)  output reg         s_axi_bvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL BREADY" *)  input  wire        s_axi_bready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL ARADDR" *)  input  wire [6:0]  s_axi_araddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL ARVALID" *) input  wire        s_axi_arvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL ARREADY" *) output reg         s_axi_arready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RDATA" *)   output reg  [31:0] s_axi_rdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RRESP" *)   output wire [1:0]  s_axi_rresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RVALID" *)  output reg         s_axi_rvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RREADY" *)  input  wire        s_axi_rready,

 // ---------------- AXI4-Full 64-bit Memory Master ----------------
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWID" *)    output wire [0:0]  m_axi_awid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWADDR" *)  output wire [31:0] m_axi_awaddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWLEN" *)   output wire [7:0]  m_axi_awlen,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWSIZE" *)  output wire [2:0]  m_axi_awsize,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWBURST" *) output wire [1:0]  m_axi_awburst,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWLOCK" *)  output wire        m_axi_awlock,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWCACHE" *) output wire [3:0]  m_axi_awcache,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWPROT" *)  output wire [2:0]  m_axi_awprot,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWQOS" *)   output wire [3:0]  m_axi_awqos,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWVALID" *) output wire        m_axi_awvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWREADY" *) input  wire        m_axi_awready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WDATA" *)   output wire [63:0] m_axi_wdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WSTRB" *)   output wire [7:0]  m_axi_wstrb,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WLAST" *)   output wire        m_axi_wlast,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WVALID" *)  output wire        m_axi_wvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WREADY" *)  input  wire        m_axi_wready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BID" *)     input  wire [0:0]  m_axi_bid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BRESP" *)   input  wire [1:0]  m_axi_bresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BVALID" *)  input  wire        m_axi_bvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BREADY" *)  output wire        m_axi_bready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARID" *)    output wire [0:0]  m_axi_arid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARADDR" *)  output wire [31:0] m_axi_araddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARLEN" *)   output wire [7:0]  m_axi_arlen,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARSIZE" *)  output wire [2:0]  m_axi_arsize,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARBURST" *) output wire [1:0]  m_axi_arburst,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARLOCK" *)  output wire        m_axi_arlock,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARCACHE" *) output wire [3:0]  m_axi_arcache,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARPROT" *)  output wire [2:0]  m_axi_arprot,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARQOS" *)   output wire [3:0]  m_axi_arqos,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARVALID" *) output wire        m_axi_arvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARREADY" *) input  wire        m_axi_arready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RID" *)     input  wire [0:0]  m_axi_rid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RDATA" *)   input  wire [63:0] m_axi_rdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RRESP" *)   input  wire [1:0]  m_axi_rresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RLAST" *)   input  wire        m_axi_rlast,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RVALID" *)  input  wire        m_axi_rvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RREADY" *)  output wire        m_axi_rready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARID" *)    output wire [0:0]  hp2_arid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARADDR" *)  output wire [31:0] hp2_araddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARLEN" *)   output wire [7:0]  hp2_arlen,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARSIZE" *)  output wire [2:0]  hp2_arsize,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARBURST" *) output wire [1:0]  hp2_arburst,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARLOCK" *)  output wire        hp2_arlock,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARCACHE" *) output wire [3:0]  hp2_arcache,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARPROT" *)  output wire [2:0]  hp2_arprot,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARQOS" *)   output wire [3:0]  hp2_arqos,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARVALID" *) output wire        hp2_arvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B ARREADY" *) input  wire        hp2_arready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B RID" *)     input  wire [0:0]  hp2_rid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B RDATA" *)   input  wire [63:0] hp2_rdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B RRESP" *)   input  wire [1:0]  hp2_rresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B RLAST" *)   input  wire        hp2_rlast,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B RVALID" *)  input  wire        hp2_rvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_B RREADY" *)  output wire        hp2_rready
);
 assign s_axi_bresp   = 2'b00;
 assign s_axi_rresp   = 2'b00;

 assign m_axi_awid    = 1'b0;
 assign m_axi_awsize  = 3'b011;
 assign m_axi_awburst = 2'b01;
 assign m_axi_awlock  = 1'b0;
 assign m_axi_awcache = 4'b0011;
 assign m_axi_awprot  = 3'b000;
 assign m_axi_awqos   = 4'b0000;
 assign m_axi_bready  = 1'b1;

 assign m_axi_arid    = 1'b0;
 assign m_axi_arsize  = 3'b011;
 assign m_axi_arburst = 2'b01;
 assign m_axi_arlock  = 1'b0;
 assign m_axi_arcache = 4'b0011;
 assign m_axi_arprot  = 3'b000;
 assign m_axi_arqos   = 4'b0000;

 assign hp2_arid    = 1'b0;
 assign hp2_arsize  = 3'b011;
 assign hp2_arburst = 2'b01;
 assign hp2_arlock  = 1'b0;
 assign hp2_arcache = 4'b0011;
 assign hp2_arprot  = 3'b000;
 assign hp2_arqos   = 4'b0000;

 // ---------------- Control Registers ----------------
 reg        host_start;
 reg        core_start;
 reg [15:0] reg_M, reg_K, reg_N;
 reg [7:0]  reg_tm, reg_tk, reg_tn;
 reg [31:0] reg_a_base, reg_b_base, reg_c_base;
 reg [1:0]  reg_fuse_mode;
 reg signed [31:0] reg_rq_mult;
 reg [5:0]  reg_rq_shift;
 reg [31:0] fuse_elems_cnt;
 reg        core_done_seen;
 reg        fuse_done_seen;
 reg        done_sticky;
 reg        param_err;
 reg        axi_err_sticky;
 reg        active_job;

 // ---------------- GEMM Core ----------------
 wire        core_req_valid;
 wire [31:0] core_req_addr;
 wire [3:0]  core_req_len;
 wire        core_req_ready;
 wire        core_rsp_valid;
 wire [63:0] core_rsp_data;

 wire               core_out_valid, core_out_last;
 wire               core_out_ready;
 wire signed [31:0] core_out_data;
 wire [15:0]        core_out_row, core_out_col;

 wire        core_busy, core_done, core_error;
 wire [63:0] core_cycles, core_load_cyc, core_comp_cyc, core_drain_cyc, core_overlap_cyc;
 wire [63:0] core_bytes_a, core_bytes_b;

 wire b_req_valid, b_req_ready, b_rsp_valid;
 wire [31:0] b_req_addr;
 wire [3:0] b_req_len;
 wire [63:0] b_rsp_data;
 wire a_busy,b_busy;
 wire rd_pipeline_busy = a_busy || b_busy;
 wire abort_job = active_job && axi_err_sticky;
 wire run_resetn = aresetn && !abort_job;
 gemm_tiled_dual #(
  .MAX_TM(MAX_TM), .MAX_TK(MAX_TK), .MAX_TN(MAX_TN), .P(P), .BEAT_BYTES(BEAT_BYTES)
 ) u_core (
  .clk(aclk), .rstn(run_resetn), .start(core_start),
  .M(reg_M), .K(reg_K), .N(reg_N),
  .cfg_tm(reg_tm), .cfg_tk(reg_tk), .cfg_tn(reg_tn),
  .mem_req_valid(core_req_valid), .mem_req_ready(core_req_ready),
   .bmem_req_valid(b_req_valid), .bmem_req_ready(b_req_ready),
  .bmem_req_addr(b_req_addr), .bmem_req_len(b_req_len),
  .bmem_rsp_valid(b_rsp_valid), .bmem_rsp_data(b_rsp_data),
  .mem_req_addr(core_req_addr), .mem_req_len(core_req_len),
  .mem_rsp_valid(core_rsp_valid), .mem_rsp_data(core_rsp_data),
  .out_valid(core_out_valid), .out_ready(core_out_ready),
  .out_data(core_out_data), .out_row(core_out_row), .out_col(core_out_col), .out_last(core_out_last),
  .busy(core_busy), .done(core_done), .error(core_error),
  .cycles(core_cycles), .load_busy_cycles(core_load_cyc), .comp_busy_cycles(core_comp_cyc),
  .drain_busy_cycles(core_drain_cyc), .overlap_cycles(core_overlap_cyc),
  .bytes_read_a(core_bytes_a), .bytes_read_b(core_bytes_b)
 );


 b6_reader #(.MAX_OUTST_RD(MAX_OUTST_RD)) read_a(
  .aclk(aclk), .aresetn(aresetn), .core_start(core_start), .abort_job(abort_job),
  .base(reg_a_base), .rd_pipeline_busy(a_busy),
  .core_req_valid(core_req_valid), .core_req_ready(core_req_ready),
  .core_req_addr(core_req_addr), .core_req_len(core_req_len),
  .core_rsp_valid(core_rsp_valid), .core_rsp_data(core_rsp_data),
  .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen),
  .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
  .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready),
  .m_axi_rdata(m_axi_rdata), .m_axi_rlast(m_axi_rlast)
 );

 b6_reader #(.MAX_OUTST_RD(MAX_OUTST_RD)) read_b(
  .aclk(aclk), .aresetn(aresetn), .core_start(core_start), .abort_job(abort_job),
  .base(reg_b_base), .rd_pipeline_busy(b_busy),
  .core_req_valid(b_req_valid), .core_req_ready(b_req_ready),
  .core_req_addr(b_req_addr), .core_req_len(b_req_len),
  .core_rsp_valid(b_rsp_valid), .core_rsp_data(b_rsp_data),
  .m_axi_araddr(hp2_araddr), .m_axi_arlen(hp2_arlen),
  .m_axi_arvalid(hp2_arvalid), .m_axi_arready(hp2_arready),
  .m_axi_rvalid(hp2_rvalid), .m_axi_rready(hp2_rready),
  .m_axi_rdata(hp2_rdata), .m_axi_rlast(hp2_rlast)
 );

 // Globally stalled requant pipeline. All tags travel with their product.
 wire rq2_ready;
 reg [5:0] rv;
 reg [32:0] meta [0:5];
 reg signed [63:0] prod, prod_q, biased, shifted, shifted_q;
 reg signed [15:0] rq2_data;
 wire [15:0] rq2_row = meta[5][31:16];
 wire [15:0] rq2_col = meta[5][15:0];
 wire rq2_last = meta[5][32];
 wire rq2_vld = rv[5];
 wire advance = !rq2_vld || rq2_ready;
 wire signed [63:0] rounding = reg_rq_shift==0 ? 0 : 64'sd1 << (reg_rq_shift-1'b1);
 integer i;
 always @(posedge aclk) begin
  if (!run_resetn || core_start) rv <= 0;
  else if (advance) begin
   rv <= {rv[4:0],core_out_valid && reg_fuse_mode!=0};
   meta[0] <= {core_out_last,core_out_row,core_out_col};
   for (i=1;i<6;i=i+1) meta[i] <= meta[i-1];
   prod <= core_out_data*reg_rq_mult;
   prod_q <= prod;
   biased <= prod_q+rounding;
   shifted <= biased >>> reg_rq_shift;
   shifted_q <= shifted;
   rq2_data <= shifted_q>32767 ? 16'h7fff : shifted_q< -32768 ? 16'h8000 : shifted_q[15:0];
  end
 end

 wire sm_ready, sm_active, sm_valid, sm_accept, sm_last, sm_done;
 wire [63:0] sm_data;
 wire [2:0] sm_count;
 sfu_softmax_par8 #(.ROW_BITS($clog2(MAX_TM)), .ONLINE_FLASH(ONLINE_FLASH)) softmax(
  .clk(aclk), .rstn(run_resetn), .start(core_start), .len(reg_N[8:0]), .tile_rows(reg_tm),
  .in_valid(rq2_vld && reg_fuse_mode==2), .in_ready(sm_ready), .in_row(rq2_row),
  .in_col(rq2_col[7:0]), .in_last(rq2_last), .in_data(rq2_data),
  .out_valid(sm_valid), .out_ready(sm_accept), .out_data(sm_data),
  .out_count(sm_count), .out_last(sm_last), .active(sm_active), .done(sm_done)
 );
 wire pack_valid, wr_ready;
 wire [63:0] pack_data;
 wire [31:0] pack_addr;
 wire [7:0] pack_strb;
 b6_pack pack_sm(
  .clk(aclk), .rstn(run_resetn), .start(core_start), .base(reg_c_base),
  .valid(sm_valid), .ready(sm_accept), .data(sm_data), .count(sm_count), .last(sm_last),
  .send(pack_valid), .accept(wr_ready), .addr(pack_addr), .wdata(pack_data), .strb(pack_strb)
 );

 // Mode 0/1: GEMM drain order is tiled, so each scalar needs its own address.
 wire ge_valid;
 wire [15:0] ge_data;
 reg [31:0] ge_tag0, ge_tag1;
 reg ge_pipe;
 reg wp1, wp2;
 wire wp2_ce = !wp2 || wr_ready;
 wire wp1_ce = !wp1 || wp2_ce;
 wire ge_ce = !ge_valid || wp1_ce;
 assign rq2_ready = reg_fuse_mode==2 ? sm_ready : ge_ce;
 assign core_out_ready = reg_fuse_mode==0 ? wp1_ce : advance;
 sfu_gelu gelu(.clk(aclk),.rstn(run_resetn),.ce(ge_ce),
  .in_valid(rq2_vld && reg_fuse_mode==1),.in_data(rq2_data),
  .out_valid(ge_valid),.out_data(ge_data));
 wire [15:0] xrow = reg_fuse_mode==0 ? core_out_row : ge_tag1[31:16];
 wire [15:0] xcol = reg_fuse_mode==0 ? core_out_col : ge_tag1[15:0];
 reg [31:0] row_offset,addr,data1,data2;
 reg [15:0] column;
 wire [31:0] elem = row_offset+column;
 always @(posedge aclk) begin
  if (!run_resetn || core_start) begin
   wp1 <= 0;
   wp2 <= 0;
   ge_pipe <= 0;
  end else begin
   if (ge_ce) begin
    ge_pipe <= rq2_vld && reg_fuse_mode==1;
    ge_tag0 <= {rq2_row,rq2_col};
    ge_tag1 <= ge_tag0;
   end
   if (wp1_ce) begin
    wp1 <= reg_fuse_mode==0 ? core_out_valid : ge_valid;
    row_offset <= xrow*reg_N;
    column <= xcol;
    data1 <= reg_fuse_mode==0 ? core_out_data : {16'd0,ge_data};
   end
   if (wp2_ce) begin
    wp2 <= wp1;
    addr <= reg_c_base + (reg_fuse_mode==0 ? elem<<2 : elem<<1);
    data2 <= data1;
   end
  end
 end
 wire tx_busy;
 wire [63:0] word_data = {32'b0,data2} << {addr[2:0],3'b0};
 wire [7:0] word_strb = (reg_fuse_mode==0 ? 8'h0f : 8'h03) << addr[2:0];
 wire wr_pipeline_busy = wp1 || wp2 || pack_valid || tx_busy;
 b6_writer writer(
  .aclk(aclk), .aresetn(aresetn), .wr_abort_now(abort_job),
  .flush(fuse_done_seen && !wp1 && !wp2 && !pack_valid),
  .addr(reg_fuse_mode==2 ? pack_addr : addr),
  .elem_wdata(reg_fuse_mode==2 ? pack_data : word_data),
  .elem_wstrb(reg_fuse_mode==2 ? pack_strb : word_strb),
  .core_out_valid(pack_valid || wp2), .wr_can_pack(wr_ready), .wr_busy_all(tx_busy),
  .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen),
  .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
  .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb),
  .m_axi_wvalid(m_axi_wvalid), .m_axi_wlast(m_axi_wlast),
  .m_axi_wready(m_axi_wready), .m_axi_bvalid(m_axi_bvalid)
 );

 // Service (excluding blocked output), blocked cycles, overlap, wall time.
 reg [31:0] service, blocked, overlap, elapsed;
 wire stall = sm_valid && !sm_accept;
 always @(posedge aclk) begin
  if (!aresetn || host_start) begin
   service <= 0;
   blocked <= 0;
   overlap <= 0;
   elapsed <= 0;
   fuse_elems_cnt <= 0;
  end else if (active_job) begin
   elapsed <= elapsed+1;
   if (sm_active && !stall) service <= service+1;
   if (stall) blocked <= blocked+1;
   if (sm_active && !stall && core_busy) overlap <= overlap+1;
   if (sm_valid && sm_accept) fuse_elems_cnt <= fuse_elems_cnt+sm_count;
   else if (ge_valid && wp1_ce) fuse_elems_cnt <= fuse_elems_cnt+1;
  end
 end
 // ---------------- AXI4-Lite Control Register Interface ----------------
 reg        aw_latched, w_latched;
 reg [6:0]  aw_addr_lat;
 reg [31:0] w_data_lat;

 wire fuse_busy_all = |rv || ge_pipe || ge_valid || sm_active;
 wire job_busy = active_job || core_busy || fuse_busy_all || wr_pipeline_busy || rd_pipeline_busy;

 always @(posedge aclk) begin
  if (!aresetn) begin
   s_axi_awready  <= 1'b0;
   s_axi_wready   <= 1'b0;
   s_axi_bvalid   <= 1'b0;
   s_axi_arready  <= 1'b0;
   s_axi_rvalid   <= 1'b0;
   s_axi_rdata    <= 32'd0;
   aw_latched     <= 1'b0;
   w_latched      <= 1'b0;
   aw_addr_lat    <= 7'd0;
   w_data_lat     <= 32'd0;
   host_start     <= 1'b0;
   core_start     <= 1'b0;
   reg_M          <= 16'd0;
   reg_K          <= 16'd0;
   reg_N          <= 16'd0;
   reg_tm         <= MAX_TM[7:0];
   reg_tk         <= MAX_TK[7:0];
   reg_tn         <= MAX_TN[7:0];
   reg_a_base     <= 32'd0;
   reg_b_base     <= 32'd0;
   reg_c_base     <= 32'd0;
   reg_fuse_mode  <= 2'd0;
   reg_rq_mult    <= 32'sd256;
   reg_rq_shift   <= 6'd8;
   core_done_seen <= 1'b0;
   fuse_done_seen <= 1'b0;
   done_sticky    <= 1'b0;
   param_err      <= 1'b0;
   axi_err_sticky <= 1'b0;
   active_job     <= 1'b0;
  end else begin
   host_start <= 1'b0;
   core_start <= 1'b0;

   if ((hp2_rvalid && hp2_rready && hp2_rresp[1]) ||
       (m_axi_rvalid && m_axi_rready && m_axi_rresp[1]) ||
       (m_axi_bvalid && m_axi_bready && m_axi_bresp[1])) begin
    axi_err_sticky <= 1'b1;
   end

   if (host_start) begin
    done_sticky    <= 1'b0;
    core_done_seen <= 1'b0;
    fuse_done_seen <= 1'b0;
    axi_err_sticky <= 1'b0;
    if (reg_M == 16'd0 || reg_K == 16'd0 || reg_N == 16'd0 ||
        reg_tm == 8'd0 || reg_tk == 8'd0 || reg_tn == 8'd0 ||
        reg_tm > MAX_TM[7:0] || reg_tk > MAX_TK[7:0] || reg_tn > MAX_TN[7:0] ||
        reg_fuse_mode > 2'd2 || reg_c_base[0] || (reg_fuse_mode==0 && reg_c_base[1]) ||
        (reg_fuse_mode == 2'd2 && reg_N > MAX_SFU_LEN[15:0])) begin
     param_err   <= 1'b1;
     done_sticky <= 1'b1;
     active_job  <= 1'b0;
    end else begin
     param_err  <= 1'b0;
     core_start <= 1'b1;
     active_job <= 1'b1;
    end
   end

   if (core_done) core_done_seen <= 1'b1;
   // A new START clears both completion latches. Ignore stale state
   // from the preceding dispatch even if the next payload is a singleton.
   if (active_job && (sm_done || (core_done_seen && reg_fuse_mode!=2 && !fuse_busy_all)))
    fuse_done_seen <= 1;
   if (active_job && (abort_job || (core_done_seen && fuse_done_seen))
       && !wr_pipeline_busy && !rd_pipeline_busy) begin
    done_sticky <= 1;
    active_job <= 0;
   end

   if (!aw_latched && s_axi_awvalid && !s_axi_bvalid) begin
    s_axi_awready <= 1'b1;
    aw_addr_lat   <= s_axi_awaddr;
    aw_latched    <= 1'b1;
   end else begin
    s_axi_awready <= 1'b0;
   end

   if (!w_latched && s_axi_wvalid && !s_axi_bvalid) begin
    s_axi_wready <= 1'b1;
    w_data_lat   <= s_axi_wdata;
    w_latched    <= 1'b1;
   end else begin
    s_axi_wready <= 1'b0;
   end

   if (aw_latched && w_latched && !s_axi_bvalid) begin
    aw_latched   <= 1'b0;
    w_latched    <= 1'b0;
    s_axi_bvalid <= 1'b1;
    if (!job_busy && !host_start) case (aw_addr_lat[6:2])
     5'h00: if (w_data_lat[0]) host_start <= 1'b1;
     5'h01: if (w_data_lat[1]) done_sticky <= 1'b0;
     5'h02: reg_M         <= w_data_lat[15:0];
     5'h03: reg_K         <= w_data_lat[15:0];
     5'h04: reg_N         <= w_data_lat[15:0];
     5'h05: begin reg_tm <= w_data_lat[7:0]; reg_tk <= w_data_lat[15:8]; reg_tn <= w_data_lat[23:16]; end
     5'h06: reg_a_base    <= w_data_lat;
     5'h07: reg_b_base    <= w_data_lat;
     5'h08: reg_c_base    <= w_data_lat;
     5'h10: reg_fuse_mode <= w_data_lat[1:0];
     5'h11: reg_rq_mult   <= $signed(w_data_lat);
     5'h12: reg_rq_shift  <= w_data_lat[5:0];
     default: begin end
    endcase
   end else if (s_axi_bvalid && s_axi_bready) begin
    s_axi_bvalid <= 1'b0;
   end

   if (!s_axi_rvalid && s_axi_arvalid) begin
    s_axi_arready <= 1'b1;
    s_axi_rvalid  <= 1'b1;
    case (s_axi_araddr[6:2])
     5'h00: s_axi_rdata <= 32'd0;
     5'h01: s_axi_rdata <= {29'd0, (param_err || core_error || axi_err_sticky), done_sticky, job_busy};
     5'h02: s_axi_rdata <= {16'd0, reg_M};
     5'h03: s_axi_rdata <= {16'd0, reg_K};
     5'h04: s_axi_rdata <= {16'd0, reg_N};
     5'h05: s_axi_rdata <= {8'd0, reg_tn, reg_tk, reg_tm};
     5'h06: s_axi_rdata <= reg_a_base;
     5'h07: s_axi_rdata <= reg_b_base;
     5'h08: s_axi_rdata <= reg_c_base;
     5'h09: s_axi_rdata <= core_cycles[31:0];
     5'h0A: s_axi_rdata <= core_cycles[63:32];
     5'h0B: s_axi_rdata <= core_load_cyc[31:0];
     5'h0C: s_axi_rdata <= core_comp_cyc[31:0];
     5'h0D: s_axi_rdata <= core_overlap_cyc[31:0];
     5'h0E: s_axi_rdata <= core_bytes_a[31:0];
     5'h0F: s_axi_rdata <= core_bytes_b[31:0];
     5'h10: s_axi_rdata <= {30'd0, reg_fuse_mode};
     5'h11: s_axi_rdata <= reg_rq_mult;
     5'h12: s_axi_rdata <= {26'd0, reg_rq_shift};
     5'h13: s_axi_rdata <= fuse_elems_cnt;
     5'h14: s_axi_rdata <= service;
     5'h15: s_axi_rdata <= blocked;
     5'h16: s_axi_rdata <= overlap;
     5'h17: s_axi_rdata <= elapsed;
     default: s_axi_rdata <= 32'd0;
    endcase
   end else begin
    s_axi_arready <= 1'b0;
    if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
   end
  end
 end
endmodule
