// AXI4-Lite Slave (Control/Status/Counters) + 64-bit AXI4-Full Master (DDR3 HP1)
// wrapper around sfu_unit (GELU / Softmax / LayerNorm).
// - Supports arbitrary 2-byte-aligned DDR addresses and odd row strides (e.g., L=197)
// - 64-bit read beat cache eliminates redundant AXI read bursts across 4 halfwords
// - 64-bit coalescing write buffer packs up to 4 halfwords per beat with WSTRB
// - Preloads LayerNorm gamma[0..D-1] and beta[0..D-1] once per multi-row dispatch
// - Gates STATUS.done until all outstanding AXI write responses (BRESP) complete
module sfu_axi_wrapper #(
 parameter integer MAX_LEN = 256
)(
 (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI_CTRL:M_AXI_MEM, ASSOCIATED_RESET aresetn" *)
 (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
 input  wire        aclk,
 (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
 (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
 input  wire        aresetn,

 // ---------------- AXI4-Lite Control Slave ----------------
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL AWADDR" *)  input  wire [5:0]  s_axi_awaddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL AWVALID" *) input  wire        s_axi_awvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL AWREADY" *) output reg         s_axi_awready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WDATA" *)   input  wire [31:0] s_axi_wdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WSTRB" *)   input  wire [3:0]  s_axi_wstrb,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WVALID" *)  input  wire        s_axi_wvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL WREADY" *)  output reg         s_axi_wready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL BRESP" *)   output wire [1:0]  s_axi_bresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL BVALID" *)  output reg         s_axi_bvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL BREADY" *)  input  wire        s_axi_bready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL ARADDR" *)  input  wire [5:0]  s_axi_araddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL ARVALID" *) input  wire        s_axi_arvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL ARREADY" *) output reg         s_axi_arready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RDATA" *)   output reg  [31:0] s_axi_rdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RRESP" *)   output wire [1:0]  s_axi_rresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RVALID" *)  output reg         s_axi_rvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI_CTRL RREADY" *)  input  wire        s_axi_rready,

 // ---------------- AXI4-Full 64-bit Memory Master ----------------
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWID" *)    output wire [0:0]  m_axi_awid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWADDR" *)  output reg  [31:0] m_axi_awaddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWLEN" *)   output wire [7:0]  m_axi_awlen,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWSIZE" *)  output wire [2:0]  m_axi_awsize,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWBURST" *) output wire [1:0]  m_axi_awburst,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWLOCK" *)  output wire        m_axi_awlock,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWCACHE" *) output wire [3:0]  m_axi_awcache,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWPROT" *)  output wire [2:0]  m_axi_awprot,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWQOS" *)   output wire [3:0]  m_axi_awqos,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWVALID" *) output reg         m_axi_awvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWREADY" *) input  wire        m_axi_awready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WDATA" *)   output reg  [63:0] m_axi_wdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WSTRB" *)   output reg  [7:0]  m_axi_wstrb,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WLAST" *)   output wire        m_axi_wlast,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WVALID" *)  output reg         m_axi_wvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WREADY" *)  input  wire        m_axi_wready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BID" *)     input  wire [0:0]  m_axi_bid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BRESP" *)   input  wire [1:0]  m_axi_bresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BVALID" *)  input  wire        m_axi_bvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BREADY" *)  output reg         m_axi_bready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARID" *)    output wire [0:0]  m_axi_arid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARADDR" *)  output reg  [31:0] m_axi_araddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARLEN" *)   output wire [7:0]  m_axi_arlen,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARSIZE" *)  output wire [2:0]  m_axi_arsize,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARBURST" *) output wire [1:0]  m_axi_arburst,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARLOCK" *)  output wire        m_axi_arlock,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARCACHE" *) output wire [3:0]  m_axi_arcache,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARPROT" *)  output wire [2:0]  m_axi_arprot,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARQOS" *)   output wire [3:0]  m_axi_arqos,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARVALID" *) output reg         m_axi_arvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARREADY" *) input  wire        m_axi_arready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RID" *)     input  wire [0:0]  m_axi_rid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RDATA" *)   input  wire [63:0] m_axi_rdata,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RRESP" *)   input  wire [1:0]  m_axi_rresp,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RLAST" *)   input  wire        m_axi_rlast,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RVALID" *)  input  wire        m_axi_rvalid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM RREADY" *)  output reg         m_axi_rready
);
 assign s_axi_bresp   = 2'b00;
 assign s_axi_rresp   = 2'b00;

 assign m_axi_awid    = 1'b0;
 assign m_axi_awlen   = 8'd0;
 assign m_axi_awsize  = 3'b011; // 8 bytes
 assign m_axi_awburst = 2'b01;  // INCR
 assign m_axi_awlock  = 1'b0;
 assign m_axi_awcache = 4'b0011;
 assign m_axi_awprot  = 3'b000;
 assign m_axi_awqos   = 4'b0000;
 assign m_axi_wlast   = 1'b1;

 assign m_axi_arid    = 1'b0;
 assign m_axi_arlen   = 8'd0;
 assign m_axi_arsize  = 3'b011; // 8 bytes
 assign m_axi_arburst = 2'b01;  // INCR
 assign m_axi_arlock  = 1'b0;
 assign m_axi_arcache = 4'b0011;
 assign m_axi_arprot  = 3'b000;
 assign m_axi_arqos   = 4'b0000;

 // ---------------- Control Registers ----------------
 reg        host_start;
 reg [1:0]  reg_mode;
 reg [15:0] reg_vec_len, reg_num_rows;
 reg [31:0] reg_in_base, reg_out_base, reg_gamma_base, reg_beta_base;
 reg        done_sticky;

 // Core wires
 reg         core_start;
 reg         gamma_we, beta_we;
 reg  [7:0]  param_addr;
 reg  signed [15:0] param_wdata;
 reg         core_in_valid;
 reg  signed [15:0] core_in_data;
 wire        core_in_ready;
 wire        core_out_valid;
 wire [15:0] core_out_data;
 wire        core_out_ready;
 wire        core_busy, core_done, core_error;
 wire [63:0] core_cycles;
 wire [31:0] core_elems_done;

 sfu_unit #(.MAX_LEN(MAX_LEN)) u_sfu (
  .clk(aclk), .rstn(aresetn),
  .start(core_start), .mode(reg_mode), .vec_len(reg_vec_len), .num_rows(reg_num_rows),
  .gamma_we(gamma_we), .gamma_addr(param_addr), .gamma_wdata(param_wdata),
  .beta_we(beta_we),   .beta_addr(param_addr),  .beta_wdata(param_wdata),
  .in_valid(core_in_valid), .in_data(core_in_data), .in_ready(core_in_ready),
  .out_valid(core_out_valid), .out_data(core_out_data), .out_ready(core_out_ready),
  .busy(core_busy), .done(core_done), .error(core_error),
  .cycles(core_cycles), .elems_done(core_elems_done)
 );

 // ---------------- Dispatch & Cached 64-bit AXI4 Read Engine ----------------
 localparam [2:0]
  M_IDLE        = 3'd0,
  M_PRE_GAMMA   = 3'd1,
  M_PRE_BETA    = 3'd2,
  M_KICK_CORE   = 3'd3,
  M_STREAM_IN   = 3'd4,
  M_WAIT_DONE   = 3'd5;

 localparam [1:0] AXR_IDLE = 2'd0, AXR_AR = 2'd1, AXR_R = 2'd2;

 reg [2:0]  mstate;
 reg [1:0]  axr_state;
 reg        rd_cache_valid;
 reg [31:0] rd_cache_addr;
 reg [63:0] rd_cache_data;
 reg [31:0] rd_byte_ptr;
 reg [15:0] pre_idx;
 reg [31:0] stream_rem;
 reg        core_done_seen;
 reg        param_err;
 reg [63:0] total_cycles;

 wire [31:0] rd_beat_addr = {rd_byte_ptr[31:3], 3'b000};
 wire [1:0]  rd_lane      = rd_byte_ptr[2:1];
 wire        rd_hit       = rd_cache_valid && (rd_cache_addr == rd_beat_addr);
 wire [15:0] rd_halfword  = rd_cache_data[{rd_lane, 4'b0000} +: 16];

 // ---------------- Coalescing 64-bit AXI4 Write Engine ----------------
 localparam [1:0] WR_IDLE = 2'd0, WR_SEND = 2'd1, WR_B = 2'd2;
 reg [1:0]  wr_state;
 reg        aw_done, w_done;
 reg        wr_buf_valid;
 reg [31:0] wr_buf_addr;
 reg [63:0] wr_buf_data;
 reg [7:0]  wr_buf_strb;
 reg [31:0] wr_byte_ptr;
 reg [31:0] wr_rem;
 reg        wr_flush_req;

 wire [31:0] wr_beat_addr = {wr_byte_ptr[31:3], 3'b000};
 wire [1:0]  wr_lane      = wr_byte_ptr[2:1];
 wire        wr_same_beat = wr_buf_valid && (wr_buf_addr == wr_beat_addr);
 wire        wr_can_pack  = (wr_state == WR_IDLE) && !wr_flush_req && (!wr_buf_valid || wr_same_beat);
 wire        wr_busy_all  = (wr_state != WR_IDLE) || wr_buf_valid || wr_flush_req;

 assign core_out_ready = wr_can_pack;

 always @(posedge aclk) begin
  if (!aresetn) begin
   mstate         <= M_IDLE;
   axr_state      <= AXR_IDLE;
   rd_cache_valid <= 1'b0;
   rd_cache_addr  <= 32'd0;
   rd_cache_data  <= 64'd0;
   rd_byte_ptr    <= 32'd0;
   pre_idx        <= 16'd0;
   stream_rem     <= 32'd0;
   core_start     <= 1'b0;
   gamma_we       <= 1'b0;
   beta_we        <= 1'b0;
   param_addr     <= 8'd0;
   param_wdata    <= 16'sd0;
   core_in_valid  <= 1'b0;
   core_in_data   <= 16'sd0;
   m_axi_arvalid  <= 1'b0;
   m_axi_araddr   <= 32'd0;
   m_axi_rready   <= 1'b0;
   core_done_seen <= 1'b0;
   done_sticky    <= 1'b0;
   param_err      <= 1'b0;
   total_cycles   <= 64'd0;
  end else begin
   core_start <= 1'b0;
   gamma_we   <= 1'b0;
   beta_we    <= 1'b0;

   if (mstate != M_IDLE) total_cycles <= total_cycles + 64'd1;

   // Read beat fetcher
   if (axr_state == AXR_AR && m_axi_arready) begin
    m_axi_arvalid <= 1'b0;
    m_axi_rready  <= 1'b1;
    axr_state     <= AXR_R;
   end else if (axr_state == AXR_R && m_axi_rvalid) begin
    m_axi_rready   <= 1'b0;
    rd_cache_valid <= 1'b1;
    rd_cache_addr  <= rd_beat_addr;
    rd_cache_data  <= m_axi_rdata;
    axr_state      <= AXR_IDLE;
   end

   case (mstate)
    M_IDLE: begin
     core_in_valid <= 1'b0;
     if (host_start) begin
      done_sticky    <= 1'b0;
      core_done_seen <= 1'b0;
      rd_cache_valid <= 1'b0;
      total_cycles   <= 64'd0;
      if (reg_vec_len == 16'd0 || reg_num_rows == 16'd0 || reg_mode > 2'd2 ||
          ((reg_mode != 2'd0) && (reg_vec_len > MAX_LEN[15:0]))) begin
       param_err   <= 1'b1;
       done_sticky <= 1'b1;
      end else begin
       param_err  <= 1'b0;
       stream_rem <= {16'd0, reg_vec_len} * {16'd0, reg_num_rows};
       if (reg_mode == 2'd2) begin
        pre_idx     <= 16'd0;
        rd_byte_ptr <= reg_gamma_base;
        mstate      <= M_PRE_GAMMA;
       end else begin
        mstate <= M_KICK_CORE;
       end
      end
     end
    end

    M_PRE_GAMMA: begin
     if (rd_hit) begin
      gamma_we    <= 1'b1;
      param_addr  <= pre_idx[7:0];
      param_wdata <= rd_halfword;
      rd_byte_ptr <= rd_byte_ptr + 32'd2;
      if (pre_idx + 16'd1 == reg_vec_len) begin
       pre_idx        <= 16'd0;
       rd_byte_ptr    <= reg_beta_base;
       rd_cache_valid <= 1'b0;
       mstate         <= M_PRE_BETA;
      end else begin
       pre_idx <= pre_idx + 16'd1;
      end
     end else if (axr_state == AXR_IDLE) begin
      m_axi_araddr  <= rd_beat_addr;
      m_axi_arvalid <= 1'b1;
      axr_state     <= AXR_AR;
     end
    end

    M_PRE_BETA: begin
     if (rd_hit) begin
      beta_we     <= 1'b1;
      param_addr  <= pre_idx[7:0];
      param_wdata <= rd_halfword;
      rd_byte_ptr <= rd_byte_ptr + 32'd2;
      if (pre_idx + 16'd1 == reg_vec_len) begin
       rd_cache_valid <= 1'b0;
       mstate         <= M_KICK_CORE;
      end else begin
       pre_idx <= pre_idx + 16'd1;
      end
     end else if (axr_state == AXR_IDLE) begin
      m_axi_araddr  <= rd_beat_addr;
      m_axi_arvalid <= 1'b1;
      axr_state     <= AXR_AR;
     end
    end

    M_KICK_CORE: begin
     core_start     <= 1'b1;
     rd_byte_ptr    <= reg_in_base;
     rd_cache_valid <= 1'b0;
     mstate         <= M_STREAM_IN;
    end

    M_STREAM_IN: begin
     if (core_in_valid && core_in_ready) begin
      core_in_valid <= 1'b0;
      if (stream_rem == 32'd0) mstate <= M_WAIT_DONE;
     end

     // Prefetch/present next halfword whenever core_in_valid is free (or just consumed)
     if ((!core_in_valid || core_in_ready) && stream_rem != 32'd0) begin
      if (rd_hit) begin
       core_in_data  <= rd_halfword;
       core_in_valid <= 1'b1;
       rd_byte_ptr   <= rd_byte_ptr + 32'd2;
       stream_rem    <= stream_rem - 32'd1;
       if (stream_rem == 32'd1) begin
        // Wait for this last word to handshake into core
       end
      end else if (axr_state == AXR_IDLE) begin
       m_axi_araddr  <= rd_beat_addr;
       m_axi_arvalid <= 1'b1;
       axr_state     <= AXR_AR;
      end
     end
     if (core_done) core_done_seen <= 1'b1;
    end

    M_WAIT_DONE: begin
     core_in_valid <= 1'b0;
     if (core_done) core_done_seen <= 1'b1;
     if ((core_done || core_done_seen) && !wr_busy_all) begin
      done_sticky <= 1'b1;
      mstate      <= M_IDLE;
     end
    end

    default: mstate <= M_IDLE;
   endcase
  end
 end

 // Coalescing Write Engine
 always @(posedge aclk) begin
  if (!aresetn) begin
   wr_state      <= WR_IDLE;
   aw_done       <= 1'b0;
   w_done        <= 1'b0;
   wr_buf_valid  <= 1'b0;
   wr_buf_addr   <= 32'd0;
   wr_buf_data   <= 64'd0;
   wr_buf_strb   <= 8'd0;
   wr_byte_ptr   <= 32'd0;
   wr_rem        <= 32'd0;
   wr_flush_req  <= 1'b0;
   m_axi_awvalid <= 1'b0;
   m_axi_awaddr  <= 32'd0;
   m_axi_wvalid  <= 1'b0;
   m_axi_wdata   <= 64'd0;
   m_axi_wstrb   <= 8'd0;
   m_axi_bready  <= 1'b0;
  end else begin
   if (mstate == M_IDLE && host_start) begin
    wr_byte_ptr  <= reg_out_base;
    wr_rem       <= {16'd0, reg_vec_len} * {16'd0, reg_num_rows};
    wr_buf_valid <= 1'b0;
    wr_buf_data  <= 64'd0;
    wr_buf_strb  <= 8'd0;
    wr_flush_req <= 1'b0;
   end

   case (wr_state)
    WR_IDLE: begin
     if (wr_flush_req && wr_buf_valid) begin
      m_axi_awaddr  <= wr_buf_addr;
      m_axi_awvalid <= 1'b1;
      m_axi_wdata   <= wr_buf_data;
      m_axi_wstrb   <= wr_buf_strb;
      m_axi_wvalid  <= 1'b1;
      aw_done       <= 1'b0;
      w_done        <= 1'b0;
      wr_buf_valid  <= 1'b0;
      wr_buf_data   <= 64'd0;
      wr_buf_strb   <= 8'd0;
      wr_flush_req  <= 1'b0;
      wr_state      <= WR_SEND;
     end else if (core_out_valid && wr_can_pack) begin
      wr_buf_valid <= 1'b1;
      wr_buf_addr  <= wr_beat_addr;
      wr_buf_data[{wr_lane, 4'b0000} +: 16] <= core_out_data;
      wr_buf_strb[{wr_lane, 1'b0} +: 2]     <= 2'b11;
      wr_byte_ptr  <= wr_byte_ptr + 32'd2;
      wr_rem       <= wr_rem - 32'd1;
      if (wr_lane == 2'd3 || wr_rem == 32'd1) begin
       wr_flush_req <= 1'b1;
      end
     end else if (wr_buf_valid && !wr_same_beat && core_out_valid) begin
      // Flush old partial beat before accepting element on next 8-byte beat
      wr_flush_req <= 1'b1;
     end
    end

    WR_SEND: begin
     if (m_axi_awvalid && m_axi_awready) begin m_axi_awvalid <= 1'b0; aw_done <= 1'b1; end
     if (m_axi_wvalid  && m_axi_wready)  begin m_axi_wvalid  <= 1'b0; w_done  <= 1'b1; end
     if ((aw_done || (m_axi_awvalid && m_axi_awready)) &&
         (w_done  || (m_axi_wvalid  && m_axi_wready))) begin
      m_axi_bready <= 1'b1;
      wr_state     <= WR_B;
     end
    end

    WR_B: begin
     if (m_axi_bvalid) begin
      m_axi_bready <= 1'b0;
      wr_state     <= WR_IDLE;
     end
    end

    default: wr_state <= WR_IDLE;
   endcase
  end
 end

 // ---------------- AXI4-Lite Control Register Interface ----------------
 reg        aw_latched, w_latched;
 reg [5:0]  aw_addr_lat;
 reg [31:0] w_data_lat;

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
   aw_addr_lat    <= 6'd0;
   w_data_lat     <= 32'd0;
   host_start     <= 1'b0;
   reg_mode       <= 2'd0;
   reg_vec_len    <= 16'd0;
   reg_num_rows   <= 16'd0;
   reg_in_base    <= 32'd0;
   reg_out_base   <= 32'd0;
   reg_gamma_base <= 32'd0;
   reg_beta_base  <= 32'd0;
  end else begin
   host_start <= 1'b0;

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
    case (aw_addr_lat[5:2])
     4'h0: if (w_data_lat[0]) host_start <= 1'b1;
     4'h2: reg_mode       <= w_data_lat[1:0];
     4'h3: reg_vec_len    <= w_data_lat[15:0];
     4'h4: reg_num_rows   <= w_data_lat[15:0];
     4'h5: reg_in_base    <= w_data_lat;
     4'h6: reg_out_base   <= w_data_lat;
     4'h7: reg_gamma_base <= w_data_lat;
     4'h8: reg_beta_base  <= w_data_lat;
     default: begin end
    endcase
   end else if (s_axi_bvalid && s_axi_bready) begin
    s_axi_bvalid <= 1'b0;
   end

   if (!s_axi_rvalid && s_axi_arvalid) begin
    s_axi_arready <= 1'b1;
    s_axi_rvalid  <= 1'b1;
    case (s_axi_araddr[5:2])
     4'h0: s_axi_rdata <= 32'd0;
     4'h1: s_axi_rdata <= {29'd0, (param_err || core_error), done_sticky, ((mstate != M_IDLE) || wr_busy_all)};
     4'h2: s_axi_rdata <= {30'd0, reg_mode};
     4'h3: s_axi_rdata <= {16'd0, reg_vec_len};
     4'h4: s_axi_rdata <= {16'd0, reg_num_rows};
     4'h5: s_axi_rdata <= reg_in_base;
     4'h6: s_axi_rdata <= reg_out_base;
     4'h7: s_axi_rdata <= reg_gamma_base;
     4'h8: s_axi_rdata <= reg_beta_base;
     4'h9: s_axi_rdata <= total_cycles[31:0];
     4'hA: s_axi_rdata <= total_cycles[63:32];
     4'hB: s_axi_rdata <= core_elems_done;
     4'hC: s_axi_rdata <= core_cycles[31:0];
     default: s_axi_rdata <= 32'd0;
    endcase
   end else begin
    s_axi_arready <= 1'b0;
    if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
   end
  end
 end
endmodule
