// Upgraded AXI4-Lite Slave + 64-bit AXI4-Full Burst Master wrapper around gemm_tiled_wide.
// Register-compatible with gemm_axi_wrapper (0x43C00000), adding:
// 1) Read channel: 64-byte (512-bit, ARLEN=7) cache-line burst prefetch; 1-cycle hit streaming
//    for contiguous row reads and seamless cross-64B-boundary stitching for unaligned strides (e.g. 197).
// 2) Write channel: 64-bit dual-INT32 write coalescing (WSTRB=8'hFF) + pipelined outstanding
//    AXI writes (up to 16 inflight BRESPs). STATUS.done still gates on all BRESPs returning.
module gemm_axi_burst_wrapper #(
 parameter integer MAX_TM     = 32,
 parameter integer MAX_TK     = 32,
 parameter integer MAX_TN     = 64,
 parameter integer P          = 64,
 parameter integer BEAT_BYTES = 8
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
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BREADY" *)  output wire        m_axi_bready,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARID" *)    output wire [0:0]  m_axi_arid,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARADDR" *)  output reg  [31:0] m_axi_araddr,
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM ARLEN" *)   output reg  [7:0]  m_axi_arlen,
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
 assign m_axi_arsize  = 3'b011; // 8 bytes
 assign m_axi_arburst = 2'b01;  // INCR
 assign m_axi_arlock  = 1'b0;
 assign m_axi_arcache = 4'b0011;
 assign m_axi_arprot  = 3'b000;
 assign m_axi_arqos   = 4'b0000;

 // ---------------- Control Registers ----------------
 reg        core_start;
 reg [15:0] reg_M, reg_K, reg_N;
 reg [7:0]  reg_tm, reg_tk, reg_tn;
 reg [31:0] reg_a_base, reg_b_base, reg_c_base;
 reg        core_done_seen;
 reg        done_sticky;
 reg        axi_err_sticky;

 // Core wires
 wire        core_req_valid, core_req_sel;
 wire [31:0] core_req_addr;
 wire [3:0]  core_req_len;
 wire        core_req_ready;
 reg         core_rsp_valid;
 reg  [63:0] core_rsp_data;

 wire               core_out_valid, core_out_last;
 wire               core_out_ready;
 wire signed [31:0] core_out_data;
 wire [15:0]        core_out_row, core_out_col;

 wire        core_busy, core_done, core_error;
 wire [63:0] core_cycles, core_load_cyc, core_comp_cyc, core_drain_cyc, core_overlap_cyc;
 wire [63:0] core_bytes_a, core_bytes_b;

 gemm_tiled_wide #(
  .MAX_TM(MAX_TM), .MAX_TK(MAX_TK), .MAX_TN(MAX_TN), .P(P), .BEAT_BYTES(BEAT_BYTES)
 ) u_core (
  .clk(aclk), .rstn(aresetn), .start(core_start),
  .M(reg_M), .K(reg_K), .N(reg_N),
  .cfg_tm(reg_tm), .cfg_tk(reg_tk), .cfg_tn(reg_tn),
  .mem_req_valid(core_req_valid), .mem_req_ready(core_req_ready),
  .mem_req_sel(core_req_sel), .mem_req_addr(core_req_addr), .mem_req_len(core_req_len),
  .mem_rsp_valid(core_rsp_valid), .mem_rsp_data(core_rsp_data),
  .out_valid(core_out_valid), .out_ready(core_out_ready),
  .out_data(core_out_data), .out_row(core_out_row), .out_col(core_out_col), .out_last(core_out_last),
  .busy(core_busy), .done(core_done), .error(core_error),
  .cycles(core_cycles), .load_busy_cycles(core_load_cyc), .comp_busy_cycles(core_comp_cyc),
  .drain_busy_cycles(core_drain_cyc), .overlap_cycles(core_overlap_cyc),
  .bytes_read_a(core_bytes_a), .bytes_read_b(core_bytes_b)
 );

 // ---------------- 64-Byte Burst Cache Read Master ----------------
 localparam [2:0]
  RD_IDLE   = 3'd0,
  RD_AR     = 3'd1,
  RD_R      = 3'd2,
  RD_AR2    = 3'd3,
  RD_R2     = 3'd4;

 reg [2:0]   rd_state;
 reg         line_valid;
 reg [25:0]  line_tag;
 reg [511:0] line_data;

 reg [25:0]  pend_tag;
 reg [5:0]   pend_off;
 reg [3:0]   pend_head_cnt;
 reg         pend_cross;
 reg [63:0]  pend_head_bytes;
 reg [2:0]   beat_idx;
 reg         rd_burst_err;

 wire [31:0] rd_byte_addr = (core_req_sel ? reg_b_base : reg_a_base) + core_req_addr;
 wire [25:0] req_tag      = rd_byte_addr[31:6];
 wire [5:0]  req_off      = rd_byte_addr[5:0];
 wire        req_cross    = ({1'b0, req_off} + {3'b0, core_req_len}) > 7'd64;
 wire        req_hit      = line_valid && (line_tag == req_tag);
 wire [511:0] hit_shifted = line_data >> ({req_off, 3'b000});
 wire [63:0] head_mask    = (64'd1 << {pend_head_cnt[2:0], 3'b000}) - 64'd1;
 wire        rd_pipeline_busy = (rd_state != RD_IDLE);

 assign core_req_ready = (rd_state == RD_IDLE);

 always @(posedge aclk) begin
  if (!aresetn) begin
   rd_state        <= RD_IDLE;
   line_valid      <= 1'b0;
   line_tag        <= 26'd0;
   line_data       <= 512'd0;
   pend_tag        <= 26'd0;
   pend_off        <= 6'd0;
   pend_head_cnt   <= 4'd0;
   pend_cross      <= 1'b0;
   pend_head_bytes <= 64'd0;
   beat_idx        <= 3'd0;
   rd_burst_err    <= 1'b0;
   m_axi_arvalid   <= 1'b0;
   m_axi_araddr    <= 32'd0;
   m_axi_arlen     <= 8'd7;
   m_axi_rready    <= 1'b0;
   core_rsp_valid  <= 1'b0;
   core_rsp_data   <= 64'd0;
  end else begin
   core_rsp_valid <= 1'b0;
   if (core_start) begin
    line_valid <= 1'b0;
   end

   case (rd_state)
    RD_IDLE: begin
     if (core_req_valid) begin
      if (req_hit && !req_cross) begin
       // 1-cycle cache-hit fast path
       core_rsp_data  <= hit_shifted[63:0];
       core_rsp_valid <= 1'b1;
      end else if (req_hit && req_cross) begin
       // First line hits, immediately fetch second 64B line
       pend_head_bytes <= hit_shifted[63:0];
       pend_head_cnt   <= 4'd8 - ({1'b0, req_off[2:0]}); // 64 - req_off is always 1..7 since req_off>=57
       pend_tag        <= req_tag + 26'd1;
       m_axi_araddr    <= {req_tag + 26'd1, 6'd0};
       m_axi_arlen     <= 8'd7;
       m_axi_arvalid   <= 1'b1;
       beat_idx        <= 3'd0;
       rd_burst_err    <= 1'b0;
       rd_state        <= RD_AR2;
      end else begin
       // Cache miss: fetch 64B line via 8-beat ARLEN=7 INCR burst
       pend_tag        <= req_tag;
       pend_off        <= req_off;
       pend_cross      <= req_cross;
       pend_head_cnt   <= 4'd8 - ({1'b0, req_off[2:0]});
       m_axi_araddr    <= {req_tag, 6'd0};
       m_axi_arlen     <= 8'd7;
       m_axi_arvalid   <= 1'b1;
       beat_idx        <= 3'd0;
       rd_burst_err    <= 1'b0;
       rd_state        <= RD_AR;
      end
     end
    end

    RD_AR: begin
     if (m_axi_arready) begin
      m_axi_arvalid <= 1'b0;
      m_axi_rready  <= 1'b1;
      rd_state      <= RD_R;
     end
    end

    RD_R: begin
     if (m_axi_rvalid) begin
      line_data[{beat_idx, 6'd0} +: 64] <= m_axi_rdata;
      if (m_axi_rresp[1]) rd_burst_err <= 1'b1;
      if (beat_idx == 3'd7) begin
       m_axi_rready <= 1'b0;
       line_tag     <= pend_tag;
       if (!pend_cross) begin
        // Never cache a line containing SLVERR/DECERR beats
        line_valid <= !(rd_burst_err || m_axi_rresp[1]);
        // Use combinatorial splice with final beat so we don't wait an extra cycle
        if (pend_off[5:3] == 3'd7) begin
         core_rsp_data <= m_axi_rdata >> ({pend_off[2:0], 3'b000});
        end else begin
         core_rsp_data <= ({m_axi_rdata, line_data[447:0]} >> ({pend_off, 3'b000}));
        end
        core_rsp_valid <= 1'b1;
        rd_state       <= RD_IDLE;
       end else begin
        // Cross-64B boundary: pend_off is 57..63 (always inside final beat 7 of line 0!)
        line_valid      <= 1'b0;
        pend_head_bytes <= m_axi_rdata >> ({pend_off[2:0], 3'b000});
        pend_tag        <= pend_tag + 26'd1;
        m_axi_araddr    <= {pend_tag + 26'd1, 6'd0};
        m_axi_arlen     <= 8'd7;
        m_axi_arvalid   <= 1'b1;
        beat_idx        <= 3'd0;
        rd_burst_err    <= 1'b0;
        rd_state        <= RD_AR2;
       end
      end else begin
       beat_idx <= beat_idx + 3'd1;
      end
     end
    end

    RD_AR2: begin
     if (m_axi_arready) begin
      m_axi_arvalid <= 1'b0;
      m_axi_rready  <= 1'b1;
      rd_state      <= RD_R2;
     end
    end

    RD_R2: begin
     if (m_axi_rvalid) begin
      line_data[{beat_idx, 6'd0} +: 64] <= m_axi_rdata;
      if (m_axi_rresp[1]) rd_burst_err <= 1'b1;
      if (beat_idx == 3'd0) begin
       // We already have the needed head of line 1 on beat 0! Stitch immediately, finish filling cache.
       core_rsp_data  <= (m_axi_rdata << ({pend_head_cnt[2:0], 3'b000})) | (pend_head_bytes & head_mask);
       core_rsp_valid <= 1'b1;
      end
      if (beat_idx == 3'd7) begin
       m_axi_rready <= 1'b0;
       line_valid   <= !(rd_burst_err || m_axi_rresp[1]);
       line_tag     <= pend_tag;
       rd_state     <= RD_IDLE;
      end else begin
       beat_idx <= beat_idx + 3'd1;
      end
     end
    end

    default: rd_state <= RD_IDLE;
   endcase
  end
 end

 // ---------------- 64-bit Write Coalescing + Pipelined BRESP Master ----------------
 localparam [0:0] WR_IDLE = 1'b0, WR_SEND = 1'b1;
 reg        wr_state;
 reg        aw_done, w_done;
 reg [4:0]  b_inflight;

 reg        coal_valid;
 reg [28:0] coal_waddr;
 reg [63:0] coal_data;
 reg [7:0]  coal_strb;

 wire [31:0] wr_elem_idx  = ({16'd0, core_out_row} * {16'd0, reg_N}) + {16'd0, core_out_col};
 wire [31:0] wr_byte_addr = reg_c_base + {wr_elem_idx[29:0], 2'b00};
 wire [28:0] cur_waddr    = wr_byte_addr[31:3];
 wire [63:0] cur_wdata    = wr_byte_addr[2] ? {core_out_data, 32'd0} : {32'd0, core_out_data};
 wire [7:0]  cur_wstrb    = wr_byte_addr[2] ? 8'hF0 : 8'h0F;

 wire same_word_as_coal   = coal_valid && (cur_waddr == coal_waddr);
 wire can_accept_out      = (!coal_valid) || same_word_as_coal || ((wr_state == WR_IDLE) && (b_inflight < 5'd16));
 wire wr_pipeline_busy    = coal_valid || (wr_state != WR_IDLE) || (b_inflight != 5'd0);

 assign core_out_ready = can_accept_out;
 assign m_axi_bready   = 1'b1;

 always @(posedge aclk) begin
  if (!aresetn) begin
   wr_state      <= WR_IDLE;
   aw_done       <= 1'b0;
   w_done        <= 1'b0;
   b_inflight    <= 5'd0;
   coal_valid    <= 1'b0;
   coal_waddr    <= 29'd0;
   coal_data     <= 64'd0;
   coal_strb     <= 8'd0;
   m_axi_awvalid <= 1'b0;
   m_axi_awaddr  <= 32'd0;
   m_axi_wvalid  <= 1'b0;
   m_axi_wdata   <= 64'd0;
   m_axi_wstrb   <= 8'd0;
  end else begin
   // Track outstanding BRESPs
   case ({((wr_state == WR_SEND) && (aw_done || (m_axi_awvalid && m_axi_awready)) &&
            (w_done  || (m_axi_wvalid  && m_axi_wready))), m_axi_bvalid})
    2'b10: b_inflight <= b_inflight + 5'd1;
    2'b01: b_inflight <= b_inflight - 5'd1;
    default: begin end
   endcase

   // AXI AW/W handshake FSM
   if (wr_state == WR_SEND) begin
    if (m_axi_awvalid && m_axi_awready) begin
     m_axi_awvalid <= 1'b0;
     aw_done       <= 1'b1;
    end
    if (m_axi_wvalid && m_axi_wready) begin
     m_axi_wvalid <= 1'b0;
     w_done       <= 1'b1;
    end
    if ((aw_done || (m_axi_awvalid && m_axi_awready)) &&
        (w_done  || (m_axi_wvalid  && m_axi_wready))) begin
     wr_state <= WR_IDLE;
    end
   end

   // Coalesce buffer & issue triggers
   if (core_out_valid && core_out_ready) begin
    if (!coal_valid) begin
     if (core_out_last && (wr_state == WR_IDLE) && (b_inflight < 5'd16)) begin
      // Final element: issue directly if transmitter idle
      m_axi_awaddr  <= {cur_waddr, 3'b000};
      m_axi_awvalid <= 1'b1;
      m_axi_wdata   <= cur_wdata;
      m_axi_wstrb   <= cur_wstrb;
      m_axi_wvalid  <= 1'b1;
      aw_done       <= 1'b0;
      w_done        <= 1'b0;
      wr_state      <= WR_SEND;
     end else begin
      coal_valid <= 1'b1;
      coal_waddr <= cur_waddr;
      coal_data  <= cur_wdata;
      coal_strb  <= cur_wstrb;
     end
    end else if (same_word_as_coal) begin
     // Merge into same 64-bit DDR word!
     if (wr_byte_addr[2]) begin
      coal_data[63:32] <= core_out_data;
      coal_strb[7:4]   <= 4'hF;
     end else begin
      coal_data[31:0]  <= core_out_data;
      coal_strb[3:0]   <= 4'hF;
     end
     // Immediately flush if transmitter is idle (either complete 8B or last element)
     if ((wr_state == WR_IDLE) && (b_inflight < 5'd16)) begin
      m_axi_awaddr  <= {coal_waddr, 3'b000};
      m_axi_awvalid <= 1'b1;
      m_axi_wdata   <= wr_byte_addr[2] ? {core_out_data, coal_data[31:0]} : {coal_data[63:32], core_out_data};
      m_axi_wstrb   <= coal_strb | cur_wstrb;
      m_axi_wvalid  <= 1'b1;
      aw_done       <= 1'b0;
      w_done        <= 1'b0;
      wr_state      <= WR_SEND;
      coal_valid    <= 1'b0;
     end
    end else begin
     // Different 64-bit word & transmitter idle: flush old coal_data, save new element
     m_axi_awaddr  <= {coal_waddr, 3'b000};
     m_axi_awvalid <= 1'b1;
     m_axi_wdata   <= coal_data;
     m_axi_wstrb   <= coal_strb;
     m_axi_wvalid  <= 1'b1;
     aw_done       <= 1'b0;
     w_done        <= 1'b0;
     wr_state      <= WR_SEND;
     coal_valid    <= 1'b1;
     coal_waddr    <= cur_waddr;
     coal_data     <= cur_wdata;
     coal_strb     <= cur_wstrb;
    end
   end else if (coal_valid && (wr_state == WR_IDLE) && (b_inflight < 5'd16) &&
                (!core_out_valid || (coal_strb == 8'hFF) || core_done_seen)) begin
    // Flush pending coalesced/trailing word once full or core finished draining
    m_axi_awaddr  <= {coal_waddr, 3'b000};
    m_axi_awvalid <= 1'b1;
    m_axi_wdata   <= coal_data;
    m_axi_wstrb   <= coal_strb;
    m_axi_wvalid  <= 1'b1;
    aw_done       <= 1'b0;
    w_done        <= 1'b0;
    wr_state      <= WR_SEND;
    coal_valid    <= 1'b0;
   end
  end
 end

 // ---------------- AXI4-Lite Control Register Interface ----------------
 reg       aw_latched, w_latched;
 reg [5:0] aw_addr_lat;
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
   core_start     <= 1'b0;
   reg_M          <= 16'd0;
   reg_K          <= 16'd0;
   reg_N          <= 16'd0;
   reg_tm         <= 8'd32;
   reg_tk         <= 8'd32;
   reg_tn         <= 8'd64;
   reg_a_base     <= 32'd0;
   reg_b_base     <= 32'd0;
   reg_c_base     <= 32'd0;
   core_done_seen <= 1'b0;
   done_sticky    <= 1'b0;
   axi_err_sticky <= 1'b0;
  end else begin
   core_start <= 1'b0;

   if ((m_axi_rvalid && m_axi_rready && m_axi_rresp[1]) ||
       (m_axi_bvalid && m_axi_bready && m_axi_bresp[1])) begin
    axi_err_sticky <= 1'b1;
   end

   if (core_done) core_done_seen <= 1'b1;
   if (core_done_seen && !wr_pipeline_busy && !rd_pipeline_busy) begin
    done_sticky    <= 1'b1;
    core_done_seen <= 1'b0;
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
    case (aw_addr_lat[5:2])
     4'h0: if (w_data_lat[0]) begin core_start <= 1'b1; done_sticky <= 1'b0; core_done_seen <= 1'b0; axi_err_sticky <= 1'b0; end
     4'h1: if (w_data_lat[1]) done_sticky <= 1'b0;
     4'h2: reg_M <= w_data_lat[15:0];
     4'h3: reg_K <= w_data_lat[15:0];
     4'h4: reg_N <= w_data_lat[15:0];
     4'h5: begin reg_tm <= w_data_lat[7:0]; reg_tk <= w_data_lat[15:8]; reg_tn <= w_data_lat[23:16]; end
     4'h6: reg_a_base <= w_data_lat;
     4'h7: reg_b_base <= w_data_lat;
     4'h8: reg_c_base <= w_data_lat;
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
     4'h1: s_axi_rdata <= {29'd0, (core_error || axi_err_sticky), done_sticky, (core_busy || wr_pipeline_busy || rd_pipeline_busy)};
     4'h2: s_axi_rdata <= {16'd0, reg_M};
     4'h3: s_axi_rdata <= {16'd0, reg_K};
     4'h4: s_axi_rdata <= {16'd0, reg_N};
     4'h5: s_axi_rdata <= {8'd0, reg_tn, reg_tk, reg_tm};
     4'h6: s_axi_rdata <= reg_a_base;
     4'h7: s_axi_rdata <= reg_b_base;
     4'h8: s_axi_rdata <= reg_c_base;
     4'h9: s_axi_rdata <= core_cycles[31:0];
     4'hA: s_axi_rdata <= core_cycles[63:32];
     4'hB: s_axi_rdata <= core_load_cyc[31:0];
     4'hC: s_axi_rdata <= core_comp_cyc[31:0];
     4'hD: s_axi_rdata <= core_overlap_cyc[31:0];
     4'hE: s_axi_rdata <= core_bytes_a[31:0];
     4'hF: s_axi_rdata <= core_bytes_b[31:0];
     default: s_axi_rdata <= 32'd0;
    endcase
   end else begin
    s_axi_arready <= 1'b0;
    if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
   end
  end
 end
endmodule
