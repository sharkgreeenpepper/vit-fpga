// M4: AXI4-Lite Slave (Control/Status/Counters) + AXI4-Full 64-bit Master (DDR3 HP0)
// wrapper around gemm_tiled_wide.
// - Supports arbitrary unaligned byte offsets for A/B (1- or 2-beat 64-bit AXI4 INCR read)
// - Writes INT32 C directly to DDR3 with byte strobes (4-byte aligned, 64-bit bus)
// - Gates STATUS.done until all outstanding AXI write responses (BRESP) have completed
module gemm_axi_wrapper #(
 parameter integer MAX_TM     = 32,
 parameter integer MAX_TK     = 32,
 parameter integer MAX_TN     = 32,
 parameter integer P          = 16,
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
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM BREADY" *)  output reg         m_axi_bready,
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

 // ---------------- AXI4 Read Master Bridge (Unaligned-Safe) ----------------
 localparam [1:0] RD_IDLE = 2'd0, RD_AR = 2'd1, RD_R0 = 2'd2, RD_R1 = 2'd3;
 reg [1:0]  rd_state;
 reg [2:0]  rd_off;
 reg        rd_cross;
 reg [63:0] rd_beat0;

 wire [31:0] rd_byte_addr = (core_req_sel ? reg_b_base : reg_a_base) + core_req_addr;
 wire [2:0]  rd_byte_off  = rd_byte_addr[2:0];
 wire        rd_will_cross = ({1'b0, rd_byte_off} + {1'b0, core_req_len}) > 4'd8;
 wire [127:0] rd_concat   = {m_axi_rdata, rd_beat0};
 wire [127:0] rd_shifted  = rd_concat >> ({rd_off, 3'b000});

 assign core_req_ready = (rd_state == RD_IDLE);

 always @(posedge aclk) begin
  if (!aresetn) begin
   rd_state       <= RD_IDLE;
   m_axi_arvalid  <= 1'b0;
   m_axi_araddr   <= 32'd0;
   m_axi_arlen    <= 8'd0;
   m_axi_rready   <= 1'b0;
   rd_off         <= 3'd0;
   rd_cross       <= 1'b0;
   rd_beat0       <= 64'd0;
   core_rsp_valid <= 1'b0;
   core_rsp_data  <= 64'd0;
  end else begin
   core_rsp_valid <= 1'b0;
   case (rd_state)
    RD_IDLE: begin
     if (core_req_valid) begin
      m_axi_araddr  <= {rd_byte_addr[31:3], 3'b000};
      m_axi_arlen   <= rd_will_cross ? 8'd1 : 8'd0;
      m_axi_arvalid <= 1'b1;
      rd_off        <= rd_byte_off;
      rd_cross      <= rd_will_cross;
      rd_state      <= RD_AR;
     end
    end

    RD_AR: begin
     if (m_axi_arready) begin
      m_axi_arvalid <= 1'b0;
      m_axi_rready  <= 1'b1;
      rd_state      <= RD_R0;
     end
    end

    RD_R0: begin
     if (m_axi_rvalid) begin
      if (!rd_cross) begin
       m_axi_rready   <= 1'b0;
       core_rsp_data  <= m_axi_rdata >> ({rd_off, 3'b000});
       core_rsp_valid <= 1'b1;
       rd_state       <= RD_IDLE;
      end else begin
       rd_beat0 <= m_axi_rdata;
       rd_state <= RD_R1;
      end
     end
    end

    RD_R1: begin
     if (m_axi_rvalid) begin
      m_axi_rready   <= 1'b0;
      core_rsp_data  <= rd_shifted[63:0];
      core_rsp_valid <= 1'b1;
      rd_state       <= RD_IDLE;
     end
    end

    default: rd_state <= RD_IDLE;
   endcase
  end
 end

 // ---------------- AXI4 Write Master Bridge (INT32 C -> DDR3) ----------------
 localparam [1:0] WR_IDLE = 2'd0, WR_SEND = 2'd1, WR_B = 2'd2;
 reg [1:0] wr_state;
 reg       aw_done, w_done;

 wire [31:0] wr_elem_idx  = ({16'd0, core_out_row} * {16'd0, reg_N}) + {16'd0, core_out_col};
 wire [31:0] wr_byte_addr = reg_c_base + {wr_elem_idx[29:0], 2'b00};
 wire        wr_busy      = (wr_state != WR_IDLE);

 assign core_out_ready = (wr_state == WR_IDLE);

 always @(posedge aclk) begin
  if (!aresetn) begin
   wr_state      <= WR_IDLE;
   m_axi_awvalid <= 1'b0;
   m_axi_awaddr  <= 32'd0;
   m_axi_wvalid  <= 1'b0;
   m_axi_wdata   <= 64'd0;
   m_axi_wstrb   <= 8'd0;
   m_axi_bready  <= 1'b0;
   aw_done       <= 1'b0;
   w_done        <= 1'b0;
  end else begin
   case (wr_state)
    WR_IDLE: begin
     if (core_out_valid) begin
      m_axi_awaddr  <= {wr_byte_addr[31:3], 3'b000};
      m_axi_awvalid <= 1'b1;
      m_axi_wdata   <= wr_byte_addr[2] ? {core_out_data, 32'd0} : {32'd0, core_out_data};
      m_axi_wstrb   <= wr_byte_addr[2] ? 8'hF0 : 8'h0F;
      m_axi_wvalid  <= 1'b1;
      aw_done       <= 1'b0;
      w_done        <= 1'b0;
      wr_state      <= WR_SEND;
     end
    end

    WR_SEND: begin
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
   reg_tn         <= 8'd32;
   reg_a_base     <= 32'd0;
   reg_b_base     <= 32'd0;
   reg_c_base     <= 32'd0;
   core_done_seen <= 1'b0;
   done_sticky    <= 1'b0;
  end else begin
   core_start <= 1'b0;

   // Gate done_sticky until all AXI writes have received BRESP
   if (core_done) core_done_seen <= 1'b1;
   if (core_done_seen && !wr_busy) begin
    done_sticky    <= 1'b1;
    core_done_seen <= 1'b0;
   end

   // Write channel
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
     4'h0: if (w_data_lat[0]) begin core_start <= 1'b1; done_sticky <= 1'b0; core_done_seen <= 1'b0; end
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

   // Read channel
   if (!s_axi_rvalid && s_axi_arvalid) begin
    s_axi_arready <= 1'b1;
    s_axi_rvalid  <= 1'b1;
    case (s_axi_araddr[5:2])
     4'h0: s_axi_rdata <= 32'd0;
     4'h1: s_axi_rdata <= {29'd0, core_error, done_sticky, (core_busy || wr_busy)};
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
