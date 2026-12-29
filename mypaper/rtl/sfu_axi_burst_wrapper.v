// Phase B5: 64-Byte Burst Read/Write AXI4 Wrapper around resource-shared sfu_unified
// - Drop-in register-compatible upgrade over sfu_axi_unified_wrapper (0x43C10000)
// - Read side: 2-slot 64B ARLEN=7 ping-pong line cache with bounded non-speculative next-line prefetch
// - Write side: decoupled 64B AWLEN=0..7 staging + TX burst coalescer with up to 16 inflight BRESPs
// - Supports arbitrary 2-byte aligned base addresses (zero corruption via per-byte WSTRB)
module sfu_axi_burst_wrapper #(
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
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM AWLEN" *)   output reg  [7:0]  m_axi_awlen,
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
 (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI_MEM WLAST" *)   output reg         m_axi_wlast,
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

 function [2:0] first_nz;
  input [7:0] m;
  begin
   if      (m[0]) first_nz = 3'd0;
   else if (m[1]) first_nz = 3'd1;
   else if (m[2]) first_nz = 3'd2;
   else if (m[3]) first_nz = 3'd3;
   else if (m[4]) first_nz = 3'd4;
   else if (m[5]) first_nz = 3'd5;
   else if (m[6]) first_nz = 3'd6;
   else           first_nz = 3'd7;
  end
 endfunction

 function [2:0] last_nz;
  input [7:0] m;
  begin
   if      (m[7]) last_nz = 3'd7;
   else if (m[6]) last_nz = 3'd6;
   else if (m[5]) last_nz = 3'd5;
   else if (m[4]) last_nz = 3'd4;
   else if (m[3]) last_nz = 3'd3;
   else if (m[2]) last_nz = 3'd2;
   else if (m[1]) last_nz = 3'd1;
   else           last_nz = 3'd0;
  end
 endfunction

 // ---------------- Control Registers ----------------
 reg        host_start;
 reg [1:0]  reg_mode;
 reg [15:0] reg_vec_len, reg_num_rows;
 reg [31:0] reg_in_base, reg_out_base, reg_gamma_base, reg_beta_base;
 reg        done_sticky;
 reg        axi_err_sticky;

 // Core wires
 reg         core_soft_rst;
 wire        sfu_rstn = aresetn && !core_soft_rst;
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

 sfu_unified #(.MAX_LEN(MAX_LEN)) u_sfu (
  .clk(aclk), .rstn(sfu_rstn),
  .start(core_start), .mode(reg_mode), .vec_len(reg_vec_len), .num_rows(reg_num_rows),
  .gamma_we(gamma_we), .gamma_addr(param_addr), .gamma_wdata(param_wdata),
  .beta_we(beta_we),   .beta_addr(param_addr),  .beta_wdata(param_wdata),
  .in_valid(core_in_valid), .in_data(core_in_data), .in_ready(core_in_ready),
  .out_valid(core_out_valid), .out_data(core_out_data), .out_ready(core_out_ready),
  .busy(core_busy), .done(core_done), .error(core_error),
  .cycles(core_cycles), .elems_done(core_elems_done)
 );

 // ---------------- Read Master: 2-Slot 64B ARLEN=7 Ping-Pong + Bounded Prefetch ----------------
 localparam [2:0]
  M_IDLE        = 3'd0,
  M_PRE_GAMMA   = 3'd1,
  M_PRE_BETA    = 3'd2,
  M_KICK_CORE   = 3'd3,
  M_STREAM_IN   = 3'd4,
  M_WAIT_DONE   = 3'd5,
  M_ABORT       = 3'd6;

 localparam [1:0] AXR_IDLE = 2'd0, AXR_AR = 2'd1, AXR_R = 2'd2;

 reg [2:0]   mstate;
 reg [1:0]   axr_state;
 reg         err_abort;
 reg         rd_slot_vld  [0:1];
 reg [25:0]  rd_slot_tag  [0:1];
 reg [511:0] rd_slot_data [0:1];
 reg         axr_slot;
 reg [25:0]  axr_tag;
 reg [2:0]   axr_beat;
 reg         axr_err;
 reg         rd_fill_toggle;
 reg [31:0]  rd_byte_ptr;
 reg [25:0]  rd_end_tag;
 reg [15:0]  pre_idx;
 reg [31:0]  stream_rem;
 reg         core_done_seen;
 reg         param_err;
 reg [63:0]  total_cycles;

 wire [25:0] rd_tag        = rd_byte_ptr[31:6];
 wire [4:0]  rd_hw_idx     = rd_byte_ptr[5:1];
 wire        rd_hit0       = rd_slot_vld[0] && (rd_slot_tag[0] == rd_tag);
 wire        rd_hit1       = rd_slot_vld[1] && (rd_slot_tag[1] == rd_tag);
 wire        rd_hit        = rd_hit0 || rd_hit1;
 wire [15:0] rd_halfword   = rd_hit0 ? rd_slot_data[0][{rd_hw_idx, 4'b0000} +: 16]
                                     : rd_slot_data[1][{rd_hw_idx, 4'b0000} +: 16];

 wire [25:0] rd_next_tag   = rd_tag + 26'd1;
 wire        rd_next_ok    = (rd_tag < rd_end_tag);
 wire        rd_next_hit   = (rd_slot_vld[0] && (rd_slot_tag[0] == rd_next_tag)) ||
                             (rd_slot_vld[1] && (rd_slot_tag[1] == rd_next_tag));
 wire        rd_phase_need = (mstate == M_PRE_GAMMA) || (mstate == M_PRE_BETA) ||
                             ((mstate == M_STREAM_IN) && (stream_rem != 32'd0));
 wire        rd_busy       = (axr_state != AXR_IDLE);
 wire        rd_err_now    = m_axi_rvalid && m_axi_rready && m_axi_rresp[1];
 wire        wr_err_now    = m_axi_bvalid && m_axi_bready && m_axi_bresp[1];
 wire        err_trigger   = (mstate != M_IDLE) && (mstate != M_ABORT) && (rd_err_now || wr_err_now);
 wire        wr_abort_now  = err_abort || err_trigger;

 wire [31:0] gamma_end_byte = reg_gamma_base + {15'd0, reg_vec_len, 1'b0} - 32'd1;
 wire [31:0] beta_end_byte  = reg_beta_base  + {15'd0, reg_vec_len, 1'b0} - 32'd1;
 wire [31:0] in_end_byte    = reg_in_base    + {stream_rem[30:0], 1'b0}   - 32'd1;

 // ---------------- Write Master: Decoupled 64B AWLEN=0..7 Burst Coalescer + 16 BRESPs ----------------
 localparam [1:0] TX_IDLE = 2'd0, TX_PREP = 2'd1, TX_SEND = 2'd2;

 reg        st_valid;
 reg [25:0] st_tag;
 reg [63:0] st_data [0:7];
 reg [7:0]  st_strb [0:7];

 reg [1:0]  tx_state;
 reg [25:0] tx_tag;
 reg [63:0] tx_data [0:7];
 reg [7:0]  tx_strb [0:7];
 reg [2:0]  tx_first, tx_last, tx_idx;
 reg        tx_aw_done, tx_w_done;
 reg [4:0]  b_inflight;

 reg [31:0] wr_byte_ptr;
 reg [31:0] wr_rem;

 wire [25:0] wr_tag      = wr_byte_ptr[31:6];
 wire [2:0]  wr_beat     = wr_byte_ptr[5:3];
 wire [1:0]  wr_lane     = wr_byte_ptr[2:1];
 wire [63:0] elem_wdata  = ({48'd0, core_out_data}) << ({wr_lane, 4'b0000});
 wire [7:0]  elem_wstrb  = 8'b0000_0011 << ({wr_lane, 1'b0});
 wire [63:0] elem_mask;
 genvar gm;
 generate
  for (gm = 0; gm < 8; gm = gm + 1) begin : gen_elem_mask
   assign elem_mask[8*gm +: 8] = {8{elem_wstrb[gm]}};
  end
 endgenerate

 wire [7:0] st_beat_nz = {
  |st_strb[7], |st_strb[6], |st_strb[5], |st_strb[4],
  |st_strb[3], |st_strb[2], |st_strb[1], |st_strb[0]
 };
 wire st_full = (&st_strb[0]) && (&st_strb[1]) && (&st_strb[2]) && (&st_strb[3]) &&
                (&st_strb[4]) && (&st_strb[5]) && (&st_strb[6]) && (&st_strb[7]);
 wire st_same_line = st_valid && (st_tag == wr_tag);
 wire tx_can_take  = (tx_state == TX_IDLE) && (b_inflight < 5'd16);
 wire wr_can_pack  = (!st_valid) || st_same_line || tx_can_take;
 wire wr_busy_all  = st_valid || (tx_state != TX_IDLE) || (b_inflight != 5'd0);

 wire [2:0] st_first = first_nz(st_beat_nz);
 wire [2:0] st_last  = last_nz(st_beat_nz);

 assign core_out_ready = wr_can_pack && !wr_abort_now;

 // Read + Core Control FSM
 always @(posedge aclk) begin
  if (!aresetn) begin
   mstate          <= M_IDLE;
   axr_state       <= AXR_IDLE;
   err_abort       <= 1'b0;
   core_soft_rst   <= 1'b0;
   rd_slot_vld[0]  <= 1'b0;
   rd_slot_vld[1]  <= 1'b0;
   rd_slot_tag[0]  <= 26'd0;
   rd_slot_tag[1]  <= 26'd0;
   rd_slot_data[0] <= 512'd0;
   rd_slot_data[1] <= 512'd0;
   axr_slot        <= 1'b0;
   axr_tag         <= 26'd0;
   axr_beat        <= 3'd0;
   axr_err         <= 1'b0;
   rd_fill_toggle  <= 1'b0;
   rd_byte_ptr     <= 32'd0;
   rd_end_tag      <= 26'd0;
   pre_idx         <= 16'd0;
   stream_rem      <= 32'd0;
   core_start      <= 1'b0;
   gamma_we        <= 1'b0;
   beta_we         <= 1'b0;
   param_addr      <= 8'd0;
   param_wdata     <= 16'sd0;
   core_in_valid   <= 1'b0;
   core_in_data    <= 16'sd0;
   m_axi_arvalid   <= 1'b0;
   m_axi_araddr    <= 32'd0;
   m_axi_arlen     <= 8'd7;
   m_axi_rready    <= 1'b0;
   core_done_seen  <= 1'b0;
   done_sticky     <= 1'b0;
   param_err       <= 1'b0;
   axi_err_sticky  <= 1'b0;
   total_cycles    <= 64'd0;
  end else begin
   core_start <= 1'b0;
   gamma_we   <= 1'b0;
   beta_we    <= 1'b0;

   if (mstate != M_IDLE) total_cycles <= total_cycles + 64'd1;
   if (rd_err_now || wr_err_now) begin
    axi_err_sticky <= 1'b1;
   end

   // AXI4 64B Read Burst Engine (ARLEN=7)
   case (axr_state)
    AXR_IDLE: begin
     if (rd_phase_need && !err_abort && !rd_err_now && !wr_err_now) begin
      if (!rd_hit) begin
       // Demand miss: allocate slot that does not hold current line
       axr_slot                   <= rd_fill_toggle;
       rd_fill_toggle             <= ~rd_fill_toggle;
       rd_slot_vld[rd_fill_toggle] <= 1'b0;
       axr_tag                    <= rd_tag;
       axr_beat                   <= 3'd0;
       axr_err                    <= 1'b0;
       m_axi_araddr               <= {rd_tag, 6'd0};
       m_axi_arlen                <= 8'd7;
       m_axi_arvalid              <= 1'b1;
       axr_state                  <= AXR_AR;
      end else if (rd_next_ok && !rd_next_hit) begin
       // Bounded sequential next-line prefetch into the alternate slot
       axr_slot                   <= rd_hit0 ? 1'b1 : 1'b0;
       rd_slot_vld[rd_hit0 ? 1'b1 : 1'b0] <= 1'b0;
       axr_tag                    <= rd_next_tag;
       axr_beat                   <= 3'd0;
       axr_err                    <= 1'b0;
       m_axi_araddr               <= {rd_next_tag, 6'd0};
       m_axi_arlen                <= 8'd7;
       m_axi_arvalid              <= 1'b1;
       axr_state                  <= AXR_AR;
      end
     end
    end

    AXR_AR: begin
     if (m_axi_arready) begin
      m_axi_arvalid <= 1'b0;
      m_axi_rready  <= 1'b1;
      axr_state     <= AXR_R;
     end
    end

    AXR_R: begin
     if (m_axi_rvalid) begin
      rd_slot_data[axr_slot][{axr_beat, 6'd0} +: 64] <= m_axi_rdata;
      if (m_axi_rresp[1]) axr_err <= 1'b1;
      if (axr_beat == 3'd7) begin
       m_axi_rready           <= 1'b0;
       rd_slot_tag[axr_slot]  <= axr_tag;
       rd_slot_vld[axr_slot]  <= !(axr_err || m_axi_rresp[1] || err_abort);
       axr_state              <= AXR_IDLE;
      end else begin
       axr_beat <= axr_beat + 3'd1;
      end
     end
    end

    default: axr_state <= AXR_IDLE;
   endcase

   // Main SFU Job FSM
   case (mstate)
    M_IDLE: begin
     core_in_valid <= 1'b0;
     if (host_start) begin
      done_sticky    <= 1'b0;
      core_done_seen <= 1'b0;
      rd_slot_vld[0] <= 1'b0;
      rd_slot_vld[1] <= 1'b0;
      axi_err_sticky <= 1'b0;
      err_abort      <= 1'b0;
      core_soft_rst  <= 1'b0;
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
        rd_end_tag  <= gamma_end_byte[31:6];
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
       pre_idx     <= 16'd0;
       rd_byte_ptr <= reg_beta_base;
       rd_end_tag  <= beta_end_byte[31:6];
       mstate      <= M_PRE_BETA;
      end else begin
       pre_idx <= pre_idx + 16'd1;
      end
     end
    end

    M_PRE_BETA: begin
     if (rd_hit) begin
      beta_we     <= 1'b1;
      param_addr  <= pre_idx[7:0];
      param_wdata <= rd_halfword;
      rd_byte_ptr <= rd_byte_ptr + 32'd2;
      if (pre_idx + 16'd1 == reg_vec_len) begin
       mstate <= M_KICK_CORE;
      end else begin
       pre_idx <= pre_idx + 16'd1;
      end
     end
    end

    M_KICK_CORE: begin
     core_start  <= 1'b1;
     rd_byte_ptr <= reg_in_base;
     rd_end_tag  <= in_end_byte[31:6];
     mstate      <= M_STREAM_IN;
    end

    M_STREAM_IN: begin
     if (core_in_valid && core_in_ready) begin
      core_in_valid <= 1'b0;
      if (stream_rem == 32'd0) mstate <= M_WAIT_DONE;
     end
     if ((!core_in_valid || core_in_ready) && stream_rem != 32'd0) begin
      if (rd_hit) begin
       core_in_data  <= rd_halfword;
       core_in_valid <= 1'b1;
       rd_byte_ptr   <= rd_byte_ptr + 32'd2;
       stream_rem    <= stream_rem - 32'd1;
      end
     end
     if (core_done) core_done_seen <= 1'b1;
    end

    M_WAIT_DONE: begin
     core_in_valid <= 1'b0;
     if (core_done) core_done_seen <= 1'b1;
     if ((core_done || core_done_seen) && !wr_busy_all && !rd_busy) begin
      done_sticky <= 1'b1;
      mstate      <= M_IDLE;
     end
    end

    M_ABORT: begin
     core_in_valid  <= 1'b0;
     core_soft_rst  <= 1'b1;
     rd_slot_vld[0] <= 1'b0;
     rd_slot_vld[1] <= 1'b0;
     if (!rd_busy && !wr_busy_all) begin
      core_soft_rst <= 1'b0;
      err_abort     <= 1'b0;
      done_sticky   <= 1'b1;
      mstate        <= M_IDLE;
     end
    end

    default: mstate <= M_IDLE;
   endcase

   if (err_trigger) begin
    err_abort      <= 1'b1;
    core_soft_rst  <= 1'b1;
    core_start     <= 1'b0;
    gamma_we       <= 1'b0;
    beta_we        <= 1'b0;
    core_in_valid  <= 1'b0;
    rd_slot_vld[0] <= 1'b0;
    rd_slot_vld[1] <= 1'b0;
    mstate         <= M_ABORT;
   end
  end
 end

 // Decoupled 64B Write Burst Engine (Staging + TX + 16 Inflight BRESPs)
 integer bi;
 wire tx_w_finishing  = m_axi_wvalid && m_axi_wready && (tx_idx == tx_last);
 wire tx_aw_finishing = m_axi_awvalid && m_axi_awready;
 wire tx_done_now     = (tx_state == TX_SEND) &&
                        (tx_aw_done || tx_aw_finishing) &&
                        (tx_w_done  || tx_w_finishing);

 always @(posedge aclk) begin
  if (!aresetn) begin
   st_valid      <= 1'b0;
   st_tag        <= 26'd0;
   tx_state      <= TX_IDLE;
   tx_tag        <= 26'd0;
   tx_first      <= 3'd0;
   tx_last       <= 3'd0;
   tx_idx        <= 3'd0;
   tx_aw_done    <= 1'b0;
   tx_w_done     <= 1'b0;
   b_inflight    <= 5'd0;
   wr_byte_ptr   <= 32'd0;
   wr_rem        <= 32'd0;
   m_axi_awvalid <= 1'b0;
   m_axi_awaddr  <= 32'd0;
   m_axi_awlen   <= 8'd0;
   m_axi_wvalid  <= 1'b0;
   m_axi_wdata   <= 64'd0;
   m_axi_wstrb   <= 8'd0;
   m_axi_wlast   <= 1'b1;
   for (bi = 0; bi < 8; bi = bi + 1) begin
    st_data[bi] <= 64'd0;
    st_strb[bi] <= 8'd0;
    tx_data[bi] <= 64'd0;
    tx_strb[bi] <= 8'd0;
   end
  end else begin
   if (mstate == M_IDLE && host_start) begin
    wr_byte_ptr <= reg_out_base;
    wr_rem      <= {16'd0, reg_vec_len} * {16'd0, reg_num_rows};
    st_valid    <= 1'b0;
    for (bi = 0; bi < 8; bi = bi + 1) begin
     st_data[bi] <= 64'd0;
     st_strb[bi] <= 8'd0;
    end
   end

   // Inflight BRESP counter
   case ({tx_done_now, m_axi_bvalid})
    2'b10: b_inflight <= b_inflight + 5'd1;
    2'b01: b_inflight <= b_inflight - 5'd1;
    default: begin end
   endcase

   // TX Burst FSM
   case (tx_state)
    TX_IDLE: begin end

    TX_PREP: begin
     if (wr_abort_now) begin
      tx_state <= TX_IDLE;
     end else begin
      m_axi_awaddr  <= {tx_tag, tx_first, 3'b000};
      m_axi_awlen   <= {5'd0, (tx_last - tx_first)};
      m_axi_awvalid <= 1'b1;
      m_axi_wdata   <= tx_data[tx_first];
      m_axi_wstrb   <= tx_strb[tx_first];
      m_axi_wlast   <= (tx_first == tx_last);
      m_axi_wvalid  <= 1'b1;
      tx_idx        <= tx_first;
      tx_aw_done    <= 1'b0;
      tx_w_done     <= 1'b0;
      tx_state      <= TX_SEND;
     end
    end

    TX_SEND: begin
     if (tx_aw_finishing) begin
      m_axi_awvalid <= 1'b0;
      tx_aw_done    <= 1'b1;
     end
     if (m_axi_wvalid && m_axi_wready) begin
      if (tx_idx == tx_last) begin
       m_axi_wvalid <= 1'b0;
       tx_w_done    <= 1'b1;
      end else begin
       tx_idx      <= tx_idx + 3'd1;
       m_axi_wdata <= tx_data[tx_idx + 3'd1];
       m_axi_wstrb <= tx_strb[tx_idx + 3'd1];
       m_axi_wlast <= ((tx_idx + 3'd1) == tx_last);
      end
     end
     if (tx_done_now) begin
      tx_state <= TX_IDLE;
     end
    end

    default: tx_state <= TX_IDLE;
   endcase

   // Staging 64B Coalescer & Handoff
   if (wr_abort_now) begin
    st_valid <= 1'b0;
    for (bi = 0; bi < 8; bi = bi + 1) begin
     st_data[bi] <= 64'd0;
     st_strb[bi] <= 8'd0;
    end
   end else if (core_out_valid && wr_can_pack) begin
    wr_byte_ptr <= wr_byte_ptr + 32'd2;
    wr_rem      <= wr_rem - 32'd1;
    if (!st_valid) begin
     st_valid <= 1'b1;
     st_tag   <= wr_tag;
     for (bi = 0; bi < 8; bi = bi + 1) begin
      st_data[bi] <= (bi[2:0] == wr_beat) ? elem_wdata : 64'd0;
      st_strb[bi] <= (bi[2:0] == wr_beat) ? elem_wstrb : 8'd0;
     end
    end else if (st_same_line) begin
     st_data[wr_beat] <= (st_data[wr_beat] & ~elem_mask) | (elem_wdata & elem_mask);
     st_strb[wr_beat] <= st_strb[wr_beat] | elem_wstrb;
    end else begin
     // New 64B line & tx_can_take is guaranteed: flush old line to TX, start new line
     tx_tag   <= st_tag;
     tx_first <= st_first;
     tx_last  <= st_last;
     for (bi = 0; bi < 8; bi = bi + 1) begin
      tx_data[bi] <= st_data[bi];
      tx_strb[bi] <= st_strb[bi];
      st_data[bi] <= (bi[2:0] == wr_beat) ? elem_wdata : 64'd0;
      st_strb[bi] <= (bi[2:0] == wr_beat) ? elem_wstrb : 8'd0;
     end
     tx_state <= TX_PREP;
     st_valid <= 1'b1;
     st_tag   <= wr_tag;
    end
   end else if (st_valid && tx_can_take && (st_full || (wr_rem == 32'd0))) begin
    tx_tag   <= st_tag;
    tx_first <= st_first;
    tx_last  <= st_last;
    for (bi = 0; bi < 8; bi = bi + 1) begin
     tx_data[bi] <= st_data[bi];
     tx_strb[bi] <= st_strb[bi];
     st_data[bi] <= 64'd0;
     st_strb[bi] <= 8'd0;
    end
    tx_state <= TX_PREP;
    st_valid <= 1'b0;
   end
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
     4'h1: s_axi_rdata <= {29'd0, (param_err || core_error || axi_err_sticky), done_sticky, ((mstate != M_IDLE) || wr_busy_all || rd_busy)};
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
