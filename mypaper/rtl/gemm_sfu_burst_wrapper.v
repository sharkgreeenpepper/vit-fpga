// Phase B5: Multi-Outstanding Read Burst + 64B Write Burst On-Chip Fused GEMM/SFU AXI4 Wrapper
// - Drop-in register-compatible upgrade over gemm_sfu_fused_wrapper (0x43C00000, 0x00..0x4C)
// - Single-DSP48E1-per-lane gemm_tiled_bram core (supports P=64 and P=128, e.g. 64x32x128)
// - Read side: pipelined multi-outstanding 64B ARLEN=7 read cache (up to MAX_OUTST_RD inflight ARs,
//   zero speculative reads, hides real Zynq DDR3 26-cycle read latency)
// - Write side: decoupled 64B AWLEN=0..7 staging + TX burst coalescer with up to 16 inflight BRESPs
// - Preserves all 3 fuse modes: 0=INT32 GEMM, 1=GEMM->RQ->GELU (Q7.8), 2=GEMM->RQ->Softmax (UQ0.15)
module gemm_sfu_burst_wrapper #(
 parameter integer MAX_TM       = 64,
 parameter integer MAX_TK       = 32,
 parameter integer MAX_TN       = 128,
 parameter integer P            = 128,
 parameter integer BEAT_BYTES   = 8,
 parameter integer MAX_SFU_LEN  = 256,
 parameter integer MAX_OUTST_RD = 8
)(
 (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI_CTRL:M_AXI_MEM, ASSOCIATED_RESET aresetn" *)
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

 function integer clog2;
  input integer val;
  integer v;
  begin
   v = val - 1;
   clog2 = 0;
   while (v > 0) begin
    v = v >> 1;
    clog2 = clog2 + 1;
   end
  end
 endfunction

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

 localparam integer TM_BITS = (MAX_TM <= 1) ? 1 : clog2(MAX_TM);
 localparam integer RB_SZ   = MAX_TM * MAX_SFU_LEN;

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

 gemm_tiled_bram #(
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

 // ---------------- Pipelined Multi-Outstanding 64B Read Cache Master ----------------
 // Decouples core request acceptance & AR burst issuance (up to MAX_OUTST_RD inflight)
 // from R burst reception & 64B line slicing, hiding DDR3 read latency without speculation.
 localparam [1:0]
  CMD_HIT        = 2'd0,
  CMD_CROSS_HIT  = 2'd1,
  CMD_MISS       = 2'd2,
  CMD_CROSS_MISS = 2'd3;

 localparam [1:0]
  RX_IDLE = 2'd0,
  RX_R1   = 2'd1,
  RX_R2   = 2'd2;

 // Front-end command queue (16 entries) & AR queue (16 entries)
 reg [1:0]  cmd_type_q [0:15];
 reg [5:0]  cmd_off_q  [0:15];
 reg [3:0]  cmd_hcnt_q [0:15];
 reg [3:0]  cmd_wp, cmd_rp;
 reg [4:0]  cmd_cnt;

 reg [25:0] ar_tag_q [0:15];
 reg [3:0]  ar_wp, ar_rp;
 reg [4:0]  ar_cnt;
 reg [4:0]  ar_inflight;

 reg        last_iss_vld;
 reg [25:0] last_iss_tag;

 // Back-end receive line buffer
 reg [1:0]   rx_state;
 reg [511:0] cur_line;
 reg [1:0]   rx_type;
 reg [5:0]   rx_off;
 reg [3:0]   rx_hcnt;
 reg [63:0]  rx_head_bytes;
 reg [2:0]   rx_beat;

 wire [31:0] rd_byte_addr = (core_req_sel ? reg_b_base : reg_a_base) + core_req_addr;
 wire [25:0] req_tag      = rd_byte_addr[31:6];
 wire [5:0]  req_off      = rd_byte_addr[5:0];
 wire        req_cross    = ({1'b0, req_off} + {3'b0, core_req_len}) > 7'd64;
 wire        req_hit      = last_iss_vld && (last_iss_tag == req_tag);
 wire [3:0]  req_hcnt     = 4'd8 - {1'b0, req_off[2:0]};

 assign core_req_ready = (cmd_cnt < 5'd16) && (ar_cnt <= 5'd14);

 wire        cmd_push     = core_req_valid && core_req_ready;
 wire        cmd_pop      = (rx_state == RX_IDLE) && (cmd_cnt != 5'd0);
 wire [1:0]  ar_push_cnt  = !cmd_push ? 2'd0 :
                            (req_hit && !req_cross) ? 2'd0 :
                            (!req_hit && req_cross) ? 2'd2 : 2'd1;
 wire        ar_launch    = !m_axi_arvalid && (ar_cnt != 5'd0) && (ar_inflight < MAX_OUTST_RD[4:0]);
 wire        ar_hs        = m_axi_arvalid && m_axi_arready;
 wire        r_last_hs    = m_axi_rvalid && m_axi_rready && m_axi_rlast;

 wire [1:0]  head_type    = cmd_type_q[cmd_rp];
 wire [5:0]  head_off     = cmd_off_q[cmd_rp];
 wire [3:0]  head_hcnt    = cmd_hcnt_q[cmd_rp];
 wire [511:0] hit_shifted = cur_line >> ({head_off, 3'b000});
 wire [63:0] rx_head_mask = (64'd1 << {rx_hcnt[2:0], 3'b000}) - 64'd1;
 wire [511:0] r1_shifted  = ({m_axi_rdata, cur_line[447:0]}) >> ({rx_off, 3'b000});

 wire rd_pipeline_busy = (cmd_cnt != 5'd0) || (ar_cnt != 5'd0) || (rx_state != RX_IDLE) ||
                         m_axi_arvalid || (ar_inflight != 5'd0);

 always @(posedge aclk) begin
  if (!aresetn) begin
   cmd_wp         <= 4'd0;
   cmd_rp         <= 4'd0;
   cmd_cnt        <= 5'd0;
   ar_wp          <= 4'd0;
   ar_rp          <= 4'd0;
   ar_cnt         <= 5'd0;
   ar_inflight    <= 5'd0;
   last_iss_vld   <= 1'b0;
   last_iss_tag   <= 26'd0;
   rx_state       <= RX_IDLE;
   cur_line       <= 512'd0;
   rx_type        <= 2'd0;
   rx_off         <= 6'd0;
   rx_hcnt        <= 4'd0;
   rx_head_bytes  <= 64'd0;
   rx_beat        <= 3'd0;
   m_axi_arvalid  <= 1'b0;
   m_axi_araddr   <= 32'd0;
   m_axi_arlen    <= 8'd7;
   m_axi_rready   <= 1'b0;
   core_rsp_valid <= 1'b0;
   core_rsp_data  <= 64'd0;
  end else begin
   core_rsp_valid <= 1'b0;
   if (core_start) begin
    last_iss_vld <= 1'b0;
   end

   // Front-end: enqueue command & AR tags
   if (cmd_push) begin
    cmd_off_q[cmd_wp]  <= req_off;
    cmd_hcnt_q[cmd_wp] <= req_hcnt;
    cmd_wp             <= cmd_wp + 4'd1;
    if (req_hit && !req_cross) begin
     cmd_type_q[cmd_wp] <= CMD_HIT;
    end else if (req_hit && req_cross) begin
     cmd_type_q[cmd_wp] <= CMD_CROSS_HIT;
     ar_tag_q[ar_wp]    <= req_tag + 26'd1;
     ar_wp              <= ar_wp + 4'd1;
     last_iss_vld       <= 1'b1;
     last_iss_tag       <= req_tag + 26'd1;
    end else if (!req_hit && !req_cross) begin
     cmd_type_q[cmd_wp] <= CMD_MISS;
     ar_tag_q[ar_wp]    <= req_tag;
     ar_wp              <= ar_wp + 4'd1;
     last_iss_vld       <= 1'b1;
     last_iss_tag       <= req_tag;
    end else begin
     cmd_type_q[cmd_wp]       <= CMD_CROSS_MISS;
     ar_tag_q[ar_wp]          <= req_tag;
     ar_tag_q[ar_wp + 4'd1]   <= req_tag + 26'd1;
     ar_wp                    <= ar_wp + 4'd2;
     last_iss_vld             <= 1'b1;
     last_iss_tag             <= req_tag + 26'd1;
    end
   end

   case ({cmd_push, cmd_pop})
    2'b10: cmd_cnt <= cmd_cnt + 5'd1;
    2'b01: cmd_cnt <= cmd_cnt - 5'd1;
    default: begin end
   endcase

   // AR channel launch & inflight tracking
   if (ar_launch) begin
    m_axi_araddr  <= {ar_tag_q[ar_rp], 6'd0};
    m_axi_arlen   <= 8'd7;
    m_axi_arvalid <= 1'b1;
    ar_rp         <= ar_rp + 4'd1;
   end else if (ar_hs) begin
    m_axi_arvalid <= 1'b0;
   end

   ar_cnt <= ar_cnt + {3'd0, ar_push_cnt} - {4'd0, ar_launch};

   case ({ar_hs, r_last_hs})
    2'b10: ar_inflight <= ar_inflight + 5'd1;
    2'b01: ar_inflight <= ar_inflight - 5'd1;
    default: begin end
   endcase

   // Back-end: process commands in order and drain R bursts
   case (rx_state)
    RX_IDLE: begin
     if (cmd_pop) begin
      cmd_rp <= cmd_rp + 4'd1;
      case (head_type)
       CMD_HIT: begin
        core_rsp_data  <= hit_shifted[63:0];
        core_rsp_valid <= 1'b1;
       end
       CMD_CROSS_HIT: begin
        rx_head_bytes <= hit_shifted[63:0];
        rx_hcnt       <= head_hcnt;
        rx_beat       <= 3'd0;
        m_axi_rready  <= 1'b1;
        rx_state      <= RX_R2;
       end
       CMD_MISS: begin
        rx_type      <= CMD_MISS;
        rx_off       <= head_off;
        rx_beat      <= 3'd0;
        m_axi_rready <= 1'b1;
        rx_state     <= RX_R1;
       end
       CMD_CROSS_MISS: begin
        rx_type      <= CMD_CROSS_MISS;
        rx_off       <= head_off;
        rx_hcnt      <= head_hcnt;
        rx_beat      <= 3'd0;
        m_axi_rready <= 1'b1;
        rx_state     <= RX_R1;
       end
      endcase
     end
    end

    RX_R1: begin
     if (m_axi_rvalid && m_axi_rready) begin
      cur_line[{rx_beat, 6'd0} +: 64] <= m_axi_rdata;
      if (rx_beat == 3'd7) begin
       if (rx_type == CMD_MISS) begin
        m_axi_rready <= 1'b0;
        if (rx_off[5:3] == 3'd7)
         core_rsp_data <= m_axi_rdata >> ({rx_off[2:0], 3'b000});
        else
         core_rsp_data <= r1_shifted[63:0];
        core_rsp_valid <= 1'b1;
        rx_state       <= RX_IDLE;
       end else begin
        rx_head_bytes <= m_axi_rdata >> ({rx_off[2:0], 3'b000});
        rx_beat       <= 3'd0;
        rx_state      <= RX_R2;
       end
      end else begin
       rx_beat <= rx_beat + 3'd1;
      end
     end
    end

    RX_R2: begin
     if (m_axi_rvalid && m_axi_rready) begin
      cur_line[{rx_beat, 6'd0} +: 64] <= m_axi_rdata;
      if (rx_beat == 3'd0) begin
       core_rsp_data  <= (m_axi_rdata << ({rx_hcnt[2:0], 3'b000})) | (rx_head_bytes & rx_head_mask);
       core_rsp_valid <= 1'b1;
      end
      if (rx_beat == 3'd7) begin
       m_axi_rready <= 1'b0;
       rx_state     <= RX_IDLE;
      end else begin
       rx_beat <= rx_beat + 3'd1;
      end
     end
    end

    default: rx_state <= RX_IDLE;
   endcase
  end
 end

 // ---------------- 2-Stage Pipelined Requantizer (INT32 -> Q7.8 INT16) ----------------
 reg                rq1_vld, rq2_vld;
 reg signed [63:0]  rq1_prod;
 reg signed [15:0]  rq2_data;
 reg [15:0]         rq1_row, rq1_col, rq2_row, rq2_col;
 reg                rq1_last, rq2_last;

 wire rq2_ready;
 wire rq2_ce = !rq2_vld || rq2_ready;
 wire rq1_ce = !rq1_vld || rq2_ce;

 wire signed [63:0] rq_round_val = (reg_rq_shift != 6'd0) ? (64'sd1 <<< (reg_rq_shift - 6'd1)) : 64'sd0;
 wire signed [63:0] rq_shifted   = (rq1_prod + rq_round_val) >>> reg_rq_shift;
 wire signed [15:0] rq_sat_val   = (rq_shifted > 64'sd32767)  ? 16'sd32767 :
                                   (rq_shifted < -64'sd32768) ? -16'sd32768 :
                                   rq_shifted[15:0];

 always @(posedge aclk) begin
  if (!aresetn || core_start) begin
   rq1_vld  <= 1'b0;
   rq1_prod <= 64'sd0;
   rq1_row  <= 16'd0;
   rq1_col  <= 16'd0;
   rq1_last <= 1'b0;
   rq2_vld  <= 1'b0;
   rq2_data <= 16'sd0;
   rq2_row  <= 16'd0;
   rq2_col  <= 16'd0;
   rq2_last <= 1'b0;
  end else begin
   if (rq1_ce) begin
    if ((reg_fuse_mode != 2'd0) && core_out_valid) begin
     rq1_vld  <= 1'b1;
     rq1_prod <= $signed(core_out_data) * $signed(reg_rq_mult);
     rq1_row  <= core_out_row;
     rq1_col  <= core_out_col;
     rq1_last <= core_out_last;
    end else begin
     rq1_vld  <= 1'b0;
    end
   end

   if (rq2_ce) begin
    if (rq1_vld) begin
     rq2_vld  <= 1'b1;
     rq2_data <= rq_sat_val;
     rq2_row  <= rq1_row;
     rq2_col  <= rq1_col;
     rq2_last <= rq1_last;
    end else begin
     rq2_vld  <= 1'b0;
    end
   end
  end
 end

 // ---------------- On-Chip Row-Assembly BRAM Buffer (for fuse_mode == 2 Softmax) ----------------
 (* ram_style = "block" *) reg signed [15:0] row_buf [0:RB_SZ-1];
 reg signed [15:0] rb_q;

 localparam [2:0]
  SM_IDLE      = 3'd0,
  SM_COLLECT   = 3'd1,
  SM_KICK      = 3'd2,
  SM_FEED_REQ  = 3'd3,
  SM_FEED_PUSH = 3'd4,
  SM_DRAIN_ROW = 3'd5;

 reg [2:0]          sm_state;
 reg                sm_tile_active;
 reg [15:0]         sm_tile_row_base;
 reg [TM_BITS:0]    sm_rows_seen;
 reg [TM_BITS:0]    sm_cur_row;
 reg [8:0]          sm_feed_col;
 reg [8:0]          sm_out_col;
 reg                sm_is_final_tile;
 reg                sm_sfu_done_seen;
 reg                sm_start_pulse;

 wire [15:0] sm_local_row_full = rq2_row - sm_tile_row_base;
 wire [16:0] sm_next_tile_row  = {1'b0, sm_tile_row_base} + {9'd0, reg_tm};
 wire        sm_next_tile_hit  = sm_tile_active && ({1'b0, rq2_row} >= sm_next_tile_row);
 wire        sm_accept_pix     = (reg_fuse_mode == 2'd2) && (sm_state == SM_COLLECT) && !sm_next_tile_hit;
 wire        rb_we             = sm_accept_pix && rq2_vld;
 wire [TM_BITS+7:0] rb_waddr   = {sm_tile_active ? sm_local_row_full[TM_BITS-1:0] : {TM_BITS{1'b0}}, rq2_col[7:0]};
 wire [TM_BITS+7:0] rb_raddr   = {sm_cur_row[TM_BITS-1:0], sm_feed_col[7:0]};

 always @(posedge aclk) begin
  if (rb_we) row_buf[rb_waddr] <= rq2_data;
  rb_q <= row_buf[rb_raddr];
 end

 // ---------------- Coordinate FIFO for streaming Mode 1 (GEMM -> RQ -> GELU) ----------------
 reg [15:0] cf_row  [0:15];
 reg [15:0] cf_col  [0:15];
 reg        cf_last [0:15];
 reg [3:0]  cf_wp, cf_rp;
 reg [4:0]  cf_cnt;

 // ---------------- Shared Unified SFU Instance ----------------
 wire        sfu_start     = (reg_fuse_mode == 2'd1) ? core_start :
                             (reg_fuse_mode == 2'd2) ? sm_start_pulse : 1'b0;
 wire [1:0]  sfu_mode      = (reg_fuse_mode == 2'd1) ? 2'd0 : 2'd1;
 wire [15:0] sfu_vec_len   = reg_N;
 wire [15:0] sfu_num_rows  = (reg_fuse_mode == 2'd1) ? reg_M : 16'd1;
 wire        sfu_in_ready;
 wire        sfu_in_valid  = (reg_fuse_mode == 2'd1) ? (rq2_vld && (cf_cnt < 5'd16)) :
                             (reg_fuse_mode == 2'd2) ? (sm_state == SM_FEED_PUSH) : 1'b0;
 wire signed [15:0] sfu_in_data = (reg_fuse_mode == 2'd1) ? rq2_data : rb_q;
 wire        sfu_out_valid;
 wire [15:0] sfu_out_data;
 wire        wr_in_ready;
 wire        sfu_out_ready = (reg_fuse_mode == 2'd1) ? wr_in_ready :
                             (reg_fuse_mode == 2'd2) ? ((sm_state == SM_DRAIN_ROW) && wr_in_ready) : 1'b1;
 wire        sfu_busy, sfu_done, sfu_error;
 wire [63:0] sfu_cycles;
 wire [31:0] sfu_elems_done;

 sfu_unified #(.MAX_LEN(MAX_SFU_LEN)) u_sfu (
  .clk(aclk), .rstn(aresetn),
  .start(sfu_start), .mode(sfu_mode), .vec_len(sfu_vec_len), .num_rows(sfu_num_rows),
  .gamma_we(1'b0), .gamma_addr(8'd0), .gamma_wdata(16'sd0),
  .beta_we(1'b0),  .beta_addr(8'd0),  .beta_wdata(16'sd0),
  .in_valid(sfu_in_valid), .in_data(sfu_in_data), .in_ready(sfu_in_ready),
  .out_valid(sfu_out_valid), .out_data(sfu_out_data), .out_ready(sfu_out_ready),
  .busy(sfu_busy), .done(sfu_done), .error(sfu_error),
  .cycles(sfu_cycles), .elems_done(sfu_elems_done)
 );

 wire cf_push = (reg_fuse_mode == 2'd1) && sfu_in_valid && sfu_in_ready;
 wire cf_pop  = (reg_fuse_mode == 2'd1) && sfu_out_valid && sfu_out_ready;
 reg  ge_sfu_done_seen;

 always @(posedge aclk) begin
  if (!aresetn || core_start) begin
   cf_wp            <= 4'd0;
   cf_rp            <= 4'd0;
   cf_cnt           <= 5'd0;
   ge_sfu_done_seen <= 1'b0;
  end else begin
   if (cf_push) begin
    cf_row[cf_wp]  <= rq2_row;
    cf_col[cf_wp]  <= rq2_col;
    cf_last[cf_wp] <= rq2_last;
    cf_wp          <= cf_wp + 4'd1;
   end
   if (cf_pop) cf_rp <= cf_rp + 4'd1;
   case ({cf_push, cf_pop})
    2'b10: cf_cnt <= cf_cnt + 5'd1;
    2'b01: cf_cnt <= cf_cnt - 5'd1;
    default: begin end
   endcase
   if ((reg_fuse_mode == 2'd1) && sfu_done) ge_sfu_done_seen <= 1'b1;
  end
 end

 // Softmax tile-flush FSM
 always @(posedge aclk) begin
  if (!aresetn) begin
   sm_state         <= SM_IDLE;
   sm_tile_active   <= 1'b0;
   sm_tile_row_base <= 16'd0;
   sm_rows_seen     <= {(TM_BITS+1){1'b0}};
   sm_cur_row       <= {(TM_BITS+1){1'b0}};
   sm_feed_col      <= 9'd0;
   sm_out_col       <= 9'd0;
   sm_is_final_tile <= 1'b0;
   sm_sfu_done_seen <= 1'b0;
   sm_start_pulse   <= 1'b0;
  end else begin
   sm_start_pulse <= 1'b0;
   if (core_start) begin
    sm_tile_active   <= 1'b0;
    sm_tile_row_base <= 16'd0;
    sm_rows_seen     <= {(TM_BITS+1){1'b0}};
    sm_cur_row       <= {(TM_BITS+1){1'b0}};
    sm_feed_col      <= 9'd0;
    sm_out_col       <= 9'd0;
    sm_is_final_tile <= 1'b0;
    sm_sfu_done_seen <= 1'b0;
    sm_state         <= (reg_fuse_mode == 2'd2) ? SM_COLLECT : SM_IDLE;
   end else begin
    case (sm_state)
     SM_IDLE: begin end

     SM_COLLECT: begin
      if (rq2_vld) begin
       if (sm_next_tile_hit) begin
        sm_cur_row       <= {(TM_BITS+1){1'b0}};
        sm_is_final_tile <= 1'b0;
        sm_state         <= SM_KICK;
       end else begin
        if (!sm_tile_active) begin
         sm_tile_active   <= 1'b1;
         sm_tile_row_base <= rq2_row;
         sm_rows_seen     <= 1;
        end else if ((sm_local_row_full[TM_BITS:0] + 1) > sm_rows_seen) begin
         sm_rows_seen     <= sm_local_row_full[TM_BITS:0] + 1;
        end
        if (rq2_last) begin
         sm_cur_row       <= {(TM_BITS+1){1'b0}};
         sm_is_final_tile <= 1'b1;
         sm_state         <= SM_KICK;
        end
       end
      end
     end

     SM_KICK: begin
      sm_start_pulse   <= 1'b1;
      sm_feed_col      <= 9'd0;
      sm_out_col       <= 9'd0;
      sm_sfu_done_seen <= 1'b0;
      sm_state         <= SM_FEED_REQ;
     end

     SM_FEED_REQ: begin
      sm_state <= SM_FEED_PUSH;
     end

     SM_FEED_PUSH: begin
      if (sfu_in_ready) begin
       if (sm_feed_col + 9'd1 == reg_N[8:0]) begin
        sm_state <= SM_DRAIN_ROW;
       end else begin
        sm_feed_col <= sm_feed_col + 9'd1;
        sm_state    <= SM_FEED_REQ;
       end
      end
     end

     SM_DRAIN_ROW: begin
      if (sfu_done) sm_sfu_done_seen <= 1'b1;
      if (sfu_out_valid && wr_in_ready) begin
       sm_out_col <= sm_out_col + 9'd1;
      end
      if ((sfu_done || sm_sfu_done_seen) && (sm_out_col == reg_N[8:0] || (sfu_out_valid && wr_in_ready && sm_out_col + 9'd1 == reg_N[8:0]))) begin
       if (sm_cur_row + 1 < sm_rows_seen) begin
        sm_cur_row <= sm_cur_row + 1;
        sm_state   <= SM_KICK;
       end else begin
        sm_tile_active <= 1'b0;
        sm_rows_seen   <= {(TM_BITS+1){1'b0}};
        sm_state       <= sm_is_final_tile ? SM_IDLE : SM_COLLECT;
       end
      end
     end

     default: sm_state <= SM_IDLE;
    endcase
   end
  end
 end

 assign rq2_ready      = (reg_fuse_mode == 2'd1) ? (sfu_in_ready && (cf_cnt < 5'd16)) :
                         (reg_fuse_mode == 2'd2) ? sm_accept_pix : 1'b1;
 assign core_out_ready = (reg_fuse_mode == 2'd0) ? wr_in_ready : rq1_ce;

 // ---------------- Unified Write Stream Mux ----------------
 wire        wr_in_valid = (reg_fuse_mode == 2'd0) ? core_out_valid :
                           (reg_fuse_mode == 2'd1) ? sfu_out_valid :
                           ((sm_state == SM_DRAIN_ROW) && sfu_out_valid);
 wire        wr_in_is16  = (reg_fuse_mode != 2'd0);
 wire [15:0] wr_in_row   = (reg_fuse_mode == 2'd0) ? core_out_row :
                           (reg_fuse_mode == 2'd1) ? cf_row[cf_rp] :
                           (sm_tile_row_base + {{(15-TM_BITS){1'b0}}, sm_cur_row});
 wire [15:0] wr_in_col   = (reg_fuse_mode == 2'd0) ? core_out_col :
                           (reg_fuse_mode == 2'd1) ? cf_col[cf_rp] :
                           {7'd0, sm_out_col};
 wire [31:0] wr_in_data  = (reg_fuse_mode == 2'd0) ? core_out_data : {16'd0, sfu_out_data};
 wire        wr_in_last  = (reg_fuse_mode == 2'd0) ? core_out_last :
                           (reg_fuse_mode == 2'd1) ? cf_last[cf_rp] :
                           (sm_is_final_tile && (sm_cur_row + 1 == sm_rows_seen) && (sm_out_col + 9'd1 == reg_N[8:0]));

 // ---------------- 2-Stage Write-Address Register Pipeline ----------------
 reg        wp1_vld, wp2_vld;
 reg [31:0] wp1_row_n;
 reg [15:0] wp1_col;
 reg [31:0] wp1_data, wp2_data;
 reg        wp1_is16, wp2_is16;
 reg        wp1_last, wp2_last;
 reg [31:0] wp2_byte_addr;

 // ---------------- Decoupled 64B AWLEN=0..7 Write Burst Coalescer + 16 BRESPs ----------------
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

 wire [25:0] cur_tag      = wp2_byte_addr[31:6];
 wire [2:0]  cur_beat     = wp2_byte_addr[5:3];
 wire [63:0] cur_wdata_32 = wp2_byte_addr[2] ? {wp2_data, 32'd0} : {32'd0, wp2_data};
 wire [7:0]  cur_wstrb_32 = wp2_byte_addr[2] ? 8'hF0 : 8'h0F;
 wire [63:0] cur_wdata_16 = ({48'd0, wp2_data[15:0]}) << ({wp2_byte_addr[2:1], 4'b0000});
 wire [7:0]  cur_wstrb_16 = 8'b0000_0011 << ({wp2_byte_addr[2:1], 1'b0});
 wire [63:0] cur_wdata    = wp2_is16 ? cur_wdata_16 : cur_wdata_32;
 wire [7:0]  cur_wstrb    = wp2_is16 ? cur_wstrb_16 : cur_wstrb_32;

 wire [63:0] merge_mask;
 genvar gb;
 generate
  for (gb = 0; gb < 8; gb = gb + 1) begin : gen_merge_mask
   assign merge_mask[8*gb +: 8] = {8{cur_wstrb[gb]}};
  end
 endgenerate

 wire [7:0] st_beat_nz = {
  |st_strb[7], |st_strb[6], |st_strb[5], |st_strb[4],
  |st_strb[3], |st_strb[2], |st_strb[1], |st_strb[0]
 };
 wire st_full = (&st_strb[0]) && (&st_strb[1]) && (&st_strb[2]) && (&st_strb[3]) &&
                (&st_strb[4]) && (&st_strb[5]) && (&st_strb[6]) && (&st_strb[7]);
 wire [2:0] st_first = first_nz(st_beat_nz);
 wire [2:0] st_last  = last_nz(st_beat_nz);

 wire st_same_line      = st_valid && (st_tag == cur_tag);
 wire tx_can_take       = (tx_state == TX_IDLE) && (b_inflight < 5'd16);
 wire can_accept_out    = (!st_valid) || st_same_line || tx_can_take;
 wire wp2_ce            = !wp2_vld || can_accept_out;
 wire wp1_ce            = !wp1_vld || wp2_ce;
 wire [31:0] wp1_elem_idx = wp1_row_n + {16'd0, wp1_col};

 wire wr_pipeline_busy  = wp1_vld || wp2_vld || st_valid || (tx_state != TX_IDLE) || (b_inflight != 5'd0);
 wire flush_idle_ok     = ((reg_fuse_mode == 2'd0) ? core_done_seen : fuse_done_seen) && !wp1_vld && !wp2_vld;

 assign wr_in_ready = wp1_ce;

 always @(posedge aclk) begin
  if (!aresetn || core_start) begin
   wp1_vld       <= 1'b0;
   wp1_row_n     <= 32'd0;
   wp1_col       <= 16'd0;
   wp1_data      <= 32'd0;
   wp1_is16      <= 1'b0;
   wp1_last      <= 1'b0;
   wp2_vld       <= 1'b0;
   wp2_byte_addr <= 32'd0;
   wp2_data      <= 32'd0;
   wp2_is16      <= 1'b0;
   wp2_last      <= 1'b0;
  end else begin
   if (wp1_ce) begin
    if (wr_in_valid) begin
     wp1_vld   <= 1'b1;
     wp1_row_n <= {16'd0, wr_in_row} * {16'd0, reg_N};
     wp1_col   <= wr_in_col;
     wp1_data  <= wr_in_data;
     wp1_is16  <= wr_in_is16;
     wp1_last  <= wr_in_last;
    end else begin
     wp1_vld   <= 1'b0;
    end
   end

   if (wp2_ce) begin
    if (wp1_vld) begin
     wp2_vld       <= 1'b1;
     wp2_byte_addr <= reg_c_base + (wp1_is16 ? {wp1_elem_idx[30:0], 1'b0} : {wp1_elem_idx[29:0], 2'b00});
     wp2_data      <= wp1_data;
     wp2_is16      <= wp1_is16;
     wp2_last      <= wp1_last;
    end else begin
     wp2_vld       <= 1'b0;
    end
   end
  end
 end

 integer bi;
 wire tx_aw_finishing = m_axi_awvalid && m_axi_awready;
 wire tx_w_finishing  = m_axi_wvalid  && m_axi_wready && (tx_idx == tx_last);
 wire tx_done_now     = (tx_state == TX_SEND) &&
                        (tx_aw_done || tx_aw_finishing) &&
                        (tx_w_done  || tx_w_finishing);

 always @(posedge aclk) begin
  if (!aresetn) begin
   st_valid       <= 1'b0;
   st_tag         <= 26'd0;
   tx_state       <= TX_IDLE;
   tx_tag         <= 26'd0;
   tx_first       <= 3'd0;
   tx_last        <= 3'd0;
   tx_idx         <= 3'd0;
   tx_aw_done     <= 1'b0;
   tx_w_done      <= 1'b0;
   b_inflight     <= 5'd0;
   m_axi_awvalid  <= 1'b0;
   m_axi_awaddr   <= 32'd0;
   m_axi_awlen    <= 8'd0;
   m_axi_wvalid   <= 1'b0;
   m_axi_wdata    <= 64'd0;
   m_axi_wstrb    <= 8'd0;
   m_axi_wlast    <= 1'b1;
   fuse_elems_cnt <= 32'd0;
   for (bi = 0; bi < 8; bi = bi + 1) begin
    st_data[bi] <= 64'd0;
    st_strb[bi] <= 8'd0;
    tx_data[bi] <= 64'd0;
    tx_strb[bi] <= 8'd0;
   end
  end else begin
   if (core_start) fuse_elems_cnt <= 32'd0;

   case ({tx_done_now, m_axi_bvalid})
    2'b10: b_inflight <= b_inflight + 5'd1;
    2'b01: b_inflight <= b_inflight - 5'd1;
    default: begin end
   endcase

   case (tx_state)
    TX_IDLE: begin end

    TX_PREP: begin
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

   if (wp2_vld && can_accept_out) begin
    if (wp2_is16) fuse_elems_cnt <= fuse_elems_cnt + 32'd1;
    if (!st_valid) begin
     st_valid <= 1'b1;
     st_tag   <= cur_tag;
     for (bi = 0; bi < 8; bi = bi + 1) begin
      st_data[bi] <= (bi[2:0] == cur_beat) ? cur_wdata : 64'd0;
      st_strb[bi] <= (bi[2:0] == cur_beat) ? cur_wstrb : 8'd0;
     end
    end else if (st_same_line) begin
     st_data[cur_beat] <= (st_data[cur_beat] & ~merge_mask) | (cur_wdata & merge_mask);
     st_strb[cur_beat] <= st_strb[cur_beat] | cur_wstrb;
    end else begin
     // Different 64B line & tx_can_take guaranteed: flush old 64B line to TX, stage new element
     tx_tag   <= st_tag;
     tx_first <= st_first;
     tx_last  <= st_last;
     for (bi = 0; bi < 8; bi = bi + 1) begin
      tx_data[bi] <= st_data[bi];
      tx_strb[bi] <= st_strb[bi];
      st_data[bi] <= (bi[2:0] == cur_beat) ? cur_wdata : 64'd0;
      st_strb[bi] <= (bi[2:0] == cur_beat) ? cur_wstrb : 8'd0;
     end
     tx_state <= TX_PREP;
     st_valid <= 1'b1;
     st_tag   <= cur_tag;
    end
   end else if (st_valid && tx_can_take && (st_full || flush_idle_ok)) begin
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
 reg [6:0]  aw_addr_lat;
 reg [31:0] w_data_lat;

 wire fuse_busy_all = (reg_fuse_mode == 2'd0) ? 1'b0 :
                      (reg_fuse_mode == 2'd1) ? (rq1_vld || rq2_vld || (cf_cnt != 5'd0) || sfu_busy) :
                      (rq1_vld || rq2_vld || (sm_state != SM_IDLE) || sfu_busy);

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

   if ((m_axi_rvalid && m_axi_rready && m_axi_rresp[1]) ||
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
        reg_fuse_mode > 2'd2 ||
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
   if (active_job && core_done_seen) begin
    if (reg_fuse_mode == 2'd0) begin
     fuse_done_seen <= 1'b1;
    end else if (reg_fuse_mode == 2'd1) begin
     if (!rq1_vld && !rq2_vld && (cf_cnt == 5'd0) && !sfu_busy && (sfu_done || ge_sfu_done_seen))
      fuse_done_seen <= 1'b1;
    end else if (reg_fuse_mode == 2'd2) begin
     if (!rq1_vld && !rq2_vld && (sm_state == SM_IDLE) && !sfu_busy)
      fuse_done_seen <= 1'b1;
    end
   end

   if (active_job && core_done_seen && fuse_done_seen && !wr_pipeline_busy && !rd_pipeline_busy) begin
    done_sticky    <= 1'b1;
    active_job     <= 1'b0;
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
    case (aw_addr_lat[6:2])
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
     5'h01: s_axi_rdata <= {29'd0, (param_err || core_error || sfu_error || axi_err_sticky), done_sticky, job_busy};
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
     default: s_axi_rdata <= 32'd0;
    endcase
   end else begin
    s_axi_arready <= 1'b0;
    if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
   end
  end
 end
endmodule
