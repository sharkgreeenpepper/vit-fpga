// Converts a contiguous stream of 1..4 halfwords to aligned beats.
// A partial beat survives row boundaries. Flush only on the tensor tail.
module b6_pack(
 input wire clk, rstn, start, input wire [31:0] base,
 input wire valid, output wire ready, input wire [63:0] data,
 input wire [2:0] count, input wire last,
 output reg send, input wire accept, output reg [31:0] addr,
 output reg [63:0] wdata, output reg [7:0] strb
);
 reg [1:0] used;
 reg [63:0] carry;
 reg [7:0] mask;
 reg [31:0] ptr;
 reg tail;
 wire [3:0] n = used+count;
 wire [15:0] en = ((16'd1<<{count,1'b0})-1'b1)<<{used,1'b0};
 wire [127:0] bits = {64'b0,data}<<{used,4'b0};
 wire [127:0] merged;
 genvar j;
 generate for (j=0;j<16;j=j+1) begin : merge
  if (j<8) assign merged[8*j+:8] = en[j] ? bits[8*j+:8] : carry[8*j+:8];
  else assign merged[8*j+:8] = en[j] ? bits[8*j+:8] : 8'd0;
 end endgenerate
 assign ready = (!send || accept) && !tail;
 always @(posedge clk) begin
  if (!rstn || start) begin
   used <= base[2:1];
   ptr <= {base[31:3],3'b0};
   mask <= 0;
   carry <= 0;
   send <= 0;
   tail <= 0;
  end else if (!send || accept) begin
   send <= 0;
   if (tail) begin
    send <= 1;
    addr <= ptr;
    wdata <= carry;
    strb <= mask;
    tail <= 0;
   end else if (valid) begin
    used <= n[1:0];
    if (n>=4 || last) begin
     addr <= ptr;
     ptr <= ptr+8;
     send <= 1;
     wdata <= merged[63:0];
     strb <= mask | en[7:0];
     carry <= merged[127:64];
     mask <= en[15:8];
     tail <= last && n>4;
    end else begin
     carry <= merged[63:0];
     mask <= mask | en[7:0];
    end
   end
  end
 end
endmodule


module b6_writer(
 input wire aclk, aresetn, wr_abort_now, flush,
 input wire [31:0] addr, input wire [63:0] elem_wdata, input wire [7:0] elem_wstrb,
 input wire core_out_valid, output wire wr_can_pack, wr_busy_all,
 output reg [31:0] m_axi_awaddr, output reg [7:0] m_axi_awlen,
 output reg m_axi_awvalid, input wire m_axi_awready,
 output reg [63:0] m_axi_wdata, output reg [7:0] m_axi_wstrb,
 output reg m_axi_wvalid, m_axi_wlast, input wire m_axi_wready, m_axi_bvalid
);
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


 wire [25:0] wr_tag = addr[31:6];
 wire [2:0] wr_beat = addr[5:3];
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
 assign wr_can_pack  = (!st_valid) || st_same_line || tx_can_take;
 assign wr_busy_all  = st_valid || (tx_state != TX_IDLE) || (b_inflight != 5'd0);

 wire [2:0] st_first = first_nz(st_beat_nz);
 wire [2:0] st_last  = last_nz(st_beat_nz);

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
   end else if (st_valid && tx_can_take && (st_full || flush)) begin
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

endmodule

module b6_reader #(parameter integer MAX_OUTST_RD=8)(
 input wire aclk, aresetn, core_start, abort_job,
 input wire core_req_valid, output wire core_req_ready,
 input wire [31:0] base, core_req_addr, input wire [3:0] core_req_len,
 output reg core_rsp_valid, output reg [63:0] core_rsp_data,
 output wire rd_pipeline_busy,
 output reg [31:0] m_axi_araddr, output reg [7:0] m_axi_arlen,
 output reg m_axi_arvalid, input wire m_axi_arready,
 input wire [63:0] m_axi_rdata, input wire m_axi_rlast, m_axi_rvalid,
 output reg m_axi_rready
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

 wire [31:0] rd_byte_addr = base + core_req_addr;
 wire [25:0] req_tag      = rd_byte_addr[31:6];
 wire [5:0]  req_off      = rd_byte_addr[5:0];
 wire        req_cross    = ({1'b0, req_off} + {3'b0, core_req_len}) > 7'd64;
 wire        req_hit      = last_iss_vld && (last_iss_tag == req_tag);
 wire [3:0]  req_hcnt     = 4'd8 - {1'b0, req_off[2:0]};

 assign core_req_ready = !abort_job && (cmd_cnt < 5'd16) && (ar_cnt <= 5'd14);

 wire        cmd_push     = core_req_valid && core_req_ready;
 wire        cmd_pop      = (rx_state == RX_IDLE) && (cmd_cnt != 5'd0);
 wire [1:0]  ar_push_cnt  = !cmd_push ? 2'd0 :
                            (req_hit && !req_cross) ? 2'd0 :
                            (!req_hit && req_cross) ? 2'd2 : 2'd1;
 wire        ar_launch    = !abort_job && !m_axi_arvalid && (ar_cnt != 5'd0) && (ar_inflight < MAX_OUTST_RD[4:0]);
 wire        ar_hs        = m_axi_arvalid && m_axi_arready;
 wire        r_last_hs    = m_axi_rvalid && m_axi_rready && m_axi_rlast;

 wire [1:0]  head_type    = cmd_type_q[cmd_rp];
 wire [5:0]  head_off     = cmd_off_q[cmd_rp];
 wire [3:0]  head_hcnt    = cmd_hcnt_q[cmd_rp];
 wire [511:0] hit_shifted = cur_line >> ({head_off, 3'b000});
 // A crossing request always starts in beat 7. The logical shift
 // already zero-extends its head, so no dynamic mask/subtract is needed.
 wire [511:0] r1_shifted  = ({m_axi_rdata, cur_line[447:0]}) >> ({rx_off, 3'b000});

 assign rd_pipeline_busy = (cmd_cnt != 5'd0) || (ar_cnt != 5'd0) || (rx_state != RX_IDLE) ||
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
       core_rsp_data  <= (m_axi_rdata << ({rx_hcnt[2:0], 3'b000})) | rx_head_bytes;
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

   // Hold an already offered AR stable. Drain accepted bursts, discard
   // queued misses and responses instead of waiting for the stopped core.
   if (abort_job) begin
    cmd_cnt <= 0;
    ar_cnt <= 0;
    ar_wp <= 0;
    ar_rp <= 0;
    cmd_wp <= 0;
    cmd_rp <= 0;
    rx_state <= RX_IDLE;
    core_rsp_valid <= 0;
    m_axi_rready <= m_axi_arvalid || (ar_inflight!=0 && !(ar_inflight==1 && r_last_hs));
   end
  end
 end
endmodule
