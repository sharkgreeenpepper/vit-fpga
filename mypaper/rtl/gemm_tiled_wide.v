// M3: Wide-Bus, Ping-Pong Double-Buffered, Runtime-Reconfigurable Tiled INT8->INT32 GEMM Core
// - Pure Verilog-2001, synthesizable on XC7Z035
// - Runtime arbitrary M, K, N (1..65535) AND runtime tile sizes cfg_tm, cfg_tk, cfg_tn (<= MAX_*)
// - Pipelined 64-bit (BEAT_BYTES=8) read interface (matches Zynq AXI HP0 width)
// - Ping-pong double buffering overlaps tile load (A+B) with P-way DSP MAC compute & drain
// - Cycle-accurate counters: cycles, load_busy, comp_busy, drain_busy, overlap_cycles, bytes_read
module gemm_tiled_wide #(
 parameter integer MAX_TM     = 32,
 parameter integer MAX_TK     = 32,
 parameter integer MAX_TN     = 32,
 parameter integer P          = 16,
 parameter integer BEAT_BYTES = 8
)(
 input  wire                      clk,
 input  wire                      rstn,
 input  wire                      start,
 input  wire [15:0]               M,
 input  wire [15:0]               K,
 input  wire [15:0]               N,
 input  wire [7:0]                cfg_tm,
 input  wire [7:0]                cfg_tk,
 input  wire [7:0]                cfg_tn,

 // Pipelined wide-beat read interface (0=A, 1=B).
 // Each beat fetches up to BEAT_BYTES contiguous elements along K (for A) or N (for B)
 // starting at element index mem_req_addr, with mem_req_len valid bytes (1..BEAT_BYTES).
 output wire                      mem_req_valid,
 input  wire                      mem_req_ready,
 output wire                      mem_req_sel,
 output wire [31:0]               mem_req_addr,
 output wire [3:0]                mem_req_len,
 input  wire                      mem_rsp_valid,
 input  wire [8*BEAT_BYTES-1:0]   mem_rsp_data,

 // Output stream interface (INT32, valid/ready with backpressure)
 output reg                       out_valid,
 input  wire                      out_ready,
 output reg  signed [31:0]        out_data,
 output reg  [15:0]               out_row,
 output reg  [15:0]               out_col,
 output reg                       out_last,

 // Status & performance counters
 output reg                       busy,
 output reg                       done,
 output reg                       error,
 output reg  [63:0]               cycles,
 output reg  [63:0]               load_busy_cycles,
 output reg  [63:0]               comp_busy_cycles,
 output reg  [63:0]               drain_busy_cycles,
 output reg  [63:0]               overlap_cycles,
 output reg  [63:0]               bytes_read_a,
 output reg  [63:0]               bytes_read_b
);
 localparam integer A_BEATS_ROW = MAX_TK / BEAT_BYTES;          // 4
 localparam integer B_WORDS_ROW = MAX_TN / P;                   // 2
 localparam integer SUB_BEATS   = P / BEAT_BYTES;               // 2 (64-bit beat into 128-bit word)
 localparam integer A_BANK_SZ   = MAX_TM * A_BEATS_ROW;         // 128 words of 64b
 localparam integer B_BANK_SZ   = MAX_TK * B_WORDS_ROW;         // 64 words of 128b
 localparam integer C_SZ        = MAX_TM * B_WORDS_ROW;         // 64 words of 512b

 // Double-buffered on-chip tile storage (bank 0 & bank 1 flattened as [bank*SZ + idx])
 reg [8*BEAT_BYTES-1:0] a_buf [0:2*A_BANK_SZ-1];
 reg [8*P-1:0]          b_buf [0:2*B_BANK_SZ-1];
 reg [32*P-1:0]         c_buf [0:C_SZ-1];

 // Latched runtime config
 reg [15:0] rM, rK, rN;
 reg [15:0] rTM, rTK, rTN;

 // Ping-pong bank metadata (2 banks)
 reg        bank_full      [0:1];
 reg [15:0] bank_m0        [0:1];
 reg [15:0] bank_n0        [0:1];
 reg [15:0] bank_meff      [0:1];
 reg [15:0] bank_keff      [0:1];
 reg [15:0] bank_neff      [0:1];
 reg [15:0] bank_ngeff     [0:1];
 reg        bank_first_k   [0:1];
 reg        bank_last_k    [0:1];
 reg        bank_last_tile [0:1];

 // Helper for effective tile size
 function [15:0] calc_eff;
  input [15:0] total;
  input [15:0] base;
  input [15:0] tsize;
  begin
   if (total - base >= tsize) calc_eff = tsize;
   else calc_eff = total - base;
  end
 endfunction

 // ========================
 // 1. LOAD FSM (Pipelined)
 // ========================
 localparam [1:0]
  L_IDLE  = 2'd0,
  L_WAIT  = 2'd1,
  L_A     = 2'd2,
  L_B     = 2'd3;

 reg [1:0]  ld_state;
 reg        ld_bank;
 reg [15:0] ld_m0, ld_n0, ld_k0;
 reg [15:0] ld_meff, ld_keff, ld_neff;
 reg [15:0] ld_a_beats_row, ld_b_beats_row;

 // Separate request & response counters for pipelined reads
 reg [15:0] req_r, req_b;
 reg [15:0] rsp_r, rsp_b;
 reg        req_phase_done;

 wire ld_active = (ld_state == L_A) || (ld_state == L_B);
 wire [15:0] req_rem_a = ld_keff - (req_b * BEAT_BYTES[15:0]);
 wire [15:0] req_rem_b = ld_neff - (req_b * BEAT_BYTES[15:0]);
 wire [3:0]  req_len_a = (req_rem_a >= BEAT_BYTES[15:0]) ? BEAT_BYTES[3:0] : req_rem_a[3:0];
 wire [3:0]  req_len_b = (req_rem_b >= BEAT_BYTES[15:0]) ? BEAT_BYTES[3:0] : req_rem_b[3:0];

 assign mem_req_valid = busy && ld_active && !req_phase_done;
 assign mem_req_sel   = (ld_state == L_B);
 assign mem_req_addr  = (ld_state == L_A)
                        ? (({16'd0, ld_m0 + req_r} * {16'd0, rK}) + {16'd0, ld_k0} + {16'd0, req_b * BEAT_BYTES[15:0]})
                        : (({16'd0, ld_k0 + req_r} * {16'd0, rN}) + {16'd0, ld_n0} + {16'd0, req_b * BEAT_BYTES[15:0]});
 assign mem_req_len   = (ld_state == L_A) ? req_len_a : req_len_b;

 wire [15:0] rsp_rem_a = ld_keff - (rsp_b * BEAT_BYTES[15:0]);
 wire [15:0] rsp_rem_b = ld_neff - (rsp_b * BEAT_BYTES[15:0]);
 wire [15:0] rsp_bytes_a = (rsp_rem_a >= BEAT_BYTES[15:0]) ? BEAT_BYTES[15:0] : rsp_rem_a;
 wire [15:0] rsp_bytes_b = (rsp_rem_b >= BEAT_BYTES[15:0]) ? BEAT_BYTES[15:0] : rsp_rem_b;

 // ============================
 // 2. COMPUTE + DRAIN FSM
 // ============================
 localparam [2:0]
  C_IDLE  = 3'd0,
  C_WAIT  = 3'd1,
  C_INIT  = 3'd2,
  C_MAC   = 3'd3,
  C_WB    = 3'd4,
  C_DRAIN = 3'd5;

 reg [2:0]  comp_state;
 reg        comp_bank;
 reg [15:0] cm0, cn0, c_meff, c_keff, c_neff, c_ngeff;
 reg        c_first_k, c_last_k, c_last_tile;
 reg [15:0] mi, ng, ki;
 reg [15:0] dr_r, dr_c;

 (* use_dsp = "yes" *) reg signed [31:0] acc_vec [0:P-1];

 wire [8*BEAT_BYTES-1:0] a_word_cur = a_buf[comp_bank * A_BANK_SZ + mi * A_BEATS_ROW + (ki / BEAT_BYTES)];
 wire signed [7:0]       a_cur      = a_word_cur[8*(ki % BEAT_BYTES) +: 8];
 wire [8*P-1:0]          b_word_cur = b_buf[comp_bank * B_BANK_SZ + ki * B_WORDS_ROW + ng];
 wire [32*P-1:0]         c_word_cur = c_buf[mi * B_WORDS_ROW + ng];

 wire comp_active  = (comp_state == C_INIT) || (comp_state == C_MAC) || (comp_state == C_WB);
 wire drain_active = (comp_state == C_DRAIN);

 integer p;

 always @(posedge clk) begin
  if (!rstn) begin
   busy              <= 1'b0;
   done              <= 1'b0;
   error             <= 1'b0;
   out_valid         <= 1'b0;
   out_data          <= 32'sd0;
   out_row           <= 16'd0;
   out_col           <= 16'd0;
   out_last          <= 1'b0;
   rM                <= 16'd0;
   rK                <= 16'd0;
   rN                <= 16'd0;
   rTM               <= MAX_TM[15:0];
   rTK               <= MAX_TK[15:0];
   rTN               <= MAX_TN[15:0];
   bank_full[0]      <= 1'b0;
   bank_full[1]      <= 1'b0;
   ld_state          <= L_IDLE;
   ld_bank           <= 1'b0;
   ld_m0             <= 16'd0;
   ld_n0             <= 16'd0;
   ld_k0             <= 16'd0;
   ld_meff           <= 16'd0;
   ld_keff           <= 16'd0;
   ld_neff           <= 16'd0;
   ld_a_beats_row    <= 16'd0;
   ld_b_beats_row    <= 16'd0;
   req_r             <= 16'd0;
   req_b             <= 16'd0;
   rsp_r             <= 16'd0;
   rsp_b             <= 16'd0;
   req_phase_done    <= 1'b0;
   comp_state        <= C_IDLE;
   comp_bank         <= 1'b0;
   cm0               <= 16'd0;
   cn0               <= 16'd0;
   c_meff            <= 16'd0;
   c_keff            <= 16'd0;
   c_neff            <= 16'd0;
   c_ngeff           <= 16'd0;
   c_first_k         <= 1'b0;
   c_last_k          <= 1'b0;
   c_last_tile       <= 1'b0;
   mi                <= 16'd0;
   ng                <= 16'd0;
   ki                <= 16'd0;
   dr_r              <= 16'd0;
   dr_c              <= 16'd0;
   cycles            <= 64'd0;
   load_busy_cycles  <= 64'd0;
   comp_busy_cycles  <= 64'd0;
   drain_busy_cycles <= 64'd0;
   overlap_cycles    <= 64'd0;
   bytes_read_a      <= 64'd0;
   bytes_read_b      <= 64'd0;
   for (p = 0; p < P; p = p + 1) acc_vec[p] <= 32'sd0;
  end else begin
   done <= 1'b0;

   if (!busy) begin
    out_valid <= 1'b0;
    out_last  <= 1'b0;
    if (start) begin
     error             <= 1'b0;
     cycles            <= 64'd0;
     load_busy_cycles  <= 64'd0;
     comp_busy_cycles  <= 64'd0;
     drain_busy_cycles <= 64'd0;
     overlap_cycles    <= 64'd0;
     bytes_read_a      <= 64'd0;
     bytes_read_b      <= 64'd0;
     bank_full[0]      <= 1'b0;
     bank_full[1]      <= 1'b0;

     if (M == 16'd0 || K == 16'd0 || N == 16'd0 ||
         cfg_tm == 8'd0 || cfg_tk == 8'd0 || cfg_tn == 8'd0 ||
         cfg_tm > MAX_TM[7:0] || cfg_tk > MAX_TK[7:0] || cfg_tn > MAX_TN[7:0]) begin
      error <= 1'b1;
      done  <= 1'b1;
     end else begin
      rM             <= M;
      rK             <= K;
      rN             <= N;
      rTM            <= {8'd0, cfg_tm};
      rTK            <= {8'd0, cfg_tk};
      rTN            <= {8'd0, cfg_tn};
      ld_bank        <= 1'b0;
      comp_bank      <= 1'b0;
      ld_m0          <= 16'd0;
      ld_n0          <= 16'd0;
      ld_k0          <= 16'd0;
      ld_state       <= L_WAIT;
      comp_state     <= C_WAIT;
      busy           <= 1'b1;
     end
    end
   end else begin
    // Performance counters
    cycles <= cycles + 64'd1;
    if (ld_active) load_busy_cycles <= load_busy_cycles + 64'd1;
    if (comp_active) comp_busy_cycles <= comp_busy_cycles + 64'd1;
    if (drain_active) drain_busy_cycles <= drain_busy_cycles + 64'd1;
    if (ld_active && (comp_active || drain_active)) overlap_cycles <= overlap_cycles + 64'd1;

    // ----------------------
    // LOAD FSM
    // ----------------------
    case (ld_state)
     L_WAIT: begin
      if (!bank_full[ld_bank]) begin
       ld_meff        <= calc_eff(rM, ld_m0, rTM);
       ld_keff        <= calc_eff(rK, ld_k0, rTK);
       ld_neff        <= calc_eff(rN, ld_n0, rTN);
       ld_a_beats_row <= (calc_eff(rK, ld_k0, rTK) + BEAT_BYTES[15:0] - 16'd1) / BEAT_BYTES[15:0];
       ld_b_beats_row <= (calc_eff(rN, ld_n0, rTN) + BEAT_BYTES[15:0] - 16'd1) / BEAT_BYTES[15:0];
       req_r          <= 16'd0;
       req_b          <= 16'd0;
       rsp_r          <= 16'd0;
       rsp_b          <= 16'd0;
       req_phase_done <= 1'b0;
       ld_state       <= L_A;
      end
     end

     L_A: begin
      // Request channel (pipelined)
      if (!req_phase_done && mem_req_ready) begin
       if (req_b == ld_a_beats_row - 16'd1) begin
        req_b <= 16'd0;
        if (req_r == ld_meff - 16'd1) begin
         req_phase_done <= 1'b1;
        end else begin
         req_r <= req_r + 16'd1;
        end
       end else begin
        req_b <= req_b + 16'd1;
       end
      end

      // Response channel
      if (mem_rsp_valid) begin
       a_buf[ld_bank * A_BANK_SZ + rsp_r * A_BEATS_ROW + rsp_b] <= mem_rsp_data;
       bytes_read_a <= bytes_read_a + {48'd0, rsp_bytes_a};
       if (rsp_b == ld_a_beats_row - 16'd1) begin
        rsp_b <= 16'd0;
        if (rsp_r == ld_meff - 16'd1) begin
         // A tile done -> start B tile
         req_r          <= 16'd0;
         req_b          <= 16'd0;
         rsp_r          <= 16'd0;
         rsp_b          <= 16'd0;
         req_phase_done <= 1'b0;
         ld_state       <= L_B;
        end else begin
         rsp_r <= rsp_r + 16'd1;
        end
       end else begin
        rsp_b <= rsp_b + 16'd1;
       end
      end
     end

     L_B: begin
      // Request channel (pipelined)
      if (!req_phase_done && mem_req_ready) begin
       if (req_b == ld_b_beats_row - 16'd1) begin
        req_b <= 16'd0;
        if (req_r == ld_keff - 16'd1) begin
         req_phase_done <= 1'b1;
        end else begin
         req_r <= req_r + 16'd1;
        end
       end else begin
        req_b <= req_b + 16'd1;
       end
      end

      // Response channel
      if (mem_rsp_valid) begin
       b_buf[ld_bank * B_BANK_SZ + rsp_r * B_WORDS_ROW + (rsp_b / SUB_BEATS)]
            [(rsp_b % SUB_BEATS) * (8 * BEAT_BYTES) +: (8 * BEAT_BYTES)] <= mem_rsp_data;
       bytes_read_b <= bytes_read_b + {48'd0, rsp_bytes_b};
       if (rsp_b == ld_b_beats_row - 16'd1) begin
        rsp_b <= 16'd0;
        if (rsp_r == ld_keff - 16'd1) begin
         // Commit loaded tile to bank metadata
         bank_full[ld_bank]      <= 1'b1;
         bank_m0[ld_bank]        <= ld_m0;
         bank_n0[ld_bank]        <= ld_n0;
         bank_meff[ld_bank]      <= ld_meff;
         bank_keff[ld_bank]      <= ld_keff;
         bank_neff[ld_bank]      <= ld_neff;
         bank_ngeff[ld_bank]     <= (ld_neff + P[15:0] - 16'd1) / P[15:0];
         bank_first_k[ld_bank]   <= (ld_k0 == 16'd0);
         bank_last_k[ld_bank]    <= (ld_k0 + rTK >= rK);
         bank_last_tile[ld_bank] <= (ld_m0 + rTM >= rM) && (ld_n0 + rTN >= rN) && (ld_k0 + rTK >= rK);

         ld_bank <= ~ld_bank;
         // Advance (ld_k0 -> ld_n0 -> ld_m0)
         if (ld_k0 + rTK < rK) begin
          ld_k0    <= ld_k0 + rTK;
          ld_state <= L_WAIT;
         end else if (ld_n0 + rTN < rN) begin
          ld_k0    <= 16'd0;
          ld_n0    <= ld_n0 + rTN;
          ld_state <= L_WAIT;
         end else if (ld_m0 + rTM < rM) begin
          ld_k0    <= 16'd0;
          ld_n0    <= 16'd0;
          ld_m0    <= ld_m0 + rTM;
          ld_state <= L_WAIT;
         end else begin
          ld_state <= L_IDLE;
         end
        end else begin
         rsp_r <= rsp_r + 16'd1;
        end
       end else begin
        rsp_b <= rsp_b + 16'd1;
       end
      end
     end

     default: begin end
    endcase

    // ----------------------
    // COMPUTE + DRAIN FSM
    // ----------------------
    case (comp_state)
     C_WAIT: begin
      if (bank_full[comp_bank]) begin
       cm0         <= bank_m0[comp_bank];
       cn0         <= bank_n0[comp_bank];
       c_meff      <= bank_meff[comp_bank];
       c_keff      <= bank_keff[comp_bank];
       c_neff      <= bank_neff[comp_bank];
       c_ngeff     <= bank_ngeff[comp_bank];
       c_first_k   <= bank_first_k[comp_bank];
       c_last_k    <= bank_last_k[comp_bank];
       c_last_tile <= bank_last_tile[comp_bank];
       mi          <= 16'd0;
       ng          <= 16'd0;
       ki          <= 16'd0;
       comp_state  <= C_INIT;
      end
     end

     C_INIT: begin
      for (p = 0; p < P; p = p + 1) begin
       if (c_first_k) acc_vec[p] <= 32'sd0;
       else acc_vec[p] <= $signed(c_word_cur[32*p +: 32]);
      end
      ki         <= 16'd0;
      comp_state <= C_MAC;
     end

     C_MAC: begin
      for (p = 0; p < P; p = p + 1) begin
       if (ng * P + p < c_neff) begin
        acc_vec[p] <= acc_vec[p] + ($signed(a_cur) * $signed(b_word_cur[8*p +: 8]));
       end
      end
      if (ki == c_keff - 16'd1) begin
       comp_state <= C_WB;
      end else begin
       ki <= ki + 16'd1;
      end
     end

     C_WB: begin
      for (p = 0; p < P; p = p + 1) begin
       c_buf[mi * B_WORDS_ROW + ng][32*p +: 32] <= acc_vec[p];
      end
      if (ng == c_ngeff - 16'd1) begin
       ng <= 16'd0;
       if (mi == c_meff - 16'd1) begin
        mi <= 16'd0;
        // Release this input bank immediately so Load FSM can reuse it even during drain!
        bank_full[comp_bank] <= 1'b0;
        comp_bank            <= ~comp_bank;
        if (c_last_k) begin
         dr_r       <= 16'd0;
         dr_c       <= 16'd0;
         out_valid  <= 1'b0;
         comp_state <= C_DRAIN;
        end else begin
         comp_state <= C_WAIT;
        end
       end else begin
        mi         <= mi + 16'd1;
        comp_state <= C_INIT;
       end
      end else begin
       ng         <= ng + 16'd1;
       comp_state <= C_INIT;
      end
     end

     C_DRAIN: begin
      if (!out_valid) begin
       out_valid <= 1'b1;
       out_data  <= $signed(c_buf[dr_r * B_WORDS_ROW + (dr_c / P)][32*(dr_c % P) +: 32]);
       out_row   <= cm0 + dr_r;
       out_col   <= cn0 + dr_c;
       out_last  <= c_last_tile && (dr_r == c_meff - 16'd1) && (dr_c == c_neff - 16'd1);
      end else if (out_ready) begin
       if (dr_c == c_neff - 16'd1 && dr_r == c_meff - 16'd1) begin
        out_valid <= 1'b0;
        out_last  <= 1'b0;
        if (c_last_tile) begin
         busy       <= 1'b0;
         done       <= 1'b1;
         comp_state <= C_IDLE;
        end else begin
         comp_state <= C_WAIT;
        end
       end else begin
        // Pipelined 1-element/cycle drain when out_ready stays high!
        if (dr_c == c_neff - 16'd1) begin
         dr_c     <= 16'd0;
         dr_r     <= dr_r + 16'd1;
         out_data <= $signed(c_buf[(dr_r + 16'd1) * B_WORDS_ROW][31:0]);
         out_row  <= cm0 + dr_r + 16'd1;
         out_col  <= cn0;
         out_last <= c_last_tile && (dr_r + 16'd1 == c_meff - 16'd1) && (16'd0 == c_neff - 16'd1);
        end else begin
         dr_c     <= dr_c + 16'd1;
         out_data <= $signed(c_buf[dr_r * B_WORDS_ROW + ((dr_c + 16'd1) / P)][32*((dr_c + 16'd1) % P) +: 32]);
         out_row  <= cm0 + dr_r;
         out_col  <= cn0 + dr_c + 16'd1;
         out_last <= c_last_tile && (dr_r == c_meff - 16'd1) && (dr_c + 16'd1 == c_neff - 16'd1);
        end
       end
      end
     end

     default: begin end
    endcase
   end
  end
 end
endmodule
