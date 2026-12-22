// Phase B2: BRAM36-Mapped, 3-Stage Pipelined (BRAM -> MREG -> PREG) High-Fmax Tiled INT8->INT32 GEMM Core
// - Drop-in interface-compatible upgrade over gemm_tiled_wide.v (pure Verilog-2001, synthesizable on XC7Z035)
// - Replaces LUTRAM async reads with true (* ram_style = "block" *) synchronous Simple Dual-Port BRAM banks:
//     * a_buf: 1 x 64b-wide SDP BRAM bank (depth 2 * A_BANK_SZ)
//     * b_buf: SUB_BEATS x 64b-wide SDP BRAM banks (zero partial-word write slices!)
//     * c_buf: P x 32b-wide SDP BRAM lane banks (zero wide read muxes!)
// - Breaks critical path via BRAM sync out -> FF operand reg (a_s2/b_s2) -> DSP MREG (prod_s3) -> DSP PREG (acc_vec)
// - Eliminates dynamic multipliers/dividers in buffer addressing using running base counters
// - Streams C drain at 1 element/cycle inside each P-wide word from a registered row-word cache
module gemm_tiled_bram #(
 parameter integer MAX_TM     = 64,
 parameter integer MAX_TK     = 32,
 parameter integer MAX_TN     = 64,
 parameter integer P          = 64,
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

 // Pipelined wide-beat read interface (0=A, 1=B)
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
 localparam integer A_BEATS_ROW = MAX_TK / BEAT_BYTES;
 localparam integer B_WORDS_ROW = MAX_TN / P;
 localparam integer SUB_BEATS   = P / BEAT_BYTES;
 localparam integer A_BANK_SZ   = MAX_TM * A_BEATS_ROW;
 localparam integer B_BANK_SZ   = MAX_TK * B_WORDS_ROW;
 localparam integer C_SZ        = MAX_TM * B_WORDS_ROW;

 localparam integer BEAT_BITS   = (BEAT_BYTES > 1) ? $clog2(BEAT_BYTES) : 1;
 localparam integer SUB_BITS    = (SUB_BEATS > 1)  ? $clog2(SUB_BEATS)  : 1;
 localparam integer P_BITS      = (P > 1)          ? $clog2(P)          : 1;
 localparam integer A_ADDR_W    = (2*A_BANK_SZ > 1) ? $clog2(2*A_BANK_SZ) : 1;
 localparam integer B_ADDR_W    = (2*B_BANK_SZ > 1) ? $clog2(2*B_BANK_SZ) : 1;
 localparam integer C_ADDR_W    = (C_SZ > 1)        ? $clog2(C_SZ)        : 1;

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
 // Latched runtime config
 // ========================
 reg [15:0] rM, rK, rN;
 reg [15:0] rTM, rTK, rTN;

 // Ping-pong bank metadata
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

 // ========================
 // 1. LOAD FSM (Pipelined)
 // ========================
 localparam [1:0]
  L_IDLE = 2'd0,
  L_WAIT = 2'd1,
  L_A    = 2'd2,
  L_B    = 2'd3;

 reg [1:0]  ld_state;
 reg        ld_bank;
 reg [15:0] ld_m0, ld_n0, ld_k0;
 reg [15:0] ld_meff, ld_keff, ld_neff;
 reg [15:0] ld_a_beats_row, ld_b_beats_row;

 reg [15:0] req_r, req_b;
 reg [15:0] rsp_r, rsp_b;
 reg [15:0] rsp_b_word;
 reg [15:0] rsp_b_sub;
 reg        req_phase_done;

 // Running address counters (eliminates multipliers in BRAM/MEM address paths)
 reg [31:0] req_a_row_addr, req_b_row_addr;
 reg [A_ADDR_W-1:0] ld_a_row_base;
 reg [B_ADDR_W-1:0] ld_b_row_base;

 wire ld_active = (ld_state == L_A) || (ld_state == L_B);
 wire [15:0] req_rem_a = ld_keff - (req_b << BEAT_BITS);
 wire [15:0] req_rem_b = ld_neff - (req_b << BEAT_BITS);
 wire [3:0]  req_len_a = (req_rem_a >= BEAT_BYTES[15:0]) ? BEAT_BYTES[3:0] : req_rem_a[3:0];
 wire [3:0]  req_len_b = (req_rem_b >= BEAT_BYTES[15:0]) ? BEAT_BYTES[3:0] : req_rem_b[3:0];

 assign mem_req_valid = busy && ld_active && !req_phase_done;
 assign mem_req_sel   = (ld_state == L_B);
 assign mem_req_addr  = (ld_state == L_A)
                        ? (req_a_row_addr + {16'd0, req_b << BEAT_BITS})
                        : (req_b_row_addr + {16'd0, req_b << BEAT_BITS});
 assign mem_req_len   = (ld_state == L_A) ? req_len_a : req_len_b;

 wire [15:0] rsp_rem_a   = ld_keff - (rsp_b << BEAT_BITS);
 wire [15:0] rsp_rem_b   = ld_neff - (rsp_b << BEAT_BITS);
 wire [15:0] rsp_bytes_a = (rsp_rem_a >= BEAT_BYTES[15:0]) ? BEAT_BYTES[15:0] : rsp_rem_a;
 wire [15:0] rsp_bytes_b = (rsp_rem_b >= BEAT_BYTES[15:0]) ? BEAT_BYTES[15:0] : rsp_rem_b;

 // 17-bit tile advance & boundary checks (prevents 16-bit wraparound e.g. 65504 + 32 -> 0)
 wire [16:0] ld_k_next    = {1'b0, ld_k0} + {1'b0, rTK};
 wire [16:0] ld_n_next    = {1'b0, ld_n0} + {1'b0, rTN};
 wire [16:0] ld_m_next    = {1'b0, ld_m0} + {1'b0, rTM};
 wire        ld_is_last_k = (ld_k_next >= {1'b0, rK});
 wire        ld_is_last_n = (ld_n_next >= {1'b0, rN});
 wire        ld_is_last_m = (ld_m_next >= {1'b0, rM});

 // ============================
 // 2. COMPUTE + DRAIN FSM
 // ============================
 localparam [2:0]
  C_IDLE      = 3'd0,
  C_WAIT      = 3'd1,
  C_INIT_REQ  = 3'd2,
  C_INIT_LOAD = 3'd3,
  C_MAC       = 3'd4,
  C_WB        = 3'd5,
  C_DRAIN_REQ = 3'd6,
  C_DRAIN     = 3'd7;

 reg [2:0]  comp_state;
 reg        comp_bank;
 reg [15:0] cm0, cn0, c_meff, c_keff, c_neff, c_ngeff;
 reg        c_first_k, c_last_k, c_last_tile;
 reg [15:0] mi, ng, ki;
 reg [15:0] dr_r, dr_c, dr_ng, dr_lane;
 reg [15:0] dr_word_base;
 reg        dr_word_ready;
 reg [31:0] dr_word_cache [0:P-1];

 reg [A_ADDR_W-1:0] c_a_bank_base, c_a_row_base;
 reg [B_ADDR_W-1:0] c_b_bank_base;
 reg [C_ADDR_W-1:0] c_c_row_base;

 // ==========================================
 // 3. BRAM36-INFERRED SIMPLE DUAL-PORT BANKS
 // ==========================================
 // A Buffer: 1 x (8*BEAT_BYTES)-bit wide SDP BRAM
 (* ram_style = "block" *) reg [8*BEAT_BYTES-1:0] a_buf [0:2*A_BANK_SZ-1];
 reg [8*BEAT_BYTES-1:0] a_bram_q;
 wire a_we = busy && (ld_state == L_A) && mem_rsp_valid;
 wire [A_ADDR_W-1:0] a_waddr = ld_a_row_base + rsp_b[A_ADDR_W-1:0];
 wire [A_ADDR_W-1:0] a_raddr = c_a_row_base + (ki[A_ADDR_W-1:0] >> BEAT_BITS);

 always @(posedge clk) begin
  if (a_we) a_buf[a_waddr] <= mem_rsp_data;
  a_bram_q <= a_buf[a_raddr];
 end

 // B Buffer: SUB_BEATS independent (8*BEAT_BYTES)-bit SDP BRAM banks
 wire [B_ADDR_W-1:0] b_waddr = ld_b_row_base + rsp_b_word[B_ADDR_W-1:0];
 wire [B_ADDR_W-1:0] b_raddr = c_b_bank_base + (ki[B_ADDR_W-1:0] * B_WORDS_ROW[B_ADDR_W-1:0]) + ng[B_ADDR_W-1:0];
 wire [8*P-1:0] b_bram_q_flat;

 genvar gsb;
 generate
  for (gsb = 0; gsb < SUB_BEATS; gsb = gsb + 1) begin : gen_b_bank
   (* ram_style = "block" *) reg [8*BEAT_BYTES-1:0] b_ram [0:2*B_BANK_SZ-1];
   reg [8*BEAT_BYTES-1:0] b_ram_q;
   wire b_we_sb = busy && (ld_state == L_B) && mem_rsp_valid && (rsp_b_sub == gsb[15:0]);
   always @(posedge clk) begin
    if (b_we_sb) b_ram[b_waddr] <= mem_rsp_data;
    b_ram_q <= b_ram[b_raddr];
   end
   assign b_bram_q_flat[gsb*(8*BEAT_BYTES) +: (8*BEAT_BYTES)] = b_ram_q;
  end
 endgenerate

 // C Buffer: P independent 32-bit SDP BRAM lane banks
 wire c_we = busy && (comp_state == C_WB);
 wire [C_ADDR_W-1:0] c_waddr = c_c_row_base + ng[C_ADDR_W-1:0];
 wire [C_ADDR_W-1:0] c_raddr = (comp_state == C_DRAIN_REQ)
                               ? (dr_word_base[C_ADDR_W-1:0] + dr_ng[C_ADDR_W-1:0])
                               : (c_c_row_base + ng[C_ADDR_W-1:0]);
 wire [32*P-1:0] c_bram_q_flat;

 // Registered DSP48E1 MAC pipeline signals
 reg                     s1_vld, s2_vld, s3_vld;
 reg [BEAT_BITS-1:0]     s1_asel;
 reg [15:0]              s1_ng, s2_ng, s3_ng;
 reg signed [7:0]        a_s2;
 reg [8*P-1:0]           b_s2;
 (* use_reg = "true" *) reg signed [15:0] prod_s3 [0:P-1];
 (* use_dsp = "yes" *)  reg signed [31:0] acc_vec [0:P-1];

 genvar gp;
 generate
  for (gp = 0; gp < P; gp = gp + 1) begin : gen_c_lane
   (* ram_style = "block" *) reg [31:0] c_ram [0:C_SZ-1];
   reg [31:0] c_ram_q;
   always @(posedge clk) begin
    if (c_we) c_ram[c_waddr] <= acc_vec[gp];
    c_ram_q <= c_ram[c_raddr];
   end
   assign c_bram_q_flat[gp*32 +: 32] = c_ram_q;
  end
 endgenerate

 wire comp_active  = (comp_state == C_INIT_REQ) || (comp_state == C_INIT_LOAD) ||
                     (comp_state == C_MAC) || (comp_state == C_WB);
 wire drain_active = (comp_state == C_DRAIN_REQ) || (comp_state == C_DRAIN);

 integer p;
 reg [15:0] next_dr_c, next_dr_r;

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
   rsp_b_word        <= 16'd0;
   rsp_b_sub         <= 16'd0;
   req_phase_done    <= 1'b0;
   req_a_row_addr    <= 32'd0;
   req_b_row_addr    <= 32'd0;
   ld_a_row_base     <= {A_ADDR_W{1'b0}};
   ld_b_row_base     <= {B_ADDR_W{1'b0}};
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
   dr_ng             <= 16'd0;
   dr_lane           <= 16'd0;
   dr_word_base      <= 16'd0;
   dr_word_ready     <= 1'b0;
   c_a_bank_base     <= {A_ADDR_W{1'b0}};
   c_a_row_base      <= {A_ADDR_W{1'b0}};
   c_b_bank_base     <= {B_ADDR_W{1'b0}};
   c_c_row_base      <= {C_ADDR_W{1'b0}};
   s1_vld            <= 1'b0;
   s2_vld            <= 1'b0;
   s3_vld            <= 1'b0;
   s1_asel           <= {BEAT_BITS{1'b0}};
   s1_ng             <= 16'd0;
   s2_ng             <= 16'd0;
   s3_ng             <= 16'd0;
   a_s2              <= 8'sd0;
   b_s2              <= {(8*P){1'b0}};
   cycles            <= 64'd0;
   load_busy_cycles  <= 64'd0;
   comp_busy_cycles  <= 64'd0;
   drain_busy_cycles <= 64'd0;
   overlap_cycles    <= 64'd0;
   bytes_read_a      <= 64'd0;
   bytes_read_b      <= 64'd0;
   for (p = 0; p < P; p = p + 1) begin
    prod_s3[p]       <= 16'sd0;
    acc_vec[p]       <= 32'sd0;
    dr_word_cache[p] <= 32'd0;
   end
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
      rM         <= M;
      rK         <= K;
      rN         <= N;
      rTM        <= {8'd0, cfg_tm};
      rTK        <= {8'd0, cfg_tk};
      rTN        <= {8'd0, cfg_tn};
      ld_bank    <= 1'b0;
      comp_bank  <= 1'b0;
      ld_m0      <= 16'd0;
      ld_n0      <= 16'd0;
      ld_k0      <= 16'd0;
      ld_state   <= L_WAIT;
      comp_state <= C_WAIT;
      busy       <= 1'b1;
     end
    end
   end else begin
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
       ld_a_beats_row <= (calc_eff(rK, ld_k0, rTK) + BEAT_BYTES[15:0] - 16'd1) >> BEAT_BITS;
       ld_b_beats_row <= (calc_eff(rN, ld_n0, rTN) + BEAT_BYTES[15:0] - 16'd1) >> BEAT_BITS;
       req_r          <= 16'd0;
       req_b          <= 16'd0;
       rsp_r          <= 16'd0;
       rsp_b          <= 16'd0;
       rsp_b_word     <= 16'd0;
       rsp_b_sub      <= 16'd0;
       req_phase_done <= 1'b0;
       req_a_row_addr <= ({16'd0, ld_m0} * {16'd0, rK}) + {16'd0, ld_k0};
       req_b_row_addr <= ({16'd0, ld_k0} * {16'd0, rN}) + {16'd0, ld_n0};
       ld_a_row_base  <= ld_bank ? A_BANK_SZ[A_ADDR_W-1:0] : {A_ADDR_W{1'b0}};
       ld_b_row_base  <= ld_bank ? B_BANK_SZ[B_ADDR_W-1:0] : {B_ADDR_W{1'b0}};
       ld_state       <= L_A;
      end
     end

     L_A: begin
      if (!req_phase_done && mem_req_ready) begin
       if (req_b == ld_a_beats_row - 16'd1) begin
        req_b <= 16'd0;
        if (req_r == ld_meff - 16'd1) begin
         req_phase_done <= 1'b1;
        end else begin
         req_r          <= req_r + 16'd1;
         req_a_row_addr <= req_a_row_addr + {16'd0, rK};
        end
       end else begin
        req_b <= req_b + 16'd1;
       end
      end

      if (mem_rsp_valid) begin
       bytes_read_a <= bytes_read_a + {48'd0, rsp_bytes_a};
       if (rsp_b == ld_a_beats_row - 16'd1) begin
        rsp_b <= 16'd0;
        if (rsp_r == ld_meff - 16'd1) begin
         req_r          <= 16'd0;
         req_b          <= 16'd0;
         rsp_r          <= 16'd0;
         rsp_b          <= 16'd0;
         rsp_b_word     <= 16'd0;
         rsp_b_sub      <= 16'd0;
         req_phase_done <= 1'b0;
         ld_state       <= L_B;
        end else begin
         rsp_r         <= rsp_r + 16'd1;
         ld_a_row_base <= ld_a_row_base + A_BEATS_ROW[A_ADDR_W-1:0];
        end
       end else begin
        rsp_b <= rsp_b + 16'd1;
       end
      end
     end

     L_B: begin
      if (!req_phase_done && mem_req_ready) begin
       if (req_b == ld_b_beats_row - 16'd1) begin
        req_b <= 16'd0;
        if (req_r == ld_keff - 16'd1) begin
         req_phase_done <= 1'b1;
        end else begin
         req_r          <= req_r + 16'd1;
         req_b_row_addr <= req_b_row_addr + {16'd0, rN};
        end
       end else begin
        req_b <= req_b + 16'd1;
       end
      end

      if (mem_rsp_valid) begin
       bytes_read_b <= bytes_read_b + {48'd0, rsp_bytes_b};
       if (rsp_b == ld_b_beats_row - 16'd1) begin
        rsp_b      <= 16'd0;
        rsp_b_word <= 16'd0;
        rsp_b_sub  <= 16'd0;
        if (rsp_r == ld_keff - 16'd1) begin
         bank_full[ld_bank]      <= 1'b1;
         bank_m0[ld_bank]        <= ld_m0;
         bank_n0[ld_bank]        <= ld_n0;
         bank_meff[ld_bank]      <= ld_meff;
         bank_keff[ld_bank]      <= ld_keff;
         bank_neff[ld_bank]      <= ld_neff;
         bank_ngeff[ld_bank]     <= (ld_neff + P[15:0] - 16'd1) >> P_BITS;
         bank_first_k[ld_bank]   <= (ld_k0 == 16'd0);
         bank_last_k[ld_bank]    <= ld_is_last_k;
         bank_last_tile[ld_bank] <= ld_is_last_m && ld_is_last_n && ld_is_last_k;

         ld_bank <= ~ld_bank;
         if (!ld_is_last_k) begin
          ld_k0    <= ld_k_next[15:0];
          ld_state <= L_WAIT;
         end else if (!ld_is_last_n) begin
          ld_k0    <= 16'd0;
          ld_n0    <= ld_n_next[15:0];
          ld_state <= L_WAIT;
         end else if (!ld_is_last_m) begin
          ld_k0    <= 16'd0;
          ld_n0    <= 16'd0;
          ld_m0    <= ld_m_next[15:0];
          ld_state <= L_WAIT;
         end else begin
          ld_state <= L_IDLE;
         end
        end else begin
         rsp_r         <= rsp_r + 16'd1;
         ld_b_row_base <= ld_b_row_base + B_WORDS_ROW[B_ADDR_W-1:0];
        end
       end else begin
        rsp_b <= rsp_b + 16'd1;
        if (rsp_b_sub == SUB_BEATS[15:0] - 16'd1) begin
         rsp_b_sub  <= 16'd0;
         rsp_b_word <= rsp_b_word + 16'd1;
        end else begin
         rsp_b_sub <= rsp_b_sub + 16'd1;
        end
       end
      end
     end

     default: begin end
    endcase

    // ----------------------------------------
    // COMPUTE (3-stage registered MAC) + DRAIN
    // ----------------------------------------
    // Registered pipeline stage 1 -> stage 2 -> stage 3 (active during C_MAC)
    if (comp_state == C_MAC) begin
     // Stage 0 -> Stage 1 (a_bram_q / b_bram_q_flat registered by BRAMs)
     if (ki < c_keff) begin
      s1_vld  <= 1'b1;
      s1_asel <= ki[BEAT_BITS-1:0];
      s1_ng   <= ng;
      ki      <= ki + 16'd1;
     end else begin
      s1_vld <= 1'b0;
     end

     // Stage 1 -> Stage 2 (operand FF slice to break BRAM clk-to-Q + mux before DSP MREG)
     s2_vld <= s1_vld;
     s2_ng  <= s1_ng;
     if (s1_vld) begin
      a_s2 <= $signed(a_bram_q[8*s1_asel +: 8]);
      b_s2 <= b_bram_q_flat;
     end

     // Stage 2 -> Stage 3 (DSP48E1 MREG multiply)
     s3_vld <= s2_vld;
     s3_ng  <= s2_ng;
     if (s2_vld) begin
      for (p = 0; p < P; p = p + 1) begin
       prod_s3[p] <= $signed(a_s2) * $signed(b_s2[8*p +: 8]);
      end
     end

     // Stage 3 -> Accumulate (DSP48E1 PREG)
     if (s3_vld) begin
      for (p = 0; p < P; p = p + 1) begin
       if ((s3_ng << P_BITS) + p[15:0] < c_neff) begin
        acc_vec[p] <= acc_vec[p] + {{16{prod_s3[p][15]}}, prod_s3[p]};
       end
      end
     end
    end else begin
     s1_vld <= 1'b0;
     s2_vld <= 1'b0;
     s3_vld <= 1'b0;
    end

    case (comp_state)
     C_WAIT: begin
      if (bank_full[comp_bank]) begin
       cm0           <= bank_m0[comp_bank];
       cn0           <= bank_n0[comp_bank];
       c_meff        <= bank_meff[comp_bank];
       c_keff        <= bank_keff[comp_bank];
       c_neff        <= bank_neff[comp_bank];
       c_ngeff       <= bank_ngeff[comp_bank];
       c_first_k     <= bank_first_k[comp_bank];
       c_last_k      <= bank_last_k[comp_bank];
       c_last_tile   <= bank_last_tile[comp_bank];
       c_a_bank_base <= comp_bank ? A_BANK_SZ[A_ADDR_W-1:0] : {A_ADDR_W{1'b0}};
       c_a_row_base  <= comp_bank ? A_BANK_SZ[A_ADDR_W-1:0] : {A_ADDR_W{1'b0}};
       c_b_bank_base <= comp_bank ? B_BANK_SZ[B_ADDR_W-1:0] : {B_ADDR_W{1'b0}};
       c_c_row_base  <= {C_ADDR_W{1'b0}};
       mi            <= 16'd0;
       ng            <= 16'd0;
       ki            <= 16'd0;
       comp_state    <= C_INIT_REQ;
      end
     end

     C_INIT_REQ: begin
      // Synchronous BRAM read for c_buf[c_c_row_base + ng] was issued this cycle
      comp_state <= C_INIT_LOAD;
     end

     C_INIT_LOAD: begin
      for (p = 0; p < P; p = p + 1) begin
       if (c_first_k) acc_vec[p] <= 32'sd0;
       else acc_vec[p] <= $signed(c_bram_q_flat[32*p +: 32]);
      end
      ki         <= 16'd0;
      comp_state <= C_MAC;
     end

     C_MAC: begin
      // Wait for all c_keff beats to drain through s1 -> s2 -> s3 -> acc_vec
      if ((ki == c_keff) && !s1_vld && !s2_vld && !s3_vld) begin
       comp_state <= C_WB;
      end
     end

     C_WB: begin
      // Full-word write to all P 32-bit c_lane BRAM banks happens on this clock edge
      if (ng == c_ngeff - 16'd1) begin
       ng <= 16'd0;
       if (mi == c_meff - 16'd1) begin
        mi <= 16'd0;
        bank_full[comp_bank] <= 1'b0;
        comp_bank            <= ~comp_bank;
        if (c_last_k) begin
         dr_r          <= 16'd0;
         dr_c          <= 16'd0;
         dr_ng         <= 16'd0;
         dr_lane       <= 16'd0;
         dr_word_base  <= 16'd0;
         dr_word_ready <= 1'b0;
         out_valid     <= 1'b0;
         comp_state    <= C_DRAIN_REQ;
        end else begin
         comp_state <= C_WAIT;
        end
       end else begin
        mi           <= mi + 16'd1;
        c_a_row_base <= c_a_row_base + A_BEATS_ROW[A_ADDR_W-1:0];
        c_c_row_base <= c_c_row_base + B_WORDS_ROW[C_ADDR_W-1:0];
        comp_state   <= C_INIT_REQ;
       end
      end else begin
       ng         <= ng + 16'd1;
       comp_state <= C_INIT_REQ;
      end
     end

     C_DRAIN_REQ: begin
      // 1-cycle synchronous BRAM read into local P-word output cache (enables 1 elem/cyc drain)
      if (!dr_word_ready) begin
       dr_word_ready <= 1'b1;
      end else begin
       for (p = 0; p < P; p = p + 1) begin
        dr_word_cache[p] <= c_bram_q_flat[32*p +: 32];
       end
       dr_word_ready <= 1'b0;
       out_valid     <= 1'b1;
       out_data      <= $signed(c_bram_q_flat[31:0]);
       out_row       <= cm0 + dr_r;
       out_col       <= cn0 + dr_c;
       out_last      <= c_last_tile && (dr_r == c_meff - 16'd1) && (dr_c == c_neff - 16'd1);
       comp_state    <= C_DRAIN;
      end
     end

     C_DRAIN: begin
      if (out_ready) begin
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
       end else if (dr_c == c_neff - 16'd1) begin
        // Advance to next row (new BRAM word)
        dr_c          <= 16'd0;
        dr_r          <= dr_r + 16'd1;
        dr_ng         <= 16'd0;
        dr_lane       <= 16'd0;
        dr_word_base  <= dr_word_base + B_WORDS_ROW[15:0];
        dr_word_ready <= 1'b0;
        out_valid     <= 1'b0;
        comp_state    <= C_DRAIN_REQ;
       end else if (dr_lane == P[15:0] - 16'd1) begin
        // Advance to next P-wide word in same row
        dr_c          <= dr_c + 16'd1;
        dr_ng         <= dr_ng + 16'd1;
        dr_lane       <= 16'd0;
        dr_word_ready <= 1'b0;
        out_valid     <= 1'b0;
        comp_state    <= C_DRAIN_REQ;
       end else begin
        // Stream from cached P-wide word at 1 element/cycle!
        next_dr_c = dr_c + 16'd1;
        next_dr_r = dr_r;
        dr_c     <= next_dr_c;
        dr_lane  <= dr_lane + 16'd1;
        out_data <= $signed(dr_word_cache[dr_lane + 16'd1]);
        out_row  <= cm0 + next_dr_r;
        out_col  <= cn0 + next_dr_c;
        out_last <= c_last_tile && (next_dr_r == c_meff - 16'd1) && (next_dr_c == c_neff - 16'd1);
       end
      end
     end

     default: begin end
    endcase
   end
  end
 end
endmodule
