// Output-Stationary Tiled INT8->INT32 GEMM Core (RTL)
// Supports arbitrary runtime dimensions M, K, N (1..65535), non-multiple tail tiles
// with zero out-of-bounds memory reads, cross-K partial-sum accumulation,
// synchronous valid/ready memory read interface (BRAM/DMA adaptable), and P parallel DSP MACs.
module gemm_tiled_core #(
 parameter integer TM = 16,
 parameter integer TK = 16,
 parameter integer TN = 16,
 parameter integer P  = 8
)(
 input  wire               clk,
 input  wire               rstn,
 input  wire               start,
 input  wire [15:0]        M,
 input  wire [15:0]        K,
 input  wire [15:0]        N,

 // Synchronous valid/ready external operand read interface (0=A, 1=B)
 output reg                mem_req_valid,
 input  wire               mem_req_ready,
 output reg                mem_req_sel,
 output reg  [31:0]        mem_req_addr,
 input  wire               mem_rsp_valid,
 input  wire signed [7:0]  mem_rsp_data,

 // Output stream interface (INT32, row-major within each output tile)
 output reg                out_valid,
 input  wire               out_ready,
 output reg  signed [31:0] out_data,
 output reg  [15:0]        out_row,
 output reg  [15:0]        out_col,
 output reg                out_last,

 // Status & cycle-accurate performance counters
 output reg                busy,
 output reg                done,
 output reg                error,
 output reg  [63:0]        cycles,
 output reg  [63:0]        load_a_cycles,
 output reg  [63:0]        load_b_cycles,
 output reg  [63:0]        compute_cycles,
 output reg  [63:0]        drain_cycles,
 output reg  [63:0]        bytes_read_a,
 output reg  [63:0]        bytes_read_b
);
 localparam integer NG_MAX = TN / P;

 localparam [2:0]
  S_IDLE      = 3'd0,
  S_LOAD_A    = 3'd1,
  S_LOAD_B    = 3'd2,
  S_COMP_INIT = 3'd3,
  S_COMP_MAC  = 3'd4,
  S_COMP_WB   = 3'd5,
  S_DRAIN     = 3'd6;

 reg [2:0] state;

 // Latched matrix dimensions
 reg [15:0] cfg_M, cfg_K, cfg_N;

 // Outer tile base coordinates & effective tile dimensions
 reg [15:0] m0, n0, k0;
 reg [15:0] m_eff, n_eff, k_eff;
 reg [15:0] ng_eff;

 // Local tile indices
 reg [15:0] ld_r, ld_c;
 reg        req_sent;
 reg [15:0] mi, ng, ki;
 reg [15:0] dr_r, dr_c;

 // On-chip tile buffers (Verilog-2001 1D wide-word arrays for clean RAM inference):
 // a_buf: TM x TK INT8
 // b_buf: TK x NG_MAX words of (8*P) bits (parallel read of P weights per cycle)
 // c_buf: TM x NG_MAX words of (32*P) bits (parallel read/write of P INT32 accumulators)
 reg signed [7:0]  a_buf [0:TM*TK-1];
 reg [8*P-1:0]     b_buf [0:TK*NG_MAX-1];
 reg [32*P-1:0]    c_buf [0:TM*NG_MAX-1];

 // Parallel DSP MAC accumulators
 (* use_dsp = "yes" *) reg signed [31:0] acc_vec [0:P-1];
 wire signed [7:0]  a_cur = a_buf[mi * TK + ki];
 wire [8*P-1:0]     b_word_cur = b_buf[ki * NG_MAX + ng];
 wire [32*P-1:0]    c_word_cur = c_buf[mi * NG_MAX + ng];

 integer p;

 // Helper functions for effective tile sizes
 function [15:0] calc_eff;
  input [15:0] total;
  input [15:0] base;
  input [15:0] tsize;
  begin
   if (total - base >= tsize) calc_eff = tsize;
   else calc_eff = total - base;
  end
 endfunction

 wire [15:0] next_m_eff_init = calc_eff(M, 16'd0, TM[15:0]);
 wire [15:0] next_n_eff_init = calc_eff(N, 16'd0, TN[15:0]);
 wire [15:0] next_k_eff_init = calc_eff(K, 16'd0, TK[15:0]);

 always @(posedge clk) begin
  if (!rstn) begin
   state          <= S_IDLE;
   busy           <= 1'b0;
   done           <= 1'b0;
   error          <= 1'b0;
   mem_req_valid  <= 1'b0;
   mem_req_sel    <= 1'b0;
   mem_req_addr   <= 32'd0;
   out_valid      <= 1'b0;
   out_data       <= 32'sd0;
   out_row        <= 16'd0;
   out_col        <= 16'd0;
   out_last       <= 1'b0;
   cfg_M          <= 16'd0;
   cfg_K          <= 16'd0;
   cfg_N          <= 16'd0;
   m0             <= 16'd0;
   n0             <= 16'd0;
   k0             <= 16'd0;
   m_eff          <= 16'd0;
   n_eff          <= 16'd0;
   k_eff          <= 16'd0;
   ng_eff         <= 16'd0;
   ld_r           <= 16'd0;
   ld_c           <= 16'd0;
   req_sent       <= 1'b0;
   mi             <= 16'd0;
   ng             <= 16'd0;
   ki             <= 16'd0;
   dr_r           <= 16'd0;
   dr_c           <= 16'd0;
   cycles         <= 64'd0;
   load_a_cycles  <= 64'd0;
   load_b_cycles  <= 64'd0;
   compute_cycles <= 64'd0;
   drain_cycles   <= 64'd0;
   bytes_read_a   <= 64'd0;
   bytes_read_b   <= 64'd0;
   for (p = 0; p < P; p = p + 1) acc_vec[p] <= 32'sd0;
  end else begin
   done <= 1'b0;

   if (busy) begin
    cycles <= cycles + 64'd1;
   end

   case (state)
    S_IDLE: begin
     mem_req_valid <= 1'b0;
     out_valid     <= 1'b0;
     out_last      <= 1'b0;
     if (start) begin
      error          <= 1'b0;
      cycles         <= 64'd0;
      load_a_cycles  <= 64'd0;
      load_b_cycles  <= 64'd0;
      compute_cycles <= 64'd0;
      drain_cycles   <= 64'd0;
      bytes_read_a   <= 64'd0;
      bytes_read_b   <= 64'd0;
      if (M == 16'd0 || K == 16'd0 || N == 16'd0) begin
       error <= 1'b1;
       done  <= 1'b1;
      end else begin
       cfg_M  <= M;
       cfg_K  <= K;
       cfg_N  <= N;
       m0     <= 16'd0;
       n0     <= 16'd0;
       k0     <= 16'd0;
       m_eff  <= next_m_eff_init;
       n_eff  <= next_n_eff_init;
       k_eff  <= next_k_eff_init;
       ng_eff <= (next_n_eff_init + P[15:0] - 16'd1) / P[15:0];
       ld_r   <= 16'd0;
       ld_c   <= 16'd0;
       req_sent <= 1'b0;
       busy   <= 1'b1;
       state  <= S_LOAD_A;
      end
     end
    end

    // Load A tile: m_eff x k_eff elements, row-major A[(m0+ld_r)*cfg_K + (k0+ld_c)]
    S_LOAD_A: begin
     load_a_cycles <= load_a_cycles + 64'd1;
     if (!req_sent) begin
      mem_req_valid <= 1'b1;
      mem_req_sel   <= 1'b0;
      mem_req_addr  <= ({16'd0, m0 + ld_r} * {16'd0, cfg_K}) + {16'd0, k0 + ld_c};
      if (mem_req_valid && mem_req_ready) begin
       mem_req_valid <= 1'b0;
       req_sent      <= 1'b1;
      end
     end else if (mem_rsp_valid) begin
      a_buf[ld_r * TK + ld_c] <= mem_rsp_data;
      bytes_read_a <= bytes_read_a + 64'd1;
      req_sent     <= 1'b0;
      if (ld_c == k_eff - 16'd1) begin
       ld_c <= 16'd0;
       if (ld_r == m_eff - 16'd1) begin
        ld_r  <= 16'd0;
        state <= S_LOAD_B;
       end else begin
        ld_r <= ld_r + 16'd1;
       end
      end else begin
       ld_c <= ld_c + 16'd1;
      end
     end
    end

    // Load B tile: k_eff x n_eff elements, row-major B[(k0+ld_r)*cfg_N + (n0+ld_c)]
    S_LOAD_B: begin
     load_b_cycles <= load_b_cycles + 64'd1;
     if (!req_sent) begin
      mem_req_valid <= 1'b1;
      mem_req_sel   <= 1'b1;
      mem_req_addr  <= ({16'd0, k0 + ld_r} * {16'd0, cfg_N}) + {16'd0, n0 + ld_c};
      if (mem_req_valid && mem_req_ready) begin
       mem_req_valid <= 1'b0;
       req_sent      <= 1'b1;
      end
     end else if (mem_rsp_valid) begin
      b_buf[ld_r * NG_MAX + (ld_c / P)][8*(ld_c % P) +: 8] <= mem_rsp_data;
      bytes_read_b <= bytes_read_b + 64'd1;
      req_sent     <= 1'b0;
      if (ld_c == n_eff - 16'd1) begin
       ld_c <= 16'd0;
       if (ld_r == k_eff - 16'd1) begin
        ld_r  <= 16'd0;
        mi    <= 16'd0;
        ng    <= 16'd0;
        ki    <= 16'd0;
        state <= S_COMP_INIT;
       end else begin
        ld_r <= ld_r + 16'd1;
       end
      end else begin
       ld_c <= ld_c + 16'd1;
      end
     end
    end

    // Initialize P parallel accumulators (0 on first K tile, else previous partial sum)
    S_COMP_INIT: begin
     compute_cycles <= compute_cycles + 64'd1;
     for (p = 0; p < P; p = p + 1) begin
      if (k0 == 16'd0) acc_vec[p] <= 32'sd0;
      else acc_vec[p] <= $signed(c_word_cur[32*p +: 32]);
     end
     ki    <= 16'd0;
     state <= S_COMP_MAC;
    end

    // Execute P parallel INT8xINT8->INT32 MACs per cycle along k_eff
    S_COMP_MAC: begin
     compute_cycles <= compute_cycles + 64'd1;
     for (p = 0; p < P; p = p + 1) begin
      if (ng * P + p < n_eff) begin
       acc_vec[p] <= acc_vec[p] + ($signed(a_cur) * $signed(b_word_cur[8*p +: 8]));
      end
     end
     if (ki == k_eff - 16'd1) begin
      state <= S_COMP_WB;
     end else begin
      ki <= ki + 16'd1;
     end
    end

    // Write back P partial sums to c_buf and advance (mi, ng) or k0
    S_COMP_WB: begin
     compute_cycles <= compute_cycles + 64'd1;
     for (p = 0; p < P; p = p + 1) begin
      c_buf[mi * NG_MAX + ng][32*p +: 32] <= acc_vec[p];
     end
     if (ng == ng_eff - 16'd1) begin
      ng <= 16'd0;
      if (mi == m_eff - 16'd1) begin
       mi <= 16'd0;
       // Check if more K tiles remain for this output tile (cross-K accumulation)
       if (k0 + TK[15:0] < cfg_K) begin
        k0    <= k0 + TK[15:0];
        k_eff <= calc_eff(cfg_K, k0 + TK[15:0], TK[15:0]);
        ld_r  <= 16'd0;
        ld_c  <= 16'd0;
        req_sent <= 1'b0;
        state <= S_LOAD_A;
       end else begin
        // Output tile complete -> drain m_eff x n_eff results
        dr_r  <= 16'd0;
        dr_c  <= 16'd0;
        out_valid <= 1'b0;
        state <= S_DRAIN;
       end
      end else begin
       mi    <= mi + 16'd1;
       state <= S_COMP_INIT;
      end
     end else begin
      ng    <= ng + 16'd1;
      state <= S_COMP_INIT;
     end
    end

    // Stream out completed INT32 output tile with valid/ready backpressure
    S_DRAIN: begin
     drain_cycles <= drain_cycles + 64'd1;
     if (!out_valid) begin
      out_valid <= 1'b1;
      out_data  <= $signed(c_buf[dr_r * NG_MAX + (dr_c / P)][32*(dr_c % P) +: 32]);
      out_row   <= m0 + dr_r;
      out_col   <= n0 + dr_c;
      out_last  <= ((m0 + m_eff >= cfg_M) && (n0 + n_eff >= cfg_N) &&
                    (dr_r == m_eff - 16'd1) && (dr_c == n_eff - 16'd1));
     end else if (out_ready) begin
      out_valid <= 1'b0;
      out_last  <= 1'b0;
      if (dr_c == n_eff - 16'd1) begin
       dr_c <= 16'd0;
       if (dr_r == m_eff - 16'd1) begin
        dr_r <= 16'd0;
        // Advance to next output tile (n0 then m0)
        if (n0 + TN[15:0] < cfg_N) begin
         n0     <= n0 + TN[15:0];
         n_eff  <= calc_eff(cfg_N, n0 + TN[15:0], TN[15:0]);
         ng_eff <= (calc_eff(cfg_N, n0 + TN[15:0], TN[15:0]) + P[15:0] - 16'd1) / P[15:0];
         k0     <= 16'd0;
         k_eff  <= calc_eff(cfg_K, 16'd0, TK[15:0]);
         ld_r   <= 16'd0;
         ld_c   <= 16'd0;
         req_sent <= 1'b0;
         state  <= S_LOAD_A;
        end else if (m0 + TM[15:0] < cfg_M) begin
         m0     <= m0 + TM[15:0];
         n0     <= 16'd0;
         m_eff  <= calc_eff(cfg_M, m0 + TM[15:0], TM[15:0]);
         n_eff  <= calc_eff(cfg_N, 16'd0, TN[15:0]);
         ng_eff <= (calc_eff(cfg_N, 16'd0, TN[15:0]) + P[15:0] - 16'd1) / P[15:0];
         k0     <= 16'd0;
         k_eff  <= calc_eff(cfg_K, 16'd0, TK[15:0]);
         ld_r   <= 16'd0;
         ld_c   <= 16'd0;
         req_sent <= 1'b0;
         state  <= S_LOAD_A;
        end else begin
         busy  <= 1'b0;
         done  <= 1'b1;
         state <= S_IDLE;
        end
       end else begin
        dr_r <= dr_r + 16'd1;
       end
      end else begin
       dr_c <= dr_c + 16'd1;
      end
     end
    end

    default: state <= S_IDLE;
   endcase
  end
 end
endmodule
