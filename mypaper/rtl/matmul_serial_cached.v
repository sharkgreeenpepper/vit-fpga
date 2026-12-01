// Cached + packed 1-MAC/cycle serial baseline for ablation against HG-PIPE (P=2).
// Uses identical packed FIFO input/output interfaces and total byte reads (M*K + K*N)
// as hg_top, isolating compute parallelism (1 MAC vs P^2 MAC) from caching/packing.
module matmul_serial_cached #(
 parameter integer M = 4,
 parameter integer K = 8,
 parameter integer N = 4,
 parameter integer P = 2
)(
 input  wire                  clk,
 input  wire                  rstn,
 input  wire                  start,
 input  wire [8*P-1:0]        a_data,
 input  wire                  a_valid,
 output wire                  a_ready,
 input  wire [8*P*P-1:0]      b_data,
 input  wire                  b_valid,
 output wire                  b_ready,
 output reg  [32*P-1:0]       c_data,
 output reg                   c_valid,
 input  wire                  c_ready,
 output reg                   busy,
 output reg                   done,
 output reg  [63:0]           cycles
);
 localparam integer A_PKTS = (M * K) / P;
 localparam integer B_PKTS = (N * K) / (P * P);
 localparam integer K_GRP  = K / P;

 reg signed [7:0] a_buf [0:M*K-1];
 reg signed [7:0] b_buf [0:K*N-1];

 integer a_cnt, b_cnt;
 integer row, col, pos;
 integer ng, kg, x, y;
 reg signed [31:0] acc;
 reg [32*P-1:0] out_pack;
 reg compute_done;

 assign a_ready = busy && (a_cnt < A_PKTS);
 assign b_ready = busy && (b_cnt < B_PKTS);

 wire [31:0] a_pkt_need = row * K_GRP + (pos / P);
 wire [31:0] b_pkt_need = (col / P) * K_GRP + (pos / P);
 wire operands_ready = (a_cnt > a_pkt_need) && (b_cnt > b_pkt_need);

 wire signed [7:0] cur_a = a_buf[row * K + pos];
 wire signed [7:0] cur_b = b_buf[pos * N + col];
 wire signed [15:0] prod = cur_a * cur_b;
 wire signed [31:0] next_acc = acc + {{16{prod[15]}}, prod};

 always @(posedge clk) begin
  if (!rstn) begin
   busy <= 1'b0;
   done <= 1'b0;
   c_valid <= 1'b0;
   c_data <= {32*P{1'b0}};
   out_pack <= {32*P{1'b0}};
   cycles <= 64'd0;
   a_cnt <= 0;
   b_cnt <= 0;
   row <= 0;
   col <= 0;
   pos <= 0;
   acc <= 32'sd0;
   compute_done <= 1'b0;
  end else begin
   done <= 1'b0;
   if (!busy) begin
    if (start) begin
     busy <= 1'b1;
     c_valid <= 1'b0;
     cycles <= 64'd0;
     a_cnt <= 0;
     b_cnt <= 0;
     row <= 0;
     col <= 0;
     pos <= 0;
     acc <= 32'sd0;
     compute_done <= 1'b0;
    end
   end else begin
    cycles <= cycles + 64'd1;

    // Accept packed A packets into on-chip buffer
    if (a_ready && a_valid) begin
     for (x = 0; x < P; x = x + 1) begin
      a_buf[a_cnt * P + x] <= a_data[8*x +: 8];
     end
     a_cnt <= a_cnt + 1;
    end

    // Accept packed B packets into on-chip buffer (matching operand_memory_model layout)
    if (b_ready && b_valid) begin
     ng = b_cnt / K_GRP;
     kg = b_cnt % K_GRP;
     for (y = 0; y < P; y = y + 1) begin
      for (x = 0; x < P; x = x + 1) begin
       b_buf[(kg * P + x) * N + (ng * P + y)] <= b_data[8*(y*P + x) +: 8];
      end
     end
     b_cnt <= b_cnt + 1;
    end

    // Output handshake
    if (c_valid && c_ready) begin
     c_valid <= 1'b0;
     if (compute_done) begin
      busy <= 1'b0;
      done <= 1'b1;
     end
    end

    // 1-MAC/cycle serial compute once required A/B packets are buffered
    if (!compute_done && !(c_valid && !c_ready) && operands_ready) begin
     if (pos == K - 1) begin
      out_pack[32*(col % P) +: 32] <= next_acc;
      acc <= 32'sd0;
      pos <= 0;
      if ((col % P) == P - 1) begin
       c_data <= out_pack;
       c_data[32*(P - 1) +: 32] <= next_acc;
       c_valid <= 1'b1;
      end
      if (col == N - 1) begin
       col <= 0;
       if (row == M - 1) begin
        compute_done <= 1'b1;
       end else begin
        row <= row + 1;
       end
      end else begin
       col <= col + 1;
      end
     end else begin
      acc <= next_acc;
      pos <= pos + 1;
     end
    end
   end
  end
 end
endmodule
