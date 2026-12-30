// Four Q7.8 samples per accepted beat, packed from lane zero.
// LOAD of row r+1 overlaps variance, sqrt and affine of row r.
// Scalar row operations are exact restoring divisions / integer sqrt.
module sfu_layernorm_vec4(
 input wire clk, rstn, start,
 input wire [8:0] len,
 input wire gamma_we, beta_we,
 input wire [7:0] param_addr,
 input wire [15:0] param_data,
 input wire in_valid,
 output wire in_ready,
 input wire [63:0] in_data,
 output wire out_valid,
 output wire [63:0] out_data,
 output wire [2:0] out_count,
 input wire out_ready
);
 localparam IDLE=0, MEAN=1, VAR=2, FLUSH=3, AVG=4, ROOT=5,
            RECIP=6, AFFINE=7, FINISH=8, REDUCE=9;
 reg [3:0] state;
 reg [1:0] full;
 reg fill, take;
 reg [5:0] wp, rp;
 reg [5:0] count;
 wire [8:0] wleft = len-{wp,2'b00};
 wire [8:0] rleft = len-{rp,2'b00};
 assign in_ready = !full[fill];
 wire push = in_ready && in_valid;
 reg signed [24:0] total;
 wire signed [24:0] sum_in [0:3];

 wire [24:0] mag = total[24] ? -total : total;
 reg signed [22:0] mean;
 reg [23:0] inv;
 reg [47:0] dividend, quotient;
 reg [25:0] remainder;
 reg [23:0] divisor;
 wire [26:0] cand = {remainder,dividend[47]};
 wire [27:0] diff = {1'b0,cand}-divisor;
 wire [47:0] qnext = {quotient[46:0],~diff[27]};
 reg [23:0] root;
 wire [27:0] pair = {remainder,dividend[47:46]};
 wire [28:0] sqrt_diff = {1'b0,pair}-{root,2'b01};
 wire [23:0] root_next = {root[22:0],~sqrt_diff[28]};

 reg [3:0] vv;
 reg [47:0] sq_sum;
 wire [37:0] sq [0:3];
 reg [39:0] sq_part0, sq_part1;
 reg [7:0] av;
 reg [2:0] lanes [0:7];
 wire ce = !out_valid || out_ready;
 assign out_valid = av[7];
 assign out_count = lanes[7];
 genvar l;
 generate for (l=0;l<4;l=l+1) begin : lane
  reg signed [15:0] samples [0:127];
  reg signed [15:0] gamma [0:63], beta [0:63];
  wire signed [15:0] sample = in_data[16*l+:16];
  // Each lane accumulates at most 64 samples per bank.
  reg signed [22:0] partial [0:1];
  assign sum_in[l] = $signed(partial[take]);
  always @(posedge clk) if (push)
   partial[fill] <= (wp==0 ? 23'd0 : partial[fill]) +
                    (wleft>l ? {{7{sample[15]}},sample} : 23'd0);
  reg signed [22:0] x;
  wire signed [22:0] delta = x-mean;
  // For INT16 samples, |x-mean| <= 65535 before conversion to Q10.
  reg signed [18:0] d;
  reg signed [37:0] d2;
  assign sq[l] = d2;
  reg signed [15:0] g0,g1,g2,g3,g4,b0,b1,b2,b3,b4,b5;
  reg signed [43:0] prod,prod_q;
  wire signed [43:0] norm = (prod_q+44'sd2048) >>> 12;
  reg signed [23:0] clipped;
  reg signed [39:0] affine,biased;
  reg [15:0] result;
  assign out_data[16*l+:16] = result;
  always @(posedge clk) begin
   if (gamma_we && param_addr[1:0]==l) gamma[param_addr[7:2]] <= param_data;
   if (beta_we && param_addr[1:0]==l) beta[param_addr[7:2]] <= param_data;
   if (push) samples[{fill,wp}] <= sample;
   if (ce) begin
    x <= rleft>l ? ($signed(samples[{take,rp}]) <<< 4) : mean;
    d <= delta >>> 2;
    d2 <= d*d;
    g0 <= gamma[rp]; g1 <= g0; g2 <= g1; g3 <= g2; g4 <= g3;
    b0 <= beta[rp]; b1 <= b0; b2 <= b1; b3 <= b2; b4 <= b3; b5 <= b4;
    prod <= d*$signed({1'b0,inv});
    prod_q <= prod;
    clipped <= norm>8388607 ? 24'h7fffff : norm< -8388608 ? 24'h800000 : norm[23:0];
    affine <= clipped*g4;
    biased <= ((affine+40'sd2048) >>> 12) + b5;
    result <= biased>32767 ? 16'h7fff : biased< -32768 ? 16'h8000 : biased[15:0];
   end
  end
 end endgenerate

 integer i;
 always @(posedge clk) begin
  if (!rstn || start) begin
   state <= IDLE;
   full <= 0;
   fill <= 0;
   take <= 0;
   wp <= 0;
   vv <= 0;
   av <= 0;
  end else begin
   if (push) begin
    if (wleft<=4) begin
     full[fill] <= 1;
     fill <= ~fill;
     wp <= 0;
    end else wp <= wp+1'b1;
   end
   vv <= {vv[2:0],state==VAR};
   sq_part0 <= sq[0]+sq[1];
   sq_part1 <= sq[2]+sq[3];
   if (vv[3]) sq_sum <= sq_sum+sq_part0+sq_part1;
   if (ce) begin
    av <= {av[6:0],state==AFFINE};
    lanes[0] <= rleft>=4 ? 4 : rleft[2:0];
    for (i=1;i<8;i=i+1) lanes[i] <= lanes[i-1];
   end
   case (state)
    IDLE: if (full[take]) begin
     total <= sum_in[0]+sum_in[1]+sum_in[2]+sum_in[3];
     state <= REDUCE;
    end
    REDUCE: begin
     dividend <= {mag,23'd0};
     remainder <= 0;
     divisor <= len;
     quotient <= 0;
     count <= 29;
     state <= MEAN;
    end
    MEAN,AVG,RECIP: begin
     dividend <= dividend<<1;
     remainder <= diff[27] ? cand[25:0] : diff[25:0];
     quotient <= qnext;
     count <= count-1'b1;
     if (count==1) begin
      rp <= 0;
      remainder <= 0;
      case (state)
       MEAN: begin
        mean <= total[24] ? -qnext[22:0] : qnext[22:0];
        sq_sum <= 0;
        state <= VAR;
       end
       AVG: begin
        dividend <= {qnext[39:0],8'd0}+48'd256;
        root <= 0;
        count <= 24;
        state <= ROOT;
       end
       RECIP: begin
        inv <= |qnext[47:24] ? 24'hffffff : qnext[23:0];
        state <= AFFINE;
       end
      endcase
     end
    end
    VAR: begin
     rp <= rp+1'b1;
     if (rleft<=4) state <= FLUSH;
    end
    FLUSH: if (vv==0) begin
     dividend <= sq_sum;
     quotient <= 0;
     count <= 48;
     state <= AVG;
    end
    ROOT: begin
     remainder <= sqrt_diff[28] ? pair[25:0] : sqrt_diff[25:0];
     root <= root_next;
     dividend <= dividend<<2;
     count <= count-1'b1;
     if (count==1) begin
      divisor <= root_next;
      dividend <= 48'h800000000000;
      count <= 29;
      quotient <= 0;
      remainder <= 0;
      state <= RECIP;
     end
    end
    AFFINE: if (ce) begin
     rp <= rp+1'b1;
     if (rleft<=4) state <= FINISH;
    end
    FINISH: if (ce && av==8'h80) begin
     full[take] <= 0;
     take <= ~take;
     state <= IDLE;
    end
   endcase
  end
 end
endmodule
