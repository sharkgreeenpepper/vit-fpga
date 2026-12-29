// B6. GEMM supplies M tiles in N-major fragments, then row-major columns.
// A bank is published only after its last column of its last row arrives.
// The consumer owns it up to and including the final output handshake.
module sfu_softmax_par8 #(
 parameter integer ROW_BITS = 6,
 parameter integer ONLINE_FLASH = 0
)(
 input wire clk, rstn, start,
 input wire [8:0] len,
 input wire [7:0] tile_rows,
 input wire in_valid, in_last,
 input wire [15:0] in_row,
 input wire [7:0] in_col,
 input wire signed [15:0] in_data,
 output wire in_ready,
 output reg out_valid,
 output reg [63:0] out_data,
 output reg [2:0] out_count,
 output reg out_last,
 input wire out_ready,
 output wire active,
 output reg done
);
 localparam WAIT_BANK=0, FETCH=1, DRAIN=2, DIV=3, SCALE=4, FINISH=5;
 reg [2:0] state;
 reg wr_bank, rd_bank;
 reg [1:0] full, final_bank;
 reg [ROW_BITS:0] rows [0:1];
 reg [15:0] base;
 reg [ROW_BITS-1:0] row;
 wire [ROW_BITS-1:0] local_row = in_row - base;
 wire [ROW_BITS:0] wa = {wr_bank,local_row};
 wire [ROW_BITS:0] ra = {rd_bank,row};
 reg signed [15:0] maxima [0:(2<<ROW_BITS)-1];
 wire signed [15:0] previous = maxima[wa];
 wire raises = in_col==0 || in_data>previous;
 wire signed [15:0] next_max = raises ? in_data : previous;
 reg signed [15:0] peak;
 wire last_row = ({1'b0,row}+1'b1 == rows[rd_bank]);
 assign in_ready = !full[wr_bank];
 wire push = in_valid && in_ready;
 assign active = state!=WAIT_BANK;

 // Optional online normalizer. Each change of maximum rescales the old
 // denominator with a rounded Q16 product. Exact mode avoids this rounding.
 wire [24:0] online_den;
 generate if (ONLINE_FLASH) begin : flash
  reg [24:0] hist [0:(2<<ROW_BITS)-1];
  wire [15:0] distance = raises ? in_data-previous : previous-in_data;
  wire [34:0] z = distance * 19'd378193;
  wire [15:0] factor;
  b6_exp_rom rom(z[25:18],factor);
  wire [15:0] e = |z[34:30] ? 16'd0 : factor >> z[29:26];
  wire [40:0] scaled = hist[wa]*e + 41'd32768;
  always @(posedge clk) if (push)
   hist[wa] <= in_col==0 ? 25'd65535 :
               raises ? scaled[40:16]+25'd65535 : hist[wa]+e;
  assign online_den = hist[ra];
 end else begin
  assign online_den = 0;
 end endgenerate

 reg [4:0] group_idx;
 wire [5:0] groups = (len+9'd7)>>3;
 reg [4:0] tag [0:5];
 reg [5:0] valid;
 wire [15:0] ev [0:7];
 reg [20:0] sums [0:7];
 reg [24:0] den;
 reg [7:0] beat;
 wire [7:0] col = {beat[5:0],2'b00};
 wire [8:0] remain = len - col;
 wire ce = !out_valid || out_ready;
 reg [15:0] inv;
 reg mul_valid, mul_last;
 reg [2:0] mul_count;
 genvar j;
 generate for (j=0;j<8;j=j+1) begin : lane
  (* ram_style="block" *) reg [15:0] row_buf [0:(64<<ROW_BITS)-1];
  reg [15:0] x, delta, lut_q, e;
  reg [34:0] z, z_q;
  reg [8:0] power;
  wire [15:0] lut;
  b6_exp_rom rom(z_q[25:18],lut);
  always @(posedge clk) begin
   if (push && in_col[2:0]==j) row_buf[{wa,in_col[7:3]}] <= in_data;
   x <= row_buf[{ra,group_idx}];
   delta <= peak - x;
   z <= delta * 19'd378193;
   z_q <= z;
   lut_q <= lut;
   power <= z_q[34:26];
   e <= |power[8:4] ? 0 : lut_q >> power[3:0];
  end
  assign ev[j] = ({tag[5],3'b0}+j < len) ? e : 16'd0;
  always @(posedge clk) begin
   if (state==WAIT_BANK) sums[j] <= 0;
   else if (valid[5]) sums[j] <= sums[j]+ev[j];
  end
 end endgenerate

 generate for (j=0;j<4;j=j+1) begin : scale_lane
  reg [15:0] low [0:31];
  reg [15:0] high [0:31];
  reg [31:0] product;
  wire [15:0] selected = beat[0] ? high[beat[5:1]] : low[beat[5:1]];
  always @(posedge clk) begin
   if (valid[5]) begin
    low[tag[5]] <= ev[j];
    high[tag[5]] <= ev[j+4];
   end
   if (ce) begin
    product <= selected * inv;
    out_data[16*j+:16] <= product[31:16] + product[15];
   end
  end
 end endgenerate

 // Since sum >= 65535, quotient fits 16 bits. Skip eight leading zero
 // radix-4 digits and bring down two zero bits at each remaining step.
 reg [24:0] rem;
 reg [3:0] steps;
 wire [26:0] trial = {rem,2'b00};
 wire [26:0] twice = {1'b0,den,1'b0};
 wire [26:0] thrice = twice + den;
 wire [27:0] d1 = {1'b0,trial}-den;
 wire [27:0] d2 = {1'b0,trial}-twice;
 wire [27:0] d3 = {1'b0,trial}-thrice;
 wire [1:0] digit = !d3[27] ? 3 : !d2[27] ? 2 : !d1[27] ? 1 : 0;
 // Each half can contain 128 equal maxima (128 * 65535).
 reg [22:0] half0,half1;
 reg [2:0] drain_wait;
 integer k;
 always @(posedge clk) begin
  if (!rstn || start) begin
   full <= 0;
   wr_bank <= 0;
   rd_bank <= 0;
   row <= 0;
   base <= 0;
   state <= WAIT_BANK;
   valid <= 0;
   out_valid <= 0;
   mul_valid <= 0;
   done <= 0;
  end else begin
   done <= 0;
   if (push) begin
    maxima[wa] <= next_max;
    if (in_last || (({1'b0,in_col}+1'b1==len) && ({1'b0,local_row}+1'b1==tile_rows))) begin
     rows[wr_bank] <= {1'b0,local_row}+1'b1;
     final_bank[wr_bank] <= in_last;
     full[wr_bank] <= 1;
     wr_bank <= ~wr_bank;
     base <= base + tile_rows;
    end
   end
   valid <= {valid[4:0],state==FETCH};
   tag[0] <= group_idx;
   for (k=1;k<6;k=k+1) tag[k] <= tag[k-1];
   half0 <= sums[0]+sums[1]+sums[2]+sums[3];
   half1 <= sums[4]+sums[5]+sums[6]+sums[7];
   if (ce) begin
    mul_valid <= state==SCALE;
    mul_count <= remain>=4 ? 4 : remain[2:0];
    mul_last <= final_bank[rd_bank] && last_row && remain<=4;
    out_valid <= mul_valid;
    out_last <= mul_last;
    out_count <= mul_count;
   end
   case (state)
    WAIT_BANK: if (full[rd_bank]) begin
     peak <= maxima[ra];
     group_idx <= 0;
     state <= FETCH;
    end
    FETCH: begin
     group_idx <= group_idx+1'b1;
     if ({1'b0,group_idx}+1'b1==groups) begin
      state <= DRAIN;
      drain_wait <= 7;
     end
    end
    DRAIN: if (drain_wait!=0) drain_wait <= drain_wait-1'b1;
    else begin
     den <= ONLINE_FLASH ? online_den : half0+half1;
     rem <= 25'd32768;
     inv <= 0;
     steps <= 8;
     state <= DIV;
    end
    DIV: begin
     inv <= {inv[13:0],digit};
     rem <= !d3[27] ? d3[24:0] : !d2[27] ? d2[24:0] : !d1[27] ? d1[24:0] : trial[24:0];
     steps <= steps-1'b1;
     if (steps==1) begin
      beat <= 0;
      state <= SCALE;
     end
    end
    SCALE: if (ce) begin
     beat <= beat+1'b1;
     if (remain<=4) state <= FINISH;
    end
    FINISH: if (out_valid && out_ready && !mul_valid) begin
     state <= WAIT_BANK;
     if (last_row) begin
      full[rd_bank] <= 0;
      done <= final_bank[rd_bank];
      rd_bank <= ~rd_bank;
      row <= 0;
     end else row <= row+1'b1;
    end
   endcase
  end
 end
endmodule

// Same UQ0.16 table as the scalar reference.
module b6_exp_rom(input wire [7:0] f_val, output reg [15:0] lut_val);
 always @(*) begin
  lut_val = 16'd0;
  case (f_val)
    8'd  0: lut_val = 16'd65535;
    8'd  1: lut_val = 16'd65358;
    8'd  2: lut_val = 16'd65181;
    8'd  3: lut_val = 16'd65005;
    8'd  4: lut_val = 16'd64829;
    8'd  5: lut_val = 16'd64654;
    8'd  6: lut_val = 16'd64479;
    8'd  7: lut_val = 16'd64305;
    8'd  8: lut_val = 16'd64131;
    8'd  9: lut_val = 16'd63957;
    8'd 10: lut_val = 16'd63784;
    8'd 11: lut_val = 16'd63612;
    8'd 12: lut_val = 16'd63440;
    8'd 13: lut_val = 16'd63268;
    8'd 14: lut_val = 16'd63097;
    8'd 15: lut_val = 16'd62927;
    8'd 16: lut_val = 16'd62757;
    8'd 17: lut_val = 16'd62587;
    8'd 18: lut_val = 16'd62418;
    8'd 19: lut_val = 16'd62249;
    8'd 20: lut_val = 16'd62081;
    8'd 21: lut_val = 16'd61913;
    8'd 22: lut_val = 16'd61745;
    8'd 23: lut_val = 16'd61578;
    8'd 24: lut_val = 16'd61412;
    8'd 25: lut_val = 16'd61246;
    8'd 26: lut_val = 16'd61080;
    8'd 27: lut_val = 16'd60915;
    8'd 28: lut_val = 16'd60750;
    8'd 29: lut_val = 16'd60586;
    8'd 30: lut_val = 16'd60422;
    8'd 31: lut_val = 16'd60259;
    8'd 32: lut_val = 16'd60096;
    8'd 33: lut_val = 16'd59933;
    8'd 34: lut_val = 16'd59771;
    8'd 35: lut_val = 16'd59610;
    8'd 36: lut_val = 16'd59449;
    8'd 37: lut_val = 16'd59288;
    8'd 38: lut_val = 16'd59127;
    8'd 39: lut_val = 16'd58968;
    8'd 40: lut_val = 16'd58808;
    8'd 41: lut_val = 16'd58649;
    8'd 42: lut_val = 16'd58491;
    8'd 43: lut_val = 16'd58332;
    8'd 44: lut_val = 16'd58175;
    8'd 45: lut_val = 16'd58017;
    8'd 46: lut_val = 16'd57860;
    8'd 47: lut_val = 16'd57704;
    8'd 48: lut_val = 16'd57548;
    8'd 49: lut_val = 16'd57392;
    8'd 50: lut_val = 16'd57237;
    8'd 51: lut_val = 16'd57082;
    8'd 52: lut_val = 16'd56928;
    8'd 53: lut_val = 16'd56774;
    8'd 54: lut_val = 16'd56621;
    8'd 55: lut_val = 16'd56468;
    8'd 56: lut_val = 16'd56315;
    8'd 57: lut_val = 16'd56163;
    8'd 58: lut_val = 16'd56011;
    8'd 59: lut_val = 16'd55859;
    8'd 60: lut_val = 16'd55708;
    8'd 61: lut_val = 16'd55558;
    8'd 62: lut_val = 16'd55407;
    8'd 63: lut_val = 16'd55258;
    8'd 64: lut_val = 16'd55108;
    8'd 65: lut_val = 16'd54959;
    8'd 66: lut_val = 16'd54811;
    8'd 67: lut_val = 16'd54662;
    8'd 68: lut_val = 16'd54515;
    8'd 69: lut_val = 16'd54367;
    8'd 70: lut_val = 16'd54220;
    8'd 71: lut_val = 16'd54074;
    8'd 72: lut_val = 16'd53927;
    8'd 73: lut_val = 16'd53781;
    8'd 74: lut_val = 16'd53636;
    8'd 75: lut_val = 16'd53491;
    8'd 76: lut_val = 16'd53346;
    8'd 77: lut_val = 16'd53202;
    8'd 78: lut_val = 16'd53058;
    8'd 79: lut_val = 16'd52915;
    8'd 80: lut_val = 16'd52772;
    8'd 81: lut_val = 16'd52629;
    8'd 82: lut_val = 16'd52487;
    8'd 83: lut_val = 16'd52345;
    8'd 84: lut_val = 16'd52203;
    8'd 85: lut_val = 16'd52062;
    8'd 86: lut_val = 16'd51921;
    8'd 87: lut_val = 16'd51781;
    8'd 88: lut_val = 16'd51641;
    8'd 89: lut_val = 16'd51501;
    8'd 90: lut_val = 16'd51362;
    8'd 91: lut_val = 16'd51223;
    8'd 92: lut_val = 16'd51085;
    8'd 93: lut_val = 16'd50947;
    8'd 94: lut_val = 16'd50809;
    8'd 95: lut_val = 16'd50671;
    8'd 96: lut_val = 16'd50534;
    8'd 97: lut_val = 16'd50398;
    8'd 98: lut_val = 16'd50261;
    8'd 99: lut_val = 16'd50126;
    8'd100: lut_val = 16'd49990;
    8'd101: lut_val = 16'd49855;
    8'd102: lut_val = 16'd49720;
    8'd103: lut_val = 16'd49586;
    8'd104: lut_val = 16'd49452;
    8'd105: lut_val = 16'd49318;
    8'd106: lut_val = 16'd49184;
    8'd107: lut_val = 16'd49051;
    8'd108: lut_val = 16'd48919;
    8'd109: lut_val = 16'd48787;
    8'd110: lut_val = 16'd48655;
    8'd111: lut_val = 16'd48523;
    8'd112: lut_val = 16'd48392;
    8'd113: lut_val = 16'd48261;
    8'd114: lut_val = 16'd48131;
    8'd115: lut_val = 16'd48000;
    8'd116: lut_val = 16'd47871;
    8'd117: lut_val = 16'd47741;
    8'd118: lut_val = 16'd47612;
    8'd119: lut_val = 16'd47483;
    8'd120: lut_val = 16'd47355;
    8'd121: lut_val = 16'd47227;
    8'd122: lut_val = 16'd47099;
    8'd123: lut_val = 16'd46972;
    8'd124: lut_val = 16'd46845;
    8'd125: lut_val = 16'd46718;
    8'd126: lut_val = 16'd46592;
    8'd127: lut_val = 16'd46466;
    8'd128: lut_val = 16'd46340;
    8'd129: lut_val = 16'd46215;
    8'd130: lut_val = 16'd46090;
    8'd131: lut_val = 16'd45965;
    8'd132: lut_val = 16'd45841;
    8'd133: lut_val = 16'd45717;
    8'd134: lut_val = 16'd45593;
    8'd135: lut_val = 16'd45470;
    8'd136: lut_val = 16'd45347;
    8'd137: lut_val = 16'd45225;
    8'd138: lut_val = 16'd45102;
    8'd139: lut_val = 16'd44980;
    8'd140: lut_val = 16'd44859;
    8'd141: lut_val = 16'd44737;
    8'd142: lut_val = 16'd44617;
    8'd143: lut_val = 16'd44496;
    8'd144: lut_val = 16'd44376;
    8'd145: lut_val = 16'd44256;
    8'd146: lut_val = 16'd44136;
    8'd147: lut_val = 16'd44017;
    8'd148: lut_val = 16'd43898;
    8'd149: lut_val = 16'd43779;
    8'd150: lut_val = 16'd43660;
    8'd151: lut_val = 16'd43542;
    8'd152: lut_val = 16'd43425;
    8'd153: lut_val = 16'd43307;
    8'd154: lut_val = 16'd43190;
    8'd155: lut_val = 16'd43073;
    8'd156: lut_val = 16'd42957;
    8'd157: lut_val = 16'd42841;
    8'd158: lut_val = 16'd42725;
    8'd159: lut_val = 16'd42609;
    8'd160: lut_val = 16'd42494;
    8'd161: lut_val = 16'd42379;
    8'd162: lut_val = 16'd42265;
    8'd163: lut_val = 16'd42150;
    8'd164: lut_val = 16'd42036;
    8'd165: lut_val = 16'd41923;
    8'd166: lut_val = 16'd41809;
    8'd167: lut_val = 16'd41696;
    8'd168: lut_val = 16'd41584;
    8'd169: lut_val = 16'd41471;
    8'd170: lut_val = 16'd41359;
    8'd171: lut_val = 16'd41247;
    8'd172: lut_val = 16'd41136;
    8'd173: lut_val = 16'd41024;
    8'd174: lut_val = 16'd40914;
    8'd175: lut_val = 16'd40803;
    8'd176: lut_val = 16'd40693;
    8'd177: lut_val = 16'd40583;
    8'd178: lut_val = 16'd40473;
    8'd179: lut_val = 16'd40363;
    8'd180: lut_val = 16'd40254;
    8'd181: lut_val = 16'd40145;
    8'd182: lut_val = 16'd40037;
    8'd183: lut_val = 16'd39929;
    8'd184: lut_val = 16'd39821;
    8'd185: lut_val = 16'd39713;
    8'd186: lut_val = 16'd39606;
    8'd187: lut_val = 16'd39498;
    8'd188: lut_val = 16'd39392;
    8'd189: lut_val = 16'd39285;
    8'd190: lut_val = 16'd39179;
    8'd191: lut_val = 16'd39073;
    8'd192: lut_val = 16'd38967;
    8'd193: lut_val = 16'd38862;
    8'd194: lut_val = 16'd38757;
    8'd195: lut_val = 16'd38652;
    8'd196: lut_val = 16'd38548;
    8'd197: lut_val = 16'd38443;
    8'd198: lut_val = 16'd38339;
    8'd199: lut_val = 16'd38236;
    8'd200: lut_val = 16'd38132;
    8'd201: lut_val = 16'd38029;
    8'd202: lut_val = 16'd37926;
    8'd203: lut_val = 16'd37824;
    8'd204: lut_val = 16'd37722;
    8'd205: lut_val = 16'd37620;
    8'd206: lut_val = 16'd37518;
    8'd207: lut_val = 16'd37416;
    8'd208: lut_val = 16'd37315;
    8'd209: lut_val = 16'd37214;
    8'd210: lut_val = 16'd37114;
    8'd211: lut_val = 16'd37013;
    8'd212: lut_val = 16'd36913;
    8'd213: lut_val = 16'd36813;
    8'd214: lut_val = 16'd36714;
    8'd215: lut_val = 16'd36615;
    8'd216: lut_val = 16'd36516;
    8'd217: lut_val = 16'd36417;
    8'd218: lut_val = 16'd36318;
    8'd219: lut_val = 16'd36220;
    8'd220: lut_val = 16'd36122;
    8'd221: lut_val = 16'd36025;
    8'd222: lut_val = 16'd35927;
    8'd223: lut_val = 16'd35830;
    8'd224: lut_val = 16'd35733;
    8'd225: lut_val = 16'd35637;
    8'd226: lut_val = 16'd35540;
    8'd227: lut_val = 16'd35444;
    8'd228: lut_val = 16'd35348;
    8'd229: lut_val = 16'd35253;
    8'd230: lut_val = 16'd35157;
    8'd231: lut_val = 16'd35062;
    8'd232: lut_val = 16'd34968;
    8'd233: lut_val = 16'd34873;
    8'd234: lut_val = 16'd34779;
    8'd235: lut_val = 16'd34685;
    8'd236: lut_val = 16'd34591;
    8'd237: lut_val = 16'd34497;
    8'd238: lut_val = 16'd34404;
    8'd239: lut_val = 16'd34311;
    8'd240: lut_val = 16'd34218;
    8'd241: lut_val = 16'd34126;
    8'd242: lut_val = 16'd34033;
    8'd243: lut_val = 16'd33941;
    8'd244: lut_val = 16'd33850;
    8'd245: lut_val = 16'd33758;
    8'd246: lut_val = 16'd33667;
    8'd247: lut_val = 16'd33576;
    8'd248: lut_val = 16'd33485;
    8'd249: lut_val = 16'd33394;
    8'd250: lut_val = 16'd33304;
    8'd251: lut_val = 16'd33214;
    8'd252: lut_val = 16'd33124;
    8'd253: lut_val = 16'd33035;
    8'd254: lut_val = 16'd32945;
    8'd255: lut_val = 16'd32856;
  endcase
 end

endmodule
