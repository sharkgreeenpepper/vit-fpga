`timescale 1ns/1ps
module tb_b6_vectors;
 reg clk=0, rstn=0, start=0;
 always #3 clk=~clk;
 integer n, fd, r, i, a, b, c, d, cycle=0, cases=0, deviations=0;
 reg [15:0] x[0:1535], gold[0:2][0:1535];
 reg we=0, write_beta=0;
 reg [7:0] param_addr;
 reg [15:0] gamma,beta;
 wire [2:0] ready, valid;
 wire [63:0] result [0:2];
 wire [2:0] count [0:2];
 wire [2:0] complete;
 genvar j;
 generate for (j=0;j<3;j=j+1) begin : driver
  integer sent=0, col=0, got=0, k;
  wire offer = !we && !start && rstn && sent<6*n;
  wire accept = cycle%7!=2 && cycle%11!=5;
  wire [2:0] step = j!=0 ? 1 : n-col>=4 ? 4 : n-col;
  wire [63:0] word_in = {x[sent+3],x[sent+2],x[sent+1],x[sent]};
  assign complete[j] = got==6*n;
  if (j==0) begin
   sfu_layernorm_vec4 ln(.clk(clk),.rstn(rstn),.start(start),.len(n[8:0]),
    .gamma_we(we && !write_beta),.beta_we(we && write_beta),.param_addr(param_addr),
    .param_data(write_beta ? beta : gamma),.in_valid(offer),.in_ready(ready[j]),.in_data(word_in),
    .out_valid(valid[j]),.out_ready(accept),.out_data(result[j]),.out_count(count[j]));
  end else begin
   wire [15:0] row_idx = sent/n;
   sfu_softmax_par8 #(.ROW_BITS(2),.ONLINE_FLASH(j-1)) sm(
    .clk(clk),.rstn(rstn),.start(start),.len(n[8:0]),.tile_rows(8'd2),
    .in_valid(offer),.in_ready(ready[j]),.in_data(word_in[15:0]),.in_last(sent==6*n-1),
    .in_col(col[7:0]),.in_row(row_idx),.out_valid(valid[j]),.out_ready(accept),
    .out_data(result[j]),.out_count(count[j]),.active(),.done(),.out_last());
  end
  reg held=0;
  reg [66:0] previous;
  always @(posedge clk) begin
   if (!rstn || start) begin
    sent<=0; col<=0; got<=0; held<=0;
   end else begin
    if (offer && ready[j]) begin
     sent<=sent+step;
     col<=col+step==n ? 0 : col+step;
    end
    if (held && (!valid[j] || {count[j],result[j]}!==previous))
     $fatal(1,"unstable output j=%d",j);
    held<=valid[j] && !accept;
    previous<={count[j],result[j]};
    if (valid[j] && accept) begin
     if (count[j] !== ((n-got%n)>=4 ? 4 : n-got%n) || got>=6*n)
      $fatal(1,"invalid lane count j=%d got=%d n=%d",j,got,n);
     for (k=0;k<count[j];k=k+1)
      if (result[j][k*16+:16]!==gold[j][got+k])
       $fatal(1,"j=%d n=%d idx=%d got=%h exp=%h",j,n,got+k,result[j][k*16+:16],gold[j][got+k]);
     got<=got+count[j];
    end
   end
  end
 end endgenerate
 always @(posedge clk) cycle<=cycle+1;
 initial begin
  fd=$fopen("b6_vectors.hex","r");
  if (!fd) $fatal(1,"missing vectors");
  repeat(30) @(negedge clk);
  while ($fscanf(fd,"%d",n)==1 && n>0) begin
   rstn=0;
   for(i=0;i<n;i=i+1) begin
    if ($fscanf(fd,"%d%d",a,b)!=2) $fatal(1,"params");
    we=1; param_addr=i; gamma=a; beta=b; write_beta=0;
    @(negedge clk); write_beta=1;
    @(negedge clk);
   end
   we=0;
   for(i=0;i<6*n;i=i+1) begin
    if ($fscanf(fd,"%d%d%d%d",a,b,c,d)!=4) $fatal(1,"row");
    x[i]=a; gold[0][i]=b; gold[1][i]=c; gold[2][i]=d;
    if (c!=d) deviations=deviations+1;
   end
   rstn=1; start=1;
   @(negedge clk); start=0;
   do @(negedge clk); while (complete!==3'b111);
   cases=cases+1;
  end
  if (cases!=18 || deviations==0) $fatal(1,"missing cases");
  $display("B6_VECTORS_PASS lengths=%0d online_differences=%0d",cases,deviations);
  $finish;
 end
 initial begin #2000000; $fatal(1,"timeout"); end
endmodule
