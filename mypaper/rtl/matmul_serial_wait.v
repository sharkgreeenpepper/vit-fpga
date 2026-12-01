// Uncached serial baseline: MAC advances only when operands_valid is asserted.
// Caller must supply both operands for current addresses and hold them until consumed.
// Row-major A[M,K], B[K,N], C[M,N]. Dimensions latched on accepted start.
// Maximum K=65535 guarantees signed INT32 sum for all INT8 inputs.
module matmul_serial_wait(
 input wire clk,rstn,start, input wire operands_valid,
 input wire [15:0] m,n,k,
 input wire signed [7:0] a,b,
 output reg [31:0] a_addr,b_addr,
 output reg busy,done,error,
 output reg signed [31:0] result,
 output reg [31:0] result_index,
 output reg result_valid,
 input wire result_ready,
 output reg [63:0] cycles
);
reg [15:0] rows,cols,depth,row,col,pos;
reg [31:0] row_base;
reg signed [31:0] acc;
wire signed [15:0] product = a*b;
wire signed [31:0] sum = acc + {{16{product[15]}},product};
always @(posedge clk) begin
 if(!rstn) begin
  busy<=0;done<=0;error<=0;result_valid<=0;result<=0;result_index<=0;
  cycles<=0;a_addr<=0;b_addr<=0;acc<=0;rows<=0;cols<=0;depth<=0;row<=0;col<=0;pos<=0;row_base<=0;
 end else begin
  done<=0;
  if(!busy) begin
   if(start) begin
    error<=0;cycles<=0;result_valid<=0;result_index<=0;acc<=0;
    rows<=m;cols<=n;depth<=k;row<=0;col<=0;pos<=0;row_base<=0;a_addr<=0;b_addr<=0;
    if(m==0 || n==0 || k==0) begin error<=1;done<=1; end
    else busy<=1;
   end
  end else begin
   cycles<=cycles+1;
   if(result_valid) begin
    if(result_ready) begin
     result_valid<=0;acc<=0;pos<=0;
     if(col==cols-1) begin
      col<=0;row<=row+1;row_base<=row_base+depth;a_addr<=row_base+depth;b_addr<=0;
      if(row==rows-1) begin busy<=0;done<=1;end
     end else begin col<=col+1;a_addr<=row_base;b_addr<=col+1;end
     result_index<=result_index+1;
    end
   end else if(operands_valid) begin
    acc<=sum;
    if(pos==depth-1) begin result<=sum;result_valid<=1;end
    else begin pos<=pos+1;a_addr<=a_addr+1;b_addr<=b_addr+cols;end
   end
  end
 end
end
endmodule
