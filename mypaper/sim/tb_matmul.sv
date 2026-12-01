`timescale 1ns/1ps
module tb_matmul;
reg clk=0; always #5 clk=~clk;
reg rstn=0,start=0,ready=0;
reg [15:0] m=0,n=0,k=0;
wire busy,done,valid,error;
wire [31:0] aa,ba,idx;
wire signed [31:0] result;
wire [63:0] cycles;
reg signed [7:0] a,b;
integer mode=0,tick=0,seen=0,i,j,p;
reg stalled=0,no_stalls=0;
reg [31:0] held_result,held_index;
longint signed expected;
function automatic integer av(input integer x);
 case(mode) 0: av=0; 1: av=-128; 2: av=127; 4: av=((x*17)%256)-128; default: av=((x*17+3)%256)-128; endcase
endfunction
function automatic integer bv(input integer x);
 case(mode) 0: bv=127; 1: bv=-128; 2: bv=-128; 4: bv=((x*29)%256)-128; default: bv=((x*29+11)%256)-128; endcase
endfunction
always @* begin a=av(aa); b=bv(ba); end
matmul_serial dut(clk,rstn,start,m,n,k,a,b,aa,ba,busy,done,error,result,idx,valid,ready,cycles);
always @(negedge clk) begin tick=tick+1; ready=no_stalls || (tick%7!=0 && tick%7!=1); end
always @(posedge clk) if(rstn && valid && ready) begin
 expected=0;
 for(integer q=0;q<k;q=q+1) expected=expected+av((seen/n)*k+q)*bv(q*n+seen%n);
 if(idx!==seen || $signed(result)!==expected) $fatal(1,"Mismatch idx=%d got=%d expected=%d",idx,result,expected);
 seen=seen+1;
end
always @(posedge clk) begin
 if(!rstn) stalled<=0;
 else begin
  if(stalled && (!valid || result!==held_result || idx!==held_index)) $fatal(1,"output changed under stall");
  stalled<=valid && !ready;held_result<=result;held_index<=idx;
 end
end
task automatic run_case(input integer mm,nn,kk,kind);
 begin
 @(negedge clk); m=mm;n=nn;k=kk;mode=kind;seen=0;start=1;
 @(negedge clk);start=0;
 wait(done); @(negedge clk);
 if(error || seen!=mm*nn) $fatal(1,"completion count");
 $display("CASE M=%0d N=%0d K=%0d mode=%0d cycles=%0d PASS",mm,nn,kk,kind,cycles);
 end
endtask
initial begin
 repeat(4) @(negedge clk);rstn=1;
 run_case(1,1,1,0);run_case(3,5,7,1);run_case(5,3,17,2);run_case(17,19,33,3);
 run_case(197,197,64,3);
 run_case(1,1,65535,1);
 no_stalls=1;
 run_case(4,4,8,4);run_case(8,8,16,4);
 @(negedge clk);m=0;start=1; @(negedge clk);start=0;
 if(!error || busy) $fatal(1,"invalid dimensions accepted");
 $display("MATMUL_ALL_PASS");$finish;
end
initial begin #100000000; $fatal(1,"timeout");end
endmodule
