`timescale 1ns/1ps
module tb_memory_compare;
parameter M=4,K=8,N=4,P=2,BW=2,LATENCY=1;
reg clk=0;always #5 clk=~clk;
reg rstn=0,start=0;
reg mem_enable=0;
always @(posedge clk) if(!rstn)mem_enable<=0;else if(start)mem_enable<=1;
wire [31:0] aa,ba,si;
wire signed [31:0] sc;
wire sb,sd,se,sv;
wire [63:0] unused_cycles;
wire [7:0] sa,sw; wire sav,sbv,hav,hbv; wire take_s=sb && !sv && sav && sbv; integer sbytes,hbytes,sservice,hservice; integer swait=0;
integer tick=0,begin_tick=-1,serial_end=-1,hg_end=-1,ac=0,bc=0,hc=0,ss=0;
wire [8*P-1:0] ad;
wire [8*P*P-1:0] bd;
wire [32*P-1:0] cd;
wire ar,br,cw,hd,hi,hr;
function automatic integer av(input integer x); av=(x*17%256)-128;endfunction
function automatic integer bv(input integer x); bv=(x*29%256)-128;endfunction
function automatic integer gold(input integer index);
 integer sum;begin sum=0;for(integer q=0;q<K;q=q+1)sum=sum+av((index/N)*K+q)*bv(q*N+index%N);gold=sum;end
endfunction
matmul_serial_wait serial(clk,rstn,start,take_s,16'(M),16'(N),16'(K),sa,sw,aa,ba,sb,sd,se,sc,si,sv,1'b1,unused_cycles);
hg_top hg(clk,!rstn,start,hd,hi,hr,ad,hav,ar,bd,hbv,br,cd,1'b1,cw);
operand_memory_model #(.M(M),.K(K),.N(N),.P(1),.SERIAL(1),.BW(BW),.LATENCY(LATENCY)) sm(clk,rstn,sb && !sv,aa,ba,take_s,take_s,sa,sw,sav,sbv,sbytes,sservice);
operand_memory_model #(.M(M),.K(K),.N(N),.P(P),.SERIAL(0),.BW(BW),.LATENCY(LATENCY)) hm(clk,rstn,mem_enable,32'b0,32'b0,ar,br,ad,bd,hav,hbv,hbytes,hservice);
always @(posedge clk) begin
 tick=tick+1;
 if(rstn) begin
  if(start) begin_tick=tick; if(sb && !sv && !take_s)swait=swait+1;
  if(ar && hav) ac<=ac+1;
  if(br && hbv) bc<=bc+1;
  if(sv) begin
   if(si!==ss || sc!==gold(ss))$fatal(1,"serial mismatch %d",ss);
   ss=ss+1;if(ss==M*N)serial_end=tick;
  end
  if(cw) begin
   for(integer y=0;y<P;y=y+1)if($signed(cd[y*32+:32])!==gold(hc*P+y))$fatal(1,"hg mismatch %d got=%d expected=%d ac=%d bc=%d",hc*P+y,$signed(cd[y*32+:32]),gold(hc*P+y),ac,bc);
   hc=hc+1;if(hc==M*N/P)hg_end=tick;
  end
 end
end
initial begin
 repeat(4)@(negedge clk);rstn=1;
 @(negedge clk);start=1;@(negedge clk);start=0;
 wait(serial_end>=0 && hg_end>=0);@(negedge clk);
 if(ac!=M*K/P || bc!=N*K/(P*P) || se)$fatal(1,"count/error");
 if(sbytes!=2*M*N*K || hbytes!=M*K+K*N)$fatal(1,"byte count");
 $display("MEMORY_PASS BW=%0d LAT=%0d sbytes=%0d hbytes=%0d swait=%0d sservice=%0d hservice=%0d",BW,LATENCY,sbytes,hbytes,swait,sservice,hservice);
 $display("COMPARE_PASS M=%0d K=%0d N=%0d P=%0d serial=%0d hg=%0d",M,K,N,P,serial_end-begin_tick,hg_end-begin_tick);$finish;
end
initial begin #1000000;$fatal(1,"timeout");end
endmodule
