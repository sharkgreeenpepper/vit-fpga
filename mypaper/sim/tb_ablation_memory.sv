`timescale 1ns/1ps
// Three-way ablation under identical operand_memory_model:
// 1) Uncached 1-MAC serial (matmul_serial_wait, 1B requests, 2*M*N*K bytes)
// 2) Cached+packed 1-MAC serial (matmul_serial_cached, P-packed requests, M*K+K*N bytes)
// 3) Cached+packed P^2-MAC HG-PIPE (hg_top, P-packed requests, M*K+K*N bytes)
module tb_ablation_memory;
 parameter M=4, K=8, N=4, P=2, BW=2, LATENCY=1;
 reg clk=0; always #5 clk=~clk;
 reg rstn=0, start=0, mem_enable=0;
 always @(posedge clk) if(!rstn) mem_enable<=0; else if(start) mem_enable<=1;

 // 1) Uncached serial
 wire [31:0] aa, ba, si;
 wire signed [31:0] sc;
 wire sb, sd, se, sv;
 wire [63:0] unused_s_cycles;
 wire [7:0] sa, sw;
 wire sav, sbv;
 wire take_s = sb && !sv && sav && sbv;
 integer sbytes, sservice;
 integer swait = 0;

 // 2) Cached+packed 1-MAC serial
 wire [8*P-1:0] cad;
 wire [8*P*P-1:0] cbd;
 wire [32*P-1:0] ccd;
 wire cav, cbv, car, cbr, ccv, cbusy, cdone;
 wire [63:0] unused_c_cycles;
 integer cbytes, cservice;

 // 3) HG-PIPE P=2 (4-MAC)
 wire [8*P-1:0] had;
 wire [8*P*P-1:0] hbd;
 wire [32*P-1:0] hcd;
 wire hav, hbv, har, hbr, hcw, hd, hi, hr;
 integer hbytes, hservice;

 integer tick=0, begin_tick=-1;
 integer serial_end=-1, cached_end=-1, hg_end=-1;
 integer ss=0, cs=0, hs=0;
 integer cac=0, cbc=0, hac=0, hbc=0;

 function automatic integer av(input integer x); av=(x*17%256)-128; endfunction
 function automatic integer bv(input integer x); bv=(x*29%256)-128; endfunction
 function automatic integer gold(input integer index);
  integer sum;
  begin
   sum=0;
   for(integer q=0; q<K; q=q+1) sum = sum + av((index/N)*K+q) * bv(q*N+index%N);
   gold = sum;
  end
 endfunction

 matmul_serial_wait serial(clk,rstn,start,take_s,16'(M),16'(N),16'(K),sa,sw,aa,ba,sb,sd,se,sc,si,sv,1'b1,unused_s_cycles);
 operand_memory_model #(.M(M),.K(K),.N(N),.P(1),.SERIAL(1),.BW(BW),.LATENCY(LATENCY)) sm(clk,rstn,sb && !sv,aa,ba,take_s,take_s,sa,sw,sav,sbv,sbytes,sservice);

 matmul_serial_cached #(.M(M),.K(K),.N(N),.P(P)) cached(clk,rstn,start,cad,cav,car,cbd,cbv,cbr,ccd,ccv,1'b1,cbusy,cdone,unused_c_cycles);
 operand_memory_model #(.M(M),.K(K),.N(N),.P(P),.SERIAL(0),.BW(BW),.LATENCY(LATENCY)) cm(clk,rstn,mem_enable,32'b0,32'b0,car,cbr,cad,cbd,cav,cbv,cbytes,cservice);

 hg_top hg(clk,!rstn,start,hd,hi,hr,had,hav,har,hbd,hbv,hbr,hcd,1'b1,hcw);
 operand_memory_model #(.M(M),.K(K),.N(N),.P(P),.SERIAL(0),.BW(BW),.LATENCY(LATENCY)) hm(clk,rstn,mem_enable,32'b0,32'b0,har,hbr,had,hbd,hav,hbv,hbytes,hservice);

 always @(posedge clk) begin
  tick = tick + 1;
  if (rstn) begin
   if (start) begin_tick = tick;
   if (sb && !sv && !take_s) swait = swait + 1;
   if (car && cav) cac <= cac + 1;
   if (cbr && cbv) cbc <= cbc + 1;
   if (har && hav) hac <= hac + 1;
   if (hbr && hbv) hbc <= hbc + 1;

   if (sv) begin
    if (si !== ss || sc !== gold(ss)) $fatal(1, "serial mismatch %0d", ss);
    ss = ss + 1;
    if (ss == M*N) serial_end = tick;
   end
   if (ccv) begin
    for (integer y=0; y<P; y=y+1)
     if ($signed(ccd[y*32 +: 32]) !== gold(cs*P + y))
      $fatal(1, "cached mismatch %0d got=%0d expected=%0d", cs*P+y, $signed(ccd[y*32 +: 32]), gold(cs*P+y));
    cs = cs + 1;
    if (cs == M*N/P) cached_end = tick;
   end
   if (hcw) begin
    for (integer y=0; y<P; y=y+1)
     if ($signed(hcd[y*32 +: 32]) !== gold(hs*P + y))
      $fatal(1, "hg mismatch %0d got=%0d expected=%0d", hs*P+y, $signed(hcd[y*32 +: 32]), gold(hs*P+y));
    hs = hs + 1;
    if (hs == M*N/P) hg_end = tick;
   end
  end
 end

 initial begin
  repeat(4) @(negedge clk); rstn = 1;
  @(negedge clk); start = 1; @(negedge clk); start = 0;
  wait(serial_end >= 0 && cached_end >= 0 && hg_end >= 0);
  @(negedge clk);
  if (cac != M*K/P || cbc != N*K/(P*P)) $fatal(1, "cached packet count mismatch");
  if (hac != M*K/P || hbc != N*K/(P*P) || se) $fatal(1, "hg/serial count/error");
  if (sbytes != 2*M*N*K || cbytes != M*K+K*N || hbytes != M*K+K*N) $fatal(1, "byte count mismatch");
  $display("ABLATION_PASS M=%0d K=%0d N=%0d P=%0d BW=%0d LAT=%0d serial=%0d cached1mac=%0d hg4mac=%0d sbytes=%0d cbytes=%0d hbytes=%0d",
           M, K, N, P, BW, LATENCY,
           serial_end - begin_tick, cached_end - begin_tick, hg_end - begin_tick,
           sbytes, cbytes, hbytes);
  $finish;
 end
 initial begin #1000000; $fatal(1, "timeout"); end
endmodule
