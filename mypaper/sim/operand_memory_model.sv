// Behavioral, single-outstanding shared A/B read server. NOT DDR/BRAM RTL.
// Each packet costs LATENCY + ceil(packet_bytes/BW) cycles plus dispatch.
module operand_memory_model #(
 parameter M=4,K=8,N=4,P=2,SERIAL=0,BW=2,LATENCY=1
)(input wire clk,rstn,enable,
 input wire [31:0] a_addr,b_addr,
 input wire a_take,b_take,
 output reg [8*P-1:0] a_data,
 output reg [8*P*P-1:0] b_data,
 output reg a_valid,b_valid,
 output integer bytes_read,service_cycles);
localparam AB=SERIAL?1:P, BB=SERIAL?1:P*P;
integer ac=0,bc=0,left=0,which=0,next_kind=0,saved_addr=0;
reg active=0;
function automatic integer av(input integer x);av=(x*17%256)-128;endfunction
function automatic integer bv(input integer x);bv=(x*29%256)-128;endfunction
initial begin if(BW<1 || LATENCY<1)$fatal(1,"invalid memory model configuration");end
always @(posedge clk) begin
 if(!rstn) begin
  a_valid<=0;b_valid<=0;a_data<=0;b_data<=0;
  ac<=0;bc<=0;active<=0;bytes_read<=0;service_cycles<=0;next_kind<=0;
 end else begin
  if(a_take && a_valid)begin a_valid<=0;ac<=ac+1;end
  if(b_take && b_valid)begin b_valid<=0;bc<=bc+1;end
  if(active)begin
   service_cycles<=service_cycles+1;
   if(left==1)begin
    active<=0;
    if(which==0)begin
     for(integer x=0;x<AB;x=x+1)a_data[8*x+:8]<=av(saved_addr+x);
     a_valid<=1;bytes_read<=bytes_read+AB;
    end else begin
     for(integer y=0;y<(SERIAL?1:P);y=y+1)for(integer x=0;x<(SERIAL?1:P);x=x+1)
      b_data[8*(y*(SERIAL?1:P)+x)+:8]<=bv(SERIAL?saved_addr:((saved_addr%(K/P))*P+x)*N+(saved_addr/(K/P))*P+y);
     b_valid<=1;bytes_read<=bytes_read+BB;
    end
   end else left<=left-1;
  end else if(enable)begin
   if(!a_valid && (SERIAL || ac<M*K/P) && (next_kind==0 || b_valid || (!SERIAL && bc>=N*K/(P*P))))begin
    active<=1;which<=0;left<=LATENCY+(AB+BW-1)/BW;saved_addr<=SERIAL?a_addr:ac*P;next_kind<=1;
   end else if(!b_valid && (SERIAL || bc<N*K/(P*P)))begin
    active<=1;which<=1;left<=LATENCY+(BB+BW-1)/BW;saved_addr<=SERIAL?b_addr:bc;next_kind<=0;
   end
  end
 end
end
endmodule
