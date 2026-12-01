`timescale 1ns/1ps
module tb_axis_loopback;
reg clk=0; always #5 clk=~clk;
reg rstn=0;
reg [31:0] s_data=0;
reg [3:0] s_keep=0;
reg s_last=0,s_valid=0,m_ready=0;
wire s_ready,m_valid,m_last;
wire [31:0] m_data;
wire [3:0] m_keep;
integer sent=0,received=0,cycle=0;
axis_loopback dut(clk,rstn,s_data,s_keep,s_last,s_valid,s_ready,m_data,m_keep,m_last,m_valid,m_ready);
initial begin repeat(4) @(negedge clk); rstn=1; end
always @(negedge clk) if(rstn) begin
 s_valid=(sent<256); s_data=sent; s_keep=(sent%16); s_last=(sent%17==16);
 m_ready=(cycle%7>=3); cycle=cycle+1;
end
always @(posedge clk) if(rstn) begin
 if(s_valid && s_ready) sent=sent+1;
 if(m_valid && m_ready) begin
  if(m_data !== received || m_keep !== (received%16) || m_last !== (received%17==16)) $fatal(1,"Mismatch %d",received);
  received=received+1;
 end
 if(received==256) begin $display("PASS: 256 AXIS beats under backpressure"); $finish; end
end
initial begin #50000; $fatal(1,"Timeout"); end
endmodule
