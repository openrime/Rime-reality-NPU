`timescale 1ns/1ps
module opennpu_axil_control #(
    parameter integer MAX_BURST_BEATS=128,
    parameter integer TABLE_VERSION=1,
    parameter integer SRAM_BYTES=1048576
) (
    input wire clk,rst_n,
    input wire [11:0] s_axi_awaddr,s_axi_araddr,
    input wire [2:0] s_axi_awprot,s_axi_arprot,
    input wire s_axi_awvalid,s_axi_wvalid,s_axi_bready,s_axi_arvalid,s_axi_rready,
    input wire [31:0] s_axi_wdata,
    input wire [3:0] s_axi_wstrb,
    output wire s_axi_awready,s_axi_wready,s_axi_arready,
    output reg s_axi_bvalid,s_axi_rvalid,
    output reg [1:0] s_axi_bresp,s_axi_rresp,
    output reg [31:0] s_axi_rdata,
    output wire task_valid,input wire task_ready,
    output reg [31:0] task_table_address,task_page_count,
    output reg [15:0] task_tag,
    input wire busy,done_valid,fatal,
    output wire done_ready,
    input wire [15:0] done_tag,done_status,
    input wire [31:0] pages_completed,page_index,program_writes,
    input wire [63:0] task_cycles,fetch_bytes,
    input wire [31:0] first_err_diag,
    output wire irq
);
    localparam [1:0] OKAY=2'b00, SLVERR=2'b10;
    reg address_held,data_held,start_pending,ack_pending,rejected;
    reg [11:0] write_address;
    reg [31:0] write_data;
    reg [3:0] write_strobes;
    wire [31:0] write_mask={{8{write_strobes[3]}},{8{write_strobes[2]}},
                            {8{write_strobes[1]}},{8{write_strobes[0]}}};
    wire [31:0] control=write_data&write_mask;
    wire [63:0] table_end={32'd0,task_table_address}+({32'd0,task_page_count}<<7);
    wire valid_task=task_page_count!=0&&task_table_address[5:0]==0&&
                    table_end<=64'h100000000;
    wire locked=busy||done_valid||fatal||start_pending||ack_pending;
    assign s_axi_awready=rst_n&&!address_held&&!s_axi_bvalid;
    assign s_axi_wready=rst_n&&!data_held&&!s_axi_bvalid;
    assign s_axi_arready=rst_n&&!s_axi_rvalid;
    assign task_valid=rst_n&&start_pending;
    assign done_ready=rst_n&&ack_pending;
    assign irq=rst_n&&(done_valid||fatal);

    always @(posedge clk) begin
        if(!rst_n) begin
            address_held<=0;data_held<=0;start_pending<=0;ack_pending<=0;rejected<=0;
            write_address<=0;write_data<=0;write_strobes<=0;
            task_table_address<=0;task_page_count<=0;task_tag<=0;
            s_axi_bvalid<=0;s_axi_bresp<=OKAY;s_axi_rvalid<=0;s_axi_rresp<=OKAY;s_axi_rdata<=0;
        end else begin
            if(task_valid&&task_ready)start_pending<=0;
            if(done_ready&&done_valid)ack_pending<=0;
            if(s_axi_bvalid&&s_axi_bready)s_axi_bvalid<=0;
            if(s_axi_rvalid&&s_axi_rready)s_axi_rvalid<=0;
            if(s_axi_awvalid&&s_axi_awready)begin
                address_held<=1;write_address<=s_axi_awaddr;
            end
            if(s_axi_wvalid&&s_axi_wready)begin
                data_held<=1;write_data<=s_axi_wdata;write_strobes<=s_axi_wstrb;
            end
            if(address_held&&data_held&&!s_axi_bvalid)begin
                address_held<=0;data_held<=0;s_axi_bvalid<=1;s_axi_bresp<=OKAY;
                case(write_address)
                    12'h000:begin
                        if(control==32'd1&&!locked&&valid_task)begin
                            start_pending<=1;rejected<=0;
                        end else if(control==32'd2&&done_valid&&!fatal&&!ack_pending)begin
                            ack_pending<=1;rejected<=0;
                        end else if(control!=0)begin
                            s_axi_bresp<=SLVERR;rejected<=1;
                        end
                    end
                    12'h030,12'h034,12'h038:begin
                        if(locked||(write_address==12'h038&&control[31:16]!=0))begin
                            s_axi_bresp<=SLVERR;rejected<=1;
                        end else case(write_address)
                            12'h030:task_table_address<=(task_table_address&~write_mask)|control;
                            12'h034:task_page_count<=(task_page_count&~write_mask)|control;
                            default:task_tag<=(task_tag&~write_mask[15:0])|control[15:0];
                        endcase
                    end
                    default:begin s_axi_bresp<=SLVERR;rejected<=1;end
                endcase
            end
            if(s_axi_arvalid&&s_axi_arready)begin
                s_axi_rvalid<=1;s_axi_rresp<=OKAY;
                case(s_axi_araddr)
                    12'h004:s_axi_rdata<={27'd0,ack_pending,rejected,fatal,done_valid,(busy||start_pending)};
                    12'h008:s_axi_rdata<={16'd0,done_tag};
                    12'h00c:s_axi_rdata<={16'd0,done_status};
                    12'h010:s_axi_rdata<={31'd0,fatal};
                    /* OpenNPU v1.0 Wire-ABI hardware constant */ // OPENNPU_HW_ID_CORE
                    12'h014:s_axi_rdata<=32'h4e315042;
                    12'h018:s_axi_rdata<=32'(TABLE_VERSION);
                    12'h01c:s_axi_rdata<=32'd256;
                    12'h020:s_axi_rdata<=page_index;
                    12'h024:s_axi_rdata<=pages_completed;
                    12'h028:s_axi_rdata<=program_writes;
                    12'h02c:s_axi_rdata<=32'(SRAM_BYTES);
                    12'h030:s_axi_rdata<=task_table_address;
                    12'h034:s_axi_rdata<=task_page_count;
                    12'h038:s_axi_rdata<={16'd0,task_tag};
                    12'h080:s_axi_rdata<=task_cycles[31:0];
                    12'h084:s_axi_rdata<=task_cycles[63:32];
                    12'h088:s_axi_rdata<=32'h3; // DDR paging, post-drain EOS
                    12'h08c:s_axi_rdata<=32'(MAX_BURST_BEATS);
                    12'h090:s_axi_rdata<=fetch_bytes[31:0];
                    12'h094:s_axi_rdata<=fetch_bytes[63:32];
                    12'h098:s_axi_rdata<=first_err_diag;
                    default:begin s_axi_rdata<=0;s_axi_rresp<=SLVERR;end
                endcase
            end
        end
    end
endmodule
