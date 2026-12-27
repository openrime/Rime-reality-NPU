`timescale 1ns/1ps
module opennpu_record_ports #(
    parameter integer STRIP_LEGACY    = 1,
    parameter integer ENABLE_M1_FOLD  = 1,
    parameter integer ENABLE_ASIC_EXT = 0
) (
    input wire [511:0] record_data,
    output reg valid
);
    wire [1:0] engine = record_data[57:56];
    wire [31:0] opcode = record_data[95:64];
    wire [31:0] flags = record_data[127:96];
    wire [3:0] read_groups = record_data[51:48];
    wire [3:0] write_groups = record_data[55:52];
    wire [3:0] pe_a = flags[0] ? 4'b1000 : 4'b0100;
    wire [3:0] pe_b = flags[1] ? 4'b0010 : 4'b0001;
    wire [3:0] pe_c = flags[2] ? 4'b1000 : 4'b0100;
    wire [3:0] dma_group = 4'b0001 << flags[1:0];

    wire [15:0] op22_cfg16  = flags[17:2];
    wire [2:0]  op22_tgt    = op22_cfg16[2:0];
    wire [2:0]  op22_lens   = op22_cfg16[5:3];
    wire [2:0]  op22_sfmt   = op22_cfg16[8:6];
    wire [2:0]  op22_dfmt   = op22_cfg16[11:9];
    wire        op22_wr_oc  = op22_cfg16[13];
    wire        op22_wr_ddr = op22_cfg16[14];
    wire [3:0]  op22_views  = flags[21:18];
    wire        op22_ports_valid = (flags[31:23] == 9'd0) &&
                                   (record_data[511:448] == 64'd0) &&
                                   (record_data[447:433] == 15'd0) &&
                                   (op22_tgt <= 3'd3) &&
                                   (op22_lens != 3'd5) && (op22_lens != 3'd7) &&
                                   !((op22_lens == 3'd2) && (op22_tgt != 3'd3)) &&
                                   (op22_sfmt <= 3'd1) &&
                                   (op22_dfmt <= 3'd2) &&
                                   (op22_wr_oc || op22_wr_ddr) &&
                                   (op22_views >= 4'd1) && (op22_views <= 4'd8) &&
                                   ((op22_tgt == 3'd1) || (op22_views == 4'd1)) &&
                                   (op22_wr_oc ? ((read_groups == 4'd0) && (write_groups == dma_group))
                                               : ((read_groups == 4'd0) && (write_groups == 4'd0) && (flags[1:0] == 2'd0)));

    // morph_mode==1 (flags[9:8]==2'd1), K32 (flags[13:12]==2'd1), and reserved flags[6:5]==2'b00.
    wire pe_fold_ok     = !flags[7] || ((ENABLE_M1_FOLD != 0) &&
                          flags[11] && flags[4] && !flags[10] &&
                          (flags[9:8] == 2'd1) && (flags[13:12] == 2'd1));
    wire pe_morph_valid = (flags[31:14]==0) && (flags[6:5]==2'b00) &&
                          (flags[9:8]!=2'd3) && (flags[13:12]!=2'd3) &&
                          !(flags[10] && (flags[11] || flags[4])) &&
                          (flags[11] == flags[4]) &&
                          (!flags[11] || flags[13:12]==2'd1) &&
                          (!flags[10] || !flags[3]) &&
                          pe_fold_ok;

    always @* begin
        valid = 0;
        case (engine)
            0: valid = opcode==2 &&
                       ((flags[13:8]==6'd0) ? ((STRIP_LEGACY == 0) && (flags[31:5]==0)) : pe_morph_valid) &&
                       record_data[511:320]==0 &&
                       read_groups==(pe_a | pe_b) && write_groups==pe_c;
            1: begin
                if (STRIP_LEGACY == 0) begin
                    valid = ((opcode==3 && flags[31:3]==0 && flags[2:1]!=2'b11) ||
                             (opcode==6 && flags[31:5]==0 && flags[4]==flags[3] && flags[2:1]==2'b11) ||
                             (opcode==13 && flags[31:8]==0 && (flags[5] || flags[7:6]==0)) ||
                             (opcode==14 && flags[31:6]==0 &&
                              (flags[5] ? (flags[4:2]<3 || (flags[4:2]==4 && flags[1]) || flags[4:2]==5) :
                                          (flags[4:2]<4 || (flags[4:2]==4 && flags[1]) || flags[4:2]==5))) ||
                             (opcode==15 && flags[31:7]==0)) &&
                            record_data[511:384]==0 &&
                            read_groups==pe_a && write_groups==pe_a;
                end else begin
                    valid = 1'b0;
                end
            end
            2: valid = (flags[4] ? (((STRIP_LEGACY == 0) && opcode==4 && flags[2] && flags[31:5]==0 && record_data[511:384]==0) ||
                                    (opcode==17 && flags[31:5]==0 && record_data[511:320]==0)) :
                                     flags[31:4]==0 && record_data[511:320]==0) &&
                       (record_data[255:224]!=0 || record_data[319:256]==0) &&
                       ((opcode==4 && read_groups==0 && write_groups==dma_group &&
                         ((STRIP_LEGACY == 0) ? (!flags[2] || (!flags[1] && !flags[3])) : !flags[2])) ||
                        (opcode==5 && flags[3:2]==0 && read_groups==dma_group && write_groups==0) ||
                        (opcode==17 && !flags[3] && read_groups==pe_c && write_groups==dma_group));
            default: valid = 0;
        endcase
        if (STRIP_LEGACY == 0) begin
            if (engine==1 && opcode==15 && flags[7])
                valid = flags[31:9]==0 && (flags[8] ? record_data[511:419]==0 : record_data[511:416]==0) &&
                        read_groups==pe_a && write_groups==pe_a;
            if (engine==1 && opcode==12)
                valid = flags[31:2]==0 && record_data[511:224]==0 &&
                        read_groups==pe_a && write_groups==pe_a;
            if (engine==1 && opcode==13 && flags[8])
                valid = (flags[9] ? (flags[31:10]==0 && flags[7:5]==3'b000 && flags[2]) :
                                    (flags[31:9]==0 && flags[7:1]==7'b0001110)) &&
                        record_data[511:448]==0 &&
                        read_groups==pe_a && write_groups==pe_a;
            if (engine==1 && opcode==19)
                valid = flags[31:1]==0 && record_data[511:416]==0 &&
                        read_groups==pe_a && write_groups==pe_a;
            if (engine==1 && opcode==16)
                valid = flags[31:3]==0 && record_data[511:416]==0 &&
                        read_groups==pe_a && write_groups==pe_a;
            if (engine==1 && opcode==11)
                valid = flags[31:1]==0 && record_data[511:480]==0 &&
                        read_groups==pe_a && write_groups==pe_a;
            if (engine==1 && opcode==14 && record_data[383:352]!=0)
                valid = 0;
        end
        // Pure X->W 16x16 dynamic layout transpose mover (0 DSP / 0 BRAM; retained in STRIP_LEGACY=1)
        if (engine==1 && opcode==18)
            valid = flags[31:4]==0 && (!flags[3] || flags[2]) && record_data[511:320]==0 &&
                    read_groups==pe_a && write_groups==pe_b;
        if (engine==2 && opcode==4 && flags[7])
            valid = flags[31:10]==0 && flags[6:2]==0 && !(flags[8] && flags[9]) &&
                    read_groups==0 && write_groups==dma_group;
        if (engine==2 && opcode==20)
            valid = flags[31:2]==0 && record_data[511:256]==0 &&
                    read_groups==4'd0 && write_groups==4'd0;
        if ((ENABLE_ASIC_EXT != 0) && engine==2 && opcode==22)
            valid = op22_ports_valid;
        if (engine==1 && opcode==21)
            valid = flags[31:24]==0 && !flags[1] &&
                    flags[9:7]>=3'd1 && flags[9:7]<=3'd3 &&
                    read_groups==pe_a && write_groups==pe_a;
    end
endmodule
