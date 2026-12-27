`timescale 1ns/1ps
module tb_opennpu_top #(
    parameter MEM_WORDS       = 16384,
    parameter MAX_CYCLES      = 60000,
    parameter STRIP_LEGACY = 1,
    parameter IMEM_DEPTH      = 256
);
    reg clk=0, mat_clk=0, rst_n=0;
    always #5 clk=~clk;
    always #2.5 mat_clk=~mat_clk;
    reg [11:0] s_axi_awaddr=0, s_axi_araddr=0;
    reg [31:0] s_axi_wdata=0;
    reg s_axi_awvalid=0, s_axi_wvalid=0, s_axi_bready=0, s_axi_arvalid=0, s_axi_rready=0;
    wire s_axi_awready, s_axi_wready, s_axi_bvalid, s_axi_arready, s_axi_rvalid, irq;
    wire [1:0] s_axi_bresp, s_axi_rresp;
    wire [31:0] s_axi_rdata;

    wire [127:0] awaddr;
    wire [31:0]  awlen;
    wire [3:0]   awvalid, wvalid, wlast, bready;
    wire [511:0] wdata_axi;
    wire [63:0]  wstrb_axi;
    reg  [3:0]   awready=0, wready=0, bvalid=0;
    reg  [7:0]   bresp=0;

    localparam integer N_RD_PORTS = 6;
    wire [N_RD_PORTS*32-1:0]  araddr;
    wire [N_RD_PORTS*8-1:0]   arlen;
    wire [N_RD_PORTS-1:0]     arvalid, rready;
    reg  [N_RD_PORTS-1:0]     arready=0, rvalid=0, rlast=0;
    reg  [N_RD_PORTS*128-1:0] hp_data=0;

    opennpu_core #(
        .MAX_BURST_BEATS(16),
        .STRIP_LEGACY(STRIP_LEGACY),
        .IMEM_DEPTH(IMEM_DEPTH),
        .N_AXI_RD_PORTS(N_RD_PORTS)
    ) dut (
        .s_axi_awprot(3'd0), .s_axi_arprot(3'd0), .s_axi_wstrb(4'hf),
        .rresp({(N_RD_PORTS*2){1'b0}}), .rid({(N_RD_PORTS*4){1'b0}}), .bid(16'd0),
        .ext_pano_cmd_valid(), .ext_pano_cmd_ready(1'b0), .ext_pano_cmd_payload(),
        .ext_pano_done_valid(1'b0), .ext_pano_done_error(1'b0), .ext_pano_done_ready(),
        .ext_pano_wr_valid(1'b0), .ext_pano_wr_ready(),
        .ext_pano_wr_addr(24'd0), .ext_pano_wr_data(256'd0),
        .*);

    reg [127:0] memory[0:MEM_WORDS-1], expected[0:MEM_WORDS-1];

    // 8-deep AR FIFO per read port (HP0..HP3 + HPC0..HPC1)
    localparam integer MAX_SLOTS=16;
    integer r_delay=0,b_delay=0,slot_limit=8,stall_beats=0;
    integer ar_due[0:N_RD_PORTS-1][0:MAX_SLOTS-1], b_due[0:3][0:MAX_SLOTS-1];
    integer b_head[0:3], b_tail[0:3];
    integer reads_issued[0:N_RD_PORTS-1], peak_reads[0:N_RD_PORTS-1], peak_writes[0:3];
    integer read_cold[0:N_RD_PORTS-1], read_held[0:N_RD_PORTS-1], write_held[0:3];
    integer fetch_busy_clocks=0,fetch_header_clocks=0,fetch_data_beats=0;
    integer ar_q_left[0:N_RD_PORTS-1][0:MAX_SLOTS-1], ar_q_idx[0:N_RD_PORTS-1][0:MAX_SLOTS-1];
    integer ar_q_head[0:N_RD_PORTS-1], ar_q_tail[0:N_RD_PORTS-1], ar_q_cnt[0:N_RD_PORTS-1];

    // 4-port pipelined AW/W/B queues (HP0..HP3)
    integer aw_q_left[0:3][0:MAX_SLOTS-1], aw_q_idx[0:3][0:MAX_SLOTS-1];
    integer aw_q_head[0:3], aw_q_tail[0:3], aw_q_cnt[0:3];
    integer b_pending[0:3];
    integer w_q_cnt[0:3];
    reg [127:0] w_q_data[0:3][0:255];
    reg         w_q_last[0:3][0:255];

    bit serial_service;
    reg [N_RD_PORTS-1:0] returned;
    integer cycles=0, pe=0, comp=0, dma=0, triple=0, pe_comp=0;
    integer hp_read_beats=0, hp_return_ports=N_RD_PORTS, hp_cursor=0, wr_cursor=0;
    integer pack_rd=0, pack_wr=0, pack_cycles=0, pack_pe=0;
    bit check_pack, check_stores, engine_trace;
    integer pe_dma=0, comp_dma=0;
    integer aw_count=0, b_count=0, written=0;
    integer hp_reads[0:N_RD_PORTS-1], hp_writes[0:3];
    integer inject_b=0, expected_status=0;
    integer dpb1_4way_cmds=0, morph_pe_cycles=0, vpu_cycles=0;
    integer vpu_dual_issues=0, vpu_insts=0, vpu_run_cycles=0, vpu_lvt_dual_wbs=0, morph_mat_cycles=0;
    integer vpu_lfolds=0, vpu_chain_vecs=0;

    always @(posedge mat_clk) begin
        if (rst_n && dut.morph_pe_fire) morph_mat_cycles++;
    end

    wire pe_fire = dut.legacy_pe_fire || dut.morph_pe_fire;
    wire comp_fire = dut.obs_leg_comp_fire || dut.vpu_math_fire;
    integer comp_math=0, pe_comp_math=0, comp_math_dma=0, triple_math=0;
    integer exp_requests=0, reciprocal_requests=0, rsqrt_requests=0, erf_requests=0;
    wire [3:0] exp_take = dut.obs_exp_take;
    wire reciprocal_take = dut.obs_rec_take;
    wire rsqrt_take = dut.obs_rsqrt_take;
    wire erf_take = dut.obs_erf_take;
    wire comp_math_fire = comp_fire || (|exp_take) || reciprocal_take || rsqrt_take || erf_take;
    wire dma_fire=(!dut.fetch_owner && (|(rvalid & rready))) || (|(wvalid & wready));

    always @(posedge clk) begin
        cycles++;
        if (cycles>MAX_CYCLES) $fatal(1,"Grouped task did not finish");
        returned=rvalid & rready;
        if (rst_n && dut.dma.reader.start_valid && dut.dma.reader.start_ready &&
            dut.dma.reader.compressed_cmd && dut.dma.reader.dpb1_4way)
            dpb1_4way_cmds++;

        for (integer p=0;p<N_RD_PORTS;p++) begin
            if (!rst_n) begin
                ar_q_head[p]=0; ar_q_tail[p]=0; ar_q_cnt[p]=0;
                reads_issued[p]=0; peak_reads[p]=0;
                read_cold[p]=0; read_held[p]=0; hp_reads[p]=0;
            end else begin
                if(ar_q_cnt[p]>0 && cycles<ar_due[p][ar_q_head[p]]) read_cold[p]++;
                if(rvalid[p] && !rready[p]) read_held[p]++;
                if (returned[p]) begin
                    hp_reads[p]++;
                    ar_q_left[p][ar_q_head[p]]--;
                    ar_q_idx[p][ar_q_head[p]]++;
                    if (ar_q_left[p][ar_q_head[p]]==0) begin
                        ar_q_head[p]=(ar_q_head[p]+1)%MAX_SLOTS;
                        ar_q_cnt[p]--;
                    end
                end
                if (arvalid[p] && arready[p]) begin
                    integer index, count;
                    count=int'(arlen[8*p+:8])+1;
                    index=int'(araddr[32*p+:32])/16;
                    if (index<0 || index+count>MEM_WORDS ||
                        int'(araddr[32*p+:12])+16*count>4096 || araddr[32*p+:4]!=0)
                        $fatal(1,"Unexpected HP%0d read extent",p);
                    if (ar_q_cnt[p]>=slot_limit) $fatal(1,"Read credit exceeded");
                    reads_issued[p]++;
                    ar_due[p][ar_q_tail[p]]=cycles + r_delay;
                    ar_q_left[p][ar_q_tail[p]]=count;
                    ar_q_idx[p][ar_q_tail[p]]=index;
                    ar_q_tail[p]=(ar_q_tail[p]+1)%MAX_SLOTS;
                    ar_q_cnt[p]++;
                    if (ar_q_cnt[p]>peak_reads[p]) peak_reads[p]=ar_q_cnt[p];
                end
            end
        end

        for (integer p=0;p<4;p++) begin
            if (!rst_n) begin
                aw_q_head[p]=0; aw_q_tail[p]=0; aw_q_cnt[p]=0;
                b_pending[p]=0; b_head[p]=0; b_tail[p]=0; w_q_cnt[p]=0;
                peak_writes[p]=0; write_held[p]=0; hp_writes[p]=0;
            end else begin
                if(wvalid[p] && !wready[p]) write_held[p]++;

                // Write port p
                if (awvalid[p] && awready[p]) begin
                    integer wlen, widx;
                    aw_count++;
                    wlen=int'(awlen[8*p+:8])+1;
                    widx=int'(awaddr[32*p+:32])/16;
                    if (awaddr[32*p+:4]!=0 || widx<12288 || widx+wlen>MEM_WORDS || int'(awaddr[32*p+:12])+16*wlen>4096)
                        $fatal(1,"STORE HP%0d crossed DDR extent",p);
                    aw_q_left[p][aw_q_tail[p]]=wlen;
                    aw_q_idx[p][aw_q_tail[p]]=widx;
                    aw_q_tail[p]=(aw_q_tail[p]+1)%MAX_SLOTS;
                    aw_q_cnt[p]++;
                    if (aw_q_cnt[p]+b_pending[p]>peak_writes[p]) peak_writes[p]=aw_q_cnt[p]+b_pending[p];
                end
                if (wvalid[p] && wready[p]) begin
                    written++;
                    hp_writes[p]++;
                    if (wstrb_axi[16*p+:16]!=16'hffff) $fatal(1,"Invalid W strobe on HP%0d",p);
                    w_q_data[p][w_q_cnt[p]]=wdata_axi[128*p+:128];
                    w_q_last[p][w_q_cnt[p]]=wlast[p];
                    w_q_cnt[p]++;
                end
                if (bvalid[p] && bready[p]) begin
                    b_count++;
                    b_pending[p]--;
                    b_head[p]=(b_head[p]+1)%MAX_SLOTS;
                end
                while (aw_q_cnt[p]>0 && w_q_cnt[p]>=aw_q_left[p][aw_q_head[p]]) begin
                    integer wlen, widx;
                    wlen=aw_q_left[p][aw_q_head[p]];
                    widx=aw_q_idx[p][aw_q_head[p]];
                    for (integer i=0;i<wlen;i++) begin
                        if (w_q_last[p][i]!=(i==wlen-1)) $fatal(1,"Invalid WLAST on HP%0d",p);
                        if (check_stores && w_q_data[p][i]!==expected[widx+i])
                            $fatal(1,"STORE differs at byte %h",16*(widx+i));
                        memory[widx+i]=w_q_data[p][i];
                    end
                    for (integer i=wlen;i<w_q_cnt[p];i++) begin
                        w_q_data[p][i-wlen]=w_q_data[p][i];
                        w_q_last[p][i-wlen]=w_q_last[p][i];
                    end
                    w_q_cnt[p]-=wlen;
                    aw_q_head[p]=(aw_q_head[p]+1)%MAX_SLOTS;
                    aw_q_cnt[p]--;
                    if (b_pending[p]>=MAX_SLOTS) $fatal(1,"B queue overrun");
                    b_due[p][b_tail[p]]=cycles+b_delay; b_tail[p]=(b_tail[p]+1)%MAX_SLOTS;
                    b_pending[p]++;
                end
            end
        end

        if (rst_n) begin
            if (dut.fetch_owner) begin
                fetch_busy_clocks++;
                if (!dut.task_runner.read_owner_child) fetch_header_clocks++;
                if (returned[0]) fetch_data_beats++;
            end
            if (pe_fire) pe++;
            if (dut.morph_pe_fire) morph_pe_cycles++;
            if (dut.vpu_math_fire) vpu_cycles++;
            if (dut.vpu_bridge.u_vpu.state == 2'd1) vpu_run_cycles++;
            if (dut.vpu_bridge.u_vpu.issue_dual) vpu_dual_issues++;
            if (dut.vpu_bridge.u_vpu.fold_l1_loop) vpu_lfolds++;
            if (dut.vpu_bridge.u_vpu.vstream_vec_retire) vpu_chain_vecs++;
            if (dut.vpu_bridge.u_vpu.can_issue_0) vpu_insts += ((dut.vpu_bridge.u_vpu.issue_dual || dut.vpu_bridge.u_vpu.fold_l1_loop) ? 2 : 1);
            if (dut.vpu_bridge.u_vpu.vrf_mem_wr_en && dut.vpu_bridge.u_vpu.vrf_alu_wr_en) vpu_lvt_dual_wbs++;
            if (comp_fire) comp++;
            if (comp_math_fire) comp_math++;
            if (pe_fire && comp_math_fire) pe_comp_math++;
            if (dma_fire && comp_math_fire) comp_math_dma++;
            if (pe_fire && dma_fire && comp_math_fire) triple_math++;
            exp_requests += $countones(exp_take);
            if (reciprocal_take) reciprocal_requests++;
            if (rsqrt_take) rsqrt_requests++;
            if (erf_take) erf_requests++;
            if (dma_fire) dma++;
            if (!dut.fetch_owner) hp_read_beats+=$countones(returned);
            if (pe_fire && comp_fire) pe_comp++;
            if (pe_fire && comp_fire && dma_fire) triple++;
            if (pe_fire && dma_fire) pe_dma++;
            if (comp_fire && dma_fire) comp_dma++;
        end
    end

    always @(negedge clk) begin
        integer new_offers, wr_grants;
        new_offers=0; wr_grants=0;
        for (integer p=0;p<4;p++) begin
            awready[p]=rst_n && (aw_q_cnt[p]+b_pending[p]<slot_limit);
            bvalid[p]=rst_n && (b_pending[p]>0) && cycles>=b_due[p][b_head[p]];
            bresp[2*p+:2]=2'b00;
            wready[p]=0;
        end
        for (integer p=0;p<N_RD_PORTS;p++) begin
            arready[p]=rst_n && ar_q_cnt[p]<slot_limit;
            if (returned[p]) rvalid[p]=0;
        end
        // Respect hp_return_ports cap for writes too
        for (integer step=0;step<4;step++) begin
            integer p;
            p=(wr_cursor+step)%4;
            if (rst_n && w_q_cnt[p]<256 && (cycles+3*p)%16>=stall_beats && wr_grants<hp_return_ports) begin
                wready[p]=1;
                wr_grants++;
            end
        end
        wr_cursor=(wr_cursor+1)%4;

        for (integer step=0;step<N_RD_PORTS;step++) begin
            integer p;
            p=(hp_cursor+step)%N_RD_PORTS;
            if (!rvalid[p] && rst_n && ar_q_cnt[p]>0 && cycles>=ar_due[p][ar_q_head[p]] && (cycles+3*p)%16>=stall_beats && new_offers<hp_return_ports) begin
                rvalid[p]=1;
                rlast[p]=ar_q_left[p][ar_q_head[p]]==1;
                hp_data[128*p+:128]=memory[ar_q_idx[p][ar_q_head[p]]];
                new_offers++;
            end
        end
        hp_cursor=(hp_cursor+1)%N_RD_PORTS;
    end

    task automatic axil_write(input [11:0] addr,input [31:0] data);
        s_axi_awaddr=addr; s_axi_wdata=data;
        s_axi_awvalid=1; s_axi_wvalid=1;
        do @(posedge clk); while (!s_axi_awready || !s_axi_wready);
        @(negedge clk);
        s_axi_awvalid=0; s_axi_wvalid=0;
        wait(s_axi_bvalid);
        @(negedge clk);
        if (s_axi_bresp!=0) $fatal(1,"AXI-Lite write error");
        s_axi_bready=1; @(negedge clk); s_axi_bready=0;
    endtask

    initial begin
        string path;
        integer records, pages, check_base, check_bytes, program_bytes;
        integer task_tag, task_table, dump_fd, out0, bytes0, out1, bytes1, out2, bytes2;
        string dump_path;
        bit capture, check_expected;
        integer pending_all;
        reg [15:0] latched_status;
        reg        latched_fatal;
        if (!$value$plusargs("ddr=%s",path)) $fatal(1,"Supply input DDR");
        $readmemh(path,memory);
        if ($value$plusargs("descriptor_overlay=%s",path)) $readmemh(path,memory);
        check_expected=$value$plusargs("expected=%s",path);
        if (check_expected) $readmemh(path,expected);
        capture=$value$plusargs("text_capture=%s",dump_path);
        if (!check_expected && !capture) $fatal(1,"Supply a DDR comparison or capture");
        if (!$value$plusargs("text_tag=%d",task_tag)) task_tag='h4654;
        if (!$value$plusargs("text_table=%h",task_table)) task_table='h5fc0;
        if (capture && (!$value$plusargs("out0=%h",out0) || !$value$plusargs("bytes0=%d",bytes0) ||
                        !$value$plusargs("out1=%h",out1) || !$value$plusargs("bytes1=%d",bytes1) ||
                        !$value$plusargs("out2=%h",out2) || !$value$plusargs("bytes2=%d",bytes2)))
            $fatal(1,"Supply the output extents");
        check_base=0; check_bytes=MEM_WORDS*16;
        if ($value$plusargs("check_base=%h",check_base)) begin
            if (!$value$plusargs("check_bytes=%d",check_bytes))
                $fatal(1,"Invalid selected DDR observation extent");
        end
        if (!$value$plusargs("records=%d",records)) $fatal(1,"Supply record count");
        if (!$value$plusargs("opennpu_program_bytes=%d",program_bytes)) program_bytes=64*records;
        if (!$value$plusargs("pages=%d",pages)) pages=1;
        if (!$value$plusargs("inject_b=%d",inject_b)) inject_b=0;
        if (!$value$plusargs("expected_status=%h",expected_status)) expected_status=0;
        if (!$value$plusargs("hp_return_ports=%d",hp_return_ports)) hp_return_ports=N_RD_PORTS;
        void'($value$plusargs("opennpu_r_delay=%d",r_delay));
        void'($value$plusargs("opennpu_b_delay=%d",b_delay));
        void'($value$plusargs("opennpu_slots=%d",slot_limit));
        void'($value$plusargs("opennpu_stall_beats=%d",stall_beats));
        if (slot_limit<1 || slot_limit>MAX_SLOTS || r_delay<0 || b_delay<0 ||
            stall_beats<0 || stall_beats>15 || hp_return_ports<1 || hp_return_ports>N_RD_PORTS)
            $fatal(1,"Invalid DDR service");
        serial_service=$test$plusargs("serial_service");
        if (serial_service) hp_return_ports=1;

        check_stores=$test$plusargs("check_stores");
        engine_trace=$test$plusargs("engine_trace");
        repeat (4) @(negedge clk);
        rst_n=1;
        axil_write(12'h030,32'(task_table));
        axil_write(12'h034,pages);
        axil_write(12'h038,32'(task_tag));
        axil_write(12'h000,1);
        wait(irq);
        @(negedge clk);
        pending_all = aw_q_cnt[0]+aw_q_cnt[1]+aw_q_cnt[2]+aw_q_cnt[3]+
                      w_q_cnt[0]+w_q_cnt[1]+w_q_cnt[2]+w_q_cnt[3]+
                      b_pending[0]+b_pending[1]+b_pending[2]+b_pending[3];
        latched_status = dut.done_status;
        latched_fatal  = dut.fatal;
        if (dut.fatal || !dut.done_valid || dut.done_status!=16'(expected_status) || dut.done_tag!=16'(task_tag) ||
            (expected_status==0 && dut.program_writes!=records) ||
            dut.pages_completed!=(expected_status==0 ? pages : pages-1) || aw_count!=b_count ||
            pending_all!=0 || dut.fetch_bytes!=128*pages+{32'd0,program_bytes})
            $fatal(1,"Task failed: status=%h fatal=%b records=%0d aw=%0d b=%0d pend=%0d",
                   dut.done_status,dut.fatal,dut.program_writes,aw_count,b_count,pending_all);
        for (integer i=check_base/16;i<(check_base+check_bytes)/16;i++)
            if (check_expected && memory[i]!==expected[i])
                $fatal(1,"DDR differs at %h actual=%h expected=%h",16*i,memory[i],expected[i]);
        $display("SKID_MEASURE n0=%0d peak0=%0d n1=%0d peak1=%0d n2=%0d peak2=%0d n3=%0d peak3=%0d n4=%0d peak4=%0d n5=%0d peak5=%0d n6=%0d peak6=%0d",n0,peak0,n1,peak1,n2,peak2,n3,peak3,n4,peak4,n5,peak5,n6,peak6);
        $display("GROUPED_ATTN_PASS cycles=%0d pe=%0d comp=%0d dma=%0d pe_comp=%0d triple=%0d written=%0d b_count=%0d pack_rd=%0d pack_wr=%0d pack_cycles=%0d pack_pe=%0d hp_read_beats=%0d pe_dma=%0d comp_dma=%0d comp_math=%0d pe_comp_math=%0d comp_math_dma=%0d triple_math=%0d exp_requests=%0d reciprocal_requests=%0d rsqrt_requests=%0d erf_requests=%0d dpb1_4way_cmds=%0d morph_pe=%0d vpu=%0d morph_mat=%0d vpu_dual=%0d vpu_inst=%0d vpu_run=%0d vpu_lvt_wb=%0d vpu_lfold=%0d vpu_chain_v=%0d",
                 dut.task_cycles,pe,comp,dma,pe_comp,triple,written,b_count,pack_rd,pack_wr,pack_cycles,pack_pe,hp_read_beats,pe_dma,comp_dma,
                 comp_math,pe_comp_math,comp_math_dma,triple_math,
                 exp_requests,reciprocal_requests,rsqrt_requests,erf_requests,dpb1_4way_cmds,morph_pe_cycles,vpu_cycles,
                 morph_mat_cycles,vpu_dual_issues,vpu_insts,vpu_run_cycles,vpu_lvt_dual_wbs,vpu_lfolds,vpu_chain_vecs);
        for (integer p=0;p<N_RD_PORTS;p++) begin
            if (ar_q_cnt[p]!=0 || rvalid[p] || (p<4 && (b_pending[p]!=0 || aw_q_cnt[p]!=0)))
                $fatal(1,"HP%0d residual traffic at cut",p);
            $display("OPENNPU_DDR_PORT p=%0d ar=%0d max_ar=%0d max_aw=%0d cold=%0d r_stall=%0d w_stall=%0d",p,
                    reads_issued[p],peak_reads[p],(p<4 ? peak_writes[p] : 0),read_cold[p],read_held[p],(p<4 ? write_held[p] : 0));
        end
        $display("OPENNPU_PAGE fetch_owner=%0d header_owner=%0d fetch_beats=%0d",fetch_busy_clocks,fetch_header_clocks,fetch_data_beats);
        $display("GROUPED_HP_READ p0=%0d p1=%0d p2=%0d p3=%0d p4=%0d p5=%0d",
                 hp_reads[0],hp_reads[1],hp_reads[2],hp_reads[3],hp_reads[4],hp_reads[5]);
        $display("GROUPED_HP_WRITE w0=%0d w1=%0d w2=%0d w3=%0d",
                 hp_writes[0],hp_writes[1],hp_writes[2],hp_writes[3]);
        axil_write(12'h000,2);
        if (irq!==1'b0) $fatal(1,"ACK did not clear IRQ");
        if ($test$plusargs("again")) begin
            if ($test$plusargs("vldretry")) begin
                if (latched_status != 16'h1001 || dut.vpu_bridge.u_vpu.nan_inf_sticky !== 1'b0 || aw_count!=0 || b_count!=0)
                $fatal(1,"VLD fault should not set sticky or write");
            end else begin
                if (latched_status != 16'h1001 || dut.vpu_bridge.u_vpu.nan_inf_sticky !== 1'b1)
                $fatal(1,"first strict fault did not leave sticky set");
            end
            $display("FIRST status=%h sticky=%b ack=%b",latched_status,dut.vpu_bridge.u_vpu.nan_inf_sticky,!irq);
            repeat (8) @(negedge clk);
            axil_write(12'h030,32'h8000);
            axil_write(12'h034,32'd1);
            axil_write(12'h038,32'h9966);
            axil_write(12'h000,32'd1);
            wait(irq);
            @(negedge clk);
            $display("RETRY status=%h sticky=%b AW=%d B=%d tag=%h pages=%d",dut.done_status,dut.vpu_bridge.u_vpu.nan_inf_sticky,aw_count,b_count,dut.done_tag,dut.pages_completed);
            if (dut.fatal || !dut.done_valid || dut.done_status!==0 || dut.done_tag!=16'h9966 ||
                dut.vpu_bridge.u_vpu.nan_inf_sticky!==0 || dut.pages_completed!=1 || aw_count==0 || aw_count!=b_count)
                $fatal(1,"bad retry state");
            axil_write(12'h000,2);
            if (irq!==1'b0) $fatal(1,"retry ACK did not clear IRQ");
            dump_fd=$fopen(dump_path,"w");
            capture_text_extent(dump_fd,out0,bytes0);
            $fclose(dump_fd);
            $display("RETRY_PASS");
            $finish;
        end else if (capture) begin
            dump_fd=$fopen(dump_path,"w");
            if (dump_fd==0) $fatal(1,"Cannot open DDR capture");
            capture_text_extent(dump_fd,out0,bytes0);
            capture_text_extent(dump_fd,out1,bytes1);
            capture_text_extent(dump_fd,out2,bytes2);
            $fclose(dump_fd);
            $display("TEXT_DDR_TERMINAL tag=%0d pages=%0d records=%0d status=%0d expected_status=%0d fatal=%0d aw=%0d b=%0d irq_clear=1 capture=1",
                     task_tag,pages,records,latched_status,expected_status,latched_fatal,aw_count,b_count);
        end
        $finish;
    end
    task automatic capture_text_extent(input integer fd, base, size);
        if (size>0) begin
            $fdisplay(fd,"@%h",base/16);
            for (integer word=base/16;word<base/16+size/16;word++)
                $fdisplay(fd,"%032h",memory[word]);
        end
    endtask
    integer n0, span0, peak0;
    always @(posedge clk) begin
        if (!rst_n) begin n0<=0; span0<=0; peak0<=0; end else if (dut.vpu_bridge.u_vpu.vstream_vec_retire) begin
            n0 <= n0+1;
            span0 <= span0+1;
            if (span0 >= peak0) peak0 <= span0+1;
        end else span0 <= 0;
    end

    integer n1, span1, peak1;
    always @(posedge clk) begin
        if (!rst_n) begin n1<=0; span1<=0; peak1<=0; end else if (dut.vpu_bridge.rd_push) begin
            n1 <= n1+1;
            span1 <= span1+1;
            if (span1 >= peak1) peak1 <= span1+1;
        end else span1 <= 0;
    end

    integer n2, span2, peak2;
    always @(posedge clk) begin
        if (!rst_n) begin n2<=0; span2<=0; peak2<=0; end else if (dut.vpu_bridge.rd1_push) begin
            n2 <= n2+1;
            span2 <= span2+1;
            if (span2 >= peak2) peak2 <= span2+1;
        end else span2 <= 0;
    end

    integer n3, span3, peak3;
    always @(posedge clk) begin
        if (!rst_n) begin n3<=0; span3<=0; peak3<=0; end else if (dut.vpu_bridge.wr_push) begin
            n3 <= n3+1;
            span3 <= span3+1;
            if (span3 >= peak3) peak3 <= span3+1;
        end else span3 <= 0;
    end

    integer n4, span4, peak4;
    always @(posedge clk) begin
        if (!rst_n) begin n4<=0; span4<=0; peak4<=0; end else if (dut.vpu_bridge.rd_fire) begin
            n4 <= n4+1;
            span4 <= span4+1;
            if (span4 >= peak4) peak4 <= span4+1;
        end else span4 <= 0;
    end

    integer n5, span5, peak5;
    always @(posedge clk) begin
        if (!rst_n) begin n5<=0; span5<=0; peak5<=0; end else if (dut.vpu_bridge.rd1_fire) begin
            n5 <= n5+1;
            span5 <= span5+1;
            if (span5 >= peak5) peak5 <= span5+1;
        end else span5 <= 0;
    end

    integer n6, span6, peak6;
    always @(posedge clk) begin
        if (!rst_n) begin n6<=0; span6<=0; peak6<=0; end else if (dut.vpu_bridge.wr_req_skid.pop) begin
            n6 <= n6+1;
            span6 <= span6+1;
            if (span6 >= peak6) peak6 <= span6+1;
        end else span6 <= 0;
    end
endmodule
