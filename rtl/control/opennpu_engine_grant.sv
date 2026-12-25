`timescale 1ns/1ps
module opennpu_engine_grant (
    input wire [2:0] launch_valid,
    input wire [11:0] launch_read_groups, launch_write_groups,
    input wire [7:0] read_owner, write_owner,
    output wire [3:0] read_lease_valid, write_lease_valid,
    output wire [7:0] read_lease_engine, write_lease_engine,
    output wire [2:0] launch_granted
);
    for (genvar group=0; group<4; group++) begin : group_owner
        wire [2:0] wants_read, wants_write;
        for (genvar engine=0; engine<3; engine++) begin : requested
            assign wants_read[engine] = launch_valid[engine] && launch_read_groups[4*engine+group];
            assign wants_write[engine] = launch_valid[engine] && launch_write_groups[4*engine+group];
        end
        wire [1:0] next_reader = wants_read[2] ? 2'd2 : wants_read[1] ? 2'd1 : 2'd0;
        wire [1:0] next_writer = wants_write[2] ? 2'd2 : wants_write[1] ? 2'd1 : 2'd0;
        assign read_lease_engine[2*group+:2] = next_reader;
        assign write_lease_engine[2*group+:2] = next_writer;
        assign read_lease_valid[group] = (|wants_read) && next_reader != read_owner[2*group+:2];
        assign write_lease_valid[group] = (|wants_write) && next_writer != write_owner[2*group+:2];
    end

    for (genvar engine=0; engine<3; engine++) begin : engine_ready
        wire [3:0] read_ok, write_ok;
        for (genvar group=0; group<4; group++) begin : available
            assign read_ok[group] = !launch_read_groups[4*engine+group] || read_owner[2*group+:2] == 2'(engine);
            assign write_ok[group] = !launch_write_groups[4*engine+group] || write_owner[2*group+:2] == 2'(engine);
        end
        assign launch_granted[engine] = launch_valid[engine] && (&read_ok) && (&write_ok);
    end
endmodule
