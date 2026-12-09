// Reference partition handshake; not a production scan controller.
module ist_controller #(
  parameter int TIMEOUT = 1024
)(
  input logic clk, rst_n, request, quiesced, isolated,
  input logic power_ok, authorized, test_done, test_pass, restored,
  output logic quiesce_req, isolate_req, test_enable, restore_req,
  output logic busy, quarantine
);
  typedef enum logic [2:0] {IDLE,DRAIN,ISOLATE,TEST,RESTORE,FAILED} state_t;
  state_t state;
  integer unsigned timer;
  always_comb begin
    busy = state != IDLE;
    quiesce_req = state != IDLE;
    isolate_req = state inside {ISOLATE,TEST,RESTORE,FAILED};
    test_enable = state == TEST && isolated && quiesced && power_ok && authorized;
    restore_req = state == RESTORE;
    quarantine = state == FAILED;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin state <= IDLE; timer <= 0; end
    else begin
      if (state != IDLE && state != FAILED && timer >= TIMEOUT-1) begin
        state <= FAILED; timer <= 0;
      end else begin
        if (state != IDLE && state != FAILED) timer <= timer+1;
        else timer <= 0;
        case (state)
          IDLE: if (request && authorized) state <= DRAIN;
          DRAIN: if (quiesced) state <= ISOLATE;
          ISOLATE: if (isolated && quiesced && power_ok && authorized) state <= TEST;
          TEST: if (!isolated || !quiesced || !power_ok || !authorized) state <= FAILED;
                else if (test_done) state <= test_pass ? RESTORE : FAILED;
          RESTORE: if (!isolated || !quiesced) state <= FAILED;
                   else if (restored) state <= IDLE;
          FAILED: state <= FAILED;
          default: state <= FAILED;
        endcase
      end
    end
  end
endmodule
