# LIFT / RACE-IST research prototype

Independent, synthetic reference design for lifecycle-integrated DFT. No employer design data or proprietary patterns. This is a research prototype, not a claim of novelty or silicon validation.

## Run
```sh
cd lift_ist
python3 -m unittest -v
python3 lift.py
```
Python 3.10+ standard library only. Results are written to results/runs.csv and results/summary.json.

## Architecture
- Versioned contracts and transitive hashes model ECO dependency invalidation.
- 32 tiles, four abstract fault groups per tile, one equal-cost test per tick.
- Round-robin, idle-aware, risk-only and LIFT policies receive paired synthetic traces.
- LIFT combines risk, coverage age and workload cost with a deadline feasibility guard.
- RTL reference controller sequences drain, isolate, test, restore, or quarantine.

## Interpretation
ECO invalidation count measures abstract artifact reuse, not actual tape-out days. Fault groups are not gate-level ATPG faults. Telemetry is deliberately correlated with injected faults; sweep signal strength to test sensitivity. A selected matching test detects a permanent injected defect with certainty. Exposure includes undetected faults; latency among detected faults alone is biased. Workload cost is a proxy, not measured inference throughput. The model assumes a continuously available test slot and unit-length tests. Deadline guarantees do not transfer to variable-duration or unavailable slots. RTL is illustrative and requires CDC, reset, security, power and formal sign-off before use.

## Research question
Can a versioned test contract simultaneously reduce unnecessary pre-silicon regression and enable bounded, risk-aware in-field diagnostics? Compare with modern hierarchical DFT and existing IST/SLM approaches. Full-text prior-art verification, real ATPG mapping, synthesis, gate-level fault simulation and workload validation remain open.
