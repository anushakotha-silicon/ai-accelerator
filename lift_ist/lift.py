"""Synthetic lifecycle DFT experiment; Python 3.10+, no dependencies."""
from dataclasses import dataclass, asdict, replace
import hashlib, json, random, statistics, csv
from pathlib import Path

@dataclass(frozen=True)
class Contract:
    name: str
    version: int = 1
    dependencies: tuple = ()
    groups: int = 4
    deadline: int = 256

def compile_contracts(contracts):
    """Hash each contract and its upstream dependencies; reject cycles."""
    nodes = {c.name: c for c in contracts}
    if len(nodes) != len(contracts):
        raise ValueError("duplicate contract")
    cache, active = {}, set()
    def visit(name):
        if name in cache:
            return cache[name]
        if name in active or name not in nodes:
            raise ValueError("cycle or missing dependency: " + name)
        active.add(name)
        c = nodes[name]
        if c.groups < 1 or c.deadline < 1:
            raise ValueError("invalid contract")
        payload = [asdict(c), [visit(d) for d in c.dependencies]]
        cache[name] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        active.remove(name)
        return cache[name]
    for name in nodes:
        visit(name)
    return cache

def eco_demo(n=32):
    old = [Contract(f"T{i}") for i in range(n)]
    old += [Contract("NoC", dependencies=tuple(c.name for c in old))]
    new = [replace(c, version=2) if c.name == "T15" else c for c in old]
    a, b = compile_contracts(old), compile_contracts(new)
    return {"total": len(a), "invalidated": [k for k in a if a[k] != b[k]]}

def simulate(policy, seed, n=32, groups=4, steps=4096, deadline=256, signal=0.6):
    """One equal-cost test slot per tick. Permanent synthetic defects.
    Telemetry is noisy, correlated with faults; independent workload RNG.
    Faults appear at group granularity; a matching test detects perfectly.
    """
    rng = random.Random(seed)
    jobs = [(i,g) for i in range(n) for g in range(groups)]
    m = len(jobs)
    if deadline < m:
        raise ValueError("infeasible deadline at one test per tick")
    arrivals = {}
    for j in jobs:
        if rng.random() < .35:
            arrivals[j] = rng.randrange(steps // 4, 3 * steps // 4)
    noise = random.Random(seed + 10000)
    workload = random.Random(seed + 20000)
    last = {j: -m + k for k,j in enumerate(jobs)}
    detected, latency = {}, []
    violations = tests = 0
    loss = 0.0
    for t in range(steps):
        # All policies see the same synthetic telemetry and tile load trace.
        risk = {j: noise.random() + signal * (j in arrivals and arrivals[j] <= t and j not in detected) for j in jobs}
        load = [workload.random() for _ in range(n)]
        if policy == "round_robin":
            j = jobs[t % m]
        elif policy == "idle":
            j = max(jobs, key=lambda j: (1-load[j[0]]) + .001*(t-last[j]))
        elif policy == "risk":
            j = max(jobs, key=lambda j: risk[j])
        elif policy == "lift":
            # EDF feasibility guard: if any prefix has zero slack, serve EDF.
            ordered = sorted(jobs, key=lambda j: last[j]+deadline)
            slack = min(last[x]+deadline-t-k for k,x in enumerate(ordered))
            j = ordered[0] if slack <= 0 else max(jobs, key=lambda j: (0.1+risk[j])*(t-last[j]+1)/(1+load[j[0]]))
        else:
            raise ValueError(policy)
        violations += sum(t-last[x] > deadline for x in jobs)
        last[j] = t
        tests += 1
        loss += load[j[0]] / n
        if j in arrivals and arrivals[j] <= t and j not in detected:
            detected[j] = t
            latency.append(t-arrivals[j])
    # Include right-censored defects as exposure through end of run.
    exposure = sum(detected.get(j,steps)-a for j,a in arrivals.items())
    return dict(policy=policy, seed=seed, injected=len(arrivals), detected=len(detected),
                mean_detected_latency=statistics.mean(latency) if latency else None,
                exposure_ticks=exposure, deadline_violation_group_ticks=violations,
                tests=tests, capacity_proxy_loss=loss/steps)

def main():
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    rows = [simulate(p,s) for s in range(20) for p in ("round_robin","idle","risk","lift")]
    with (out/"runs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for p in ("round_robin","idle","risk","lift"):
        r=[x for x in rows if x["policy"]==p]
        summary[p]={k: statistics.mean(x[k] for x in r if x[k] is not None) for k in ("injected","detected","mean_detected_latency","exposure_ticks","deadline_violation_group_ticks","capacity_proxy_loss")}
    result={"eco":eco_demo(),"simulation":summary}
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
