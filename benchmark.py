"""Single-batch CPU planning time with precomputed observable contexts and no I/O."""
from time import perf_counter_ns
import numpy as np
import pandas as pd
from data import M, feasible, decide, check


def latency(forest, z, lag, flagged, accept, expected, penalty, module, rule):
    from scheduler import estimate
    rows=[]
    # This microbenchmark uses unit budget 2. Only first and second order can enter.
    def one(i,policy):
        age=lag[i:i+1]
        cost, feasible_sets=feasible(age,'unit',2)
        if policy=='oldest' or (policy=='guarded' and (flagged[i] or not accept[i])):
            score=age@M.T
        else:
            mu,sd=estimate(forest,z[i:i+1])
            score=mu[1] - penalty*sd[1]
        return int(decide(score,cost,feasible_sets)[0])
    names=['oldest','robust','guarded']
    for p in names:
        one(0,p)
    for i in range(len(lag)):
        for policy in names[i%3:]+names[:i%3]:
            start=perf_counter_ns()
            a=one(i,policy)
            elapsed=(perf_counter_ns()-start)*1e-6
            check(a==expected[policy][i],'Single-batch and vectorised decisions differ')
            rows.append(dict(module=module,rule=rule,policy=policy,rep=i,ms=elapsed))
    return rows
