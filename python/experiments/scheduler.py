"""Nonpreemptive discrete-event admission simulator; costs/deadlines are integer ticks."""
from dataclasses import dataclass
import random

@dataclass(frozen=True)
class Job:
    id: int
    arrival: int
    deadline: int
    cost: int

def simulate(jobs, policy="edf", capacity=16, starvation=50):
    jobs=list(jobs)
    if policy not in ("fifo","edf") or type(capacity) is not int or not 1<=capacity<=4096 or type(starvation) is not int or starvation<0 or len(jobs)>100_000:
        raise ValueError("settings")
    if any(not isinstance(j,Job) or any(type(v) is not int for v in (j.id,j.arrival,j.deadline,j.cost)) or j.arrival<0 or j.cost<=0 or j.deadline<j.arrival for j in jobs) or len({j.id for j in jobs})!=len(jobs):
        raise ValueError("jobs")
    jobs.sort(key=lambda j:(j.arrival,j.id));q=[];result={};t=0;i=0
    def finish(j,reason,start=None,end=None):
        result[j.id]={"id":j.id,"status":reason,"arrival":j.arrival,"deadline":j.deadline,"start":start,"finish":end}
    while i<len(jobs) or q:
        if not q and i<len(jobs):t=max(t,jobs[i].arrival)
        # Drop already-infeasible work before admission.
        keep=[]
        for j in q:
            if t+j.cost>j.deadline:finish(j,"expired")
            else:keep.append(j)
        q=keep
        while i<len(jobs) and jobs[i].arrival<=t:
            j=jobs[i];i+=1
            if t+j.cost>j.deadline:finish(j,"expired")
            elif len(q)>=capacity:finish(j,"queue_full")
            else:q.append(j)
        if not q:continue
        aged=[j for j in q if t-j.arrival>=starvation]
        j=min(aged or q,key=(lambda j:(j.arrival,j.id)) if aged or policy=="fifo" else (lambda j:(j.deadline,j.arrival,j.id)))
        q.remove(j);start=t;t+=j.cost
        finish(j,"accepted",start,t)
    return [result[j.id] for j in jobs]

def workload(seed=2026,n=300):
    rng=random.Random(seed)
    return [Job(i,(i//12)*35,(i//12)*35+rng.randint(18,130),rng.randint(4,14)) for i in range(n)]

def summary(rows):
    good=[r for r in rows if r["status"]=="accepted"]
    return {"jobs":len(rows),"accepted":len(good),"coverage":len(good)/max(1,len(rows)),
            "expired":sum(r["status"]=="expired" for r in rows),"queue_full":sum(r["status"]=="queue_full" for r in rows),
            "late":sum(r["finish"]>r["deadline"] for r in good),
            "mean_wait_ticks":sum(r["start"]-r["arrival"] for r in good)/max(1,len(good))}
