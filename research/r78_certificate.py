"""An exact rational certificate independent of numerical root finding."""
import csv
from fractions import Fraction
import json
import math
from r57_rolling import HERE,DATES


def witness(upper):
    n = len(upper)
    active = list(upper)
    if sum(active)<=0:
        return dict(n=n,status="nonpositive_mean",square="0",upper=0,below3=True,below4=True)
    if min(active)>0:
        return dict(n=n,status="unbounded_relaxation",square=None,upper=None,below3=False,below4=False)
    while True:
        a = sum(active)
        b = sum(v*v for v in active)
        keep = [v for v in active if a*v<=b]
        if len(keep)==len(active):
            break
        active = keep
    k = n-len(active)
    rho2 = (k+(Fraction(a*a,b) if b else Fraction(0)))/n
    bound2 = Fraction(84*(n-1),n)*rho2/(1-rho2)
    return dict(n=n,k=k,A=str(a),B=str(b),square=str(bound2),upper=math.sqrt(bound2),
                below3=bound2<9,below4=bound2<16)


def run():
    origin = next(i for i,s in enumerate(DATES) if s.startswith("2016"))
    with (HERE.parent/"scratch/r77/daily.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    report = json.loads((HERE/"r78_results.json").read_text(encoding="utf8"))
    summary = []
    for r in report.values():
        p,c = r["phase"],Fraction(str(r["cost"]))
        upper = [math.ceil((max(Fraction(s["H_y3"]),Fraction(s["J_y3"]))-c)*10**10)
                 for s in rows if (int(s["n"])-origin)%3==p]
        proof = witness(upper)
        covers = (proof["upper"] is None or (r["upper"] is not None and proof["upper"]+1e-9>=r["upper"]))
        proof.update(phase=p,cost=float(c),covers=covers)
        summary.append(proof)
        print(p,float(c),proof["upper"],proof["covers"],proof["below3"])
    (HERE/"r78_proof.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    run()
