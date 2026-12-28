"""Known synthetic counterfactuals. E12 pairs use device times in a constructed task."""
from pathlib import Path
from collections import Counter
from statistics import mean
import csv
import json
import random

ROOT=Path(__file__).resolve().parents[2]/"results"


def compare(a,b):
    # A pair is the resampling unit.
    assert len(a)==len(b)
    cells=Counter(f'{x}{y}' for x,y in zip(a,b))
    diff=[y-x for x,y in zip(a,b)]
    rng=random.Random(2901)
    boot=sorted(sum(rng.choices(diff,k=len(diff)))/len(diff) for _ in range(5000))
    return dict(a=sum(a),b=sum(b),n=len(a),pairs=dict(cells),diff=mean(diff),
                empirical=[boot[124],boot[4874]])


def counterfactuals():
    # Same history. Rows are "lift after closing" and "lift after opening".
    truth=[8,0]
    predictions=dict(open_loop=[8,8],average=[4,4],responsive=[7,1],reversed=[0,8])
    return {name:dict(pred=v,mean_error=mean(abs(x-y) for x,y in zip(truth,v)),
                      contrast=v[0]-v[1],contrast_error=abs(8-v[0]+v[1]),
                      passes=[int(x>=6) for x in v])
            for name,v in predictions.items()}


def main():
    with (ROOT/"e12_pairs.csv").open() as f:
        trials=list(csv.DictReader(f))
    assert len({x["pair"] for x in trials})==len(trials)==96
    result=compare([int(x['eager_ok']) for x in trials],[int(x['updated_ok']) for x in trials])
    pairs=counterfactuals()
    assert pairs['average']['mean_error']==pairs['open_loop']['mean_error']==4
    assert pairs['reversed']['contrast_error']==16
    by_task = [(9,10,80,100),(30,100,2,10)]
    mixed=[sum(r[i] for r in by_task)/sum(r[i+1] for r in by_task) for i in (0,2)]
    fixed=[mean(r[i]/r[i+1] for r in by_task) for i in (0,2)]
    assert fixed[0]>fixed[1] and mixed[0]<mixed[1]
    windows=[set(range(k-3,k+1)) for k in (55,56)]
    check=dict(shared_inputs=sorted(windows[0]&windows[1]),
               synthetic=pairs,task_counts=by_task,as_sampled=mixed,balanced=fixed,
               constructed_feedback=result)
    (ROOT/"series").mkdir(exist_ok=True)
    (ROOT/"series/L05.json").write_text(json.dumps(check,indent=2)+"\n")
    print(result, fixed, mixed)


if __name__=="__main__":
    main()
