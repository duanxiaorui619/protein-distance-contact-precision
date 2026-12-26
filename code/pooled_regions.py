"""Count-weighted checks for paired ranking sets. These are descriptive, outside the testing family."""
from pathlib import Path
import numpy as np
from inference import table, observations, Bootstrap, collapse, unit

def detailed(root,score_dir,draw_file,emit):
    ordered=table(root/"validation/chains.csv")
    refs=[r["sample_id"] for r in ordered]
    q=np.load(draw_file,allow_pickle=False)
    assert q.shape==(20000,len(refs))
    boot=Bootstrap(q)
    results=[]
    for label,(runs,raw,bins) in observations(score_dir,table(root/"weights.csv"),refs):
        long=raw["fullAA_n"]
        assert np.array_equal(long,raw["constant_n"])
        trials=[]
        for region in ("union","rest"):
            size=raw[region+"_count"]
            positives=raw[region+"_contacts"]
            trials.append((region,"fraction","both",size,long))
            trials.append((region,"prevalence","both",positives,size))
            for kind in ("distance","binary","within"):
                part=region+"_"+kind
                f=raw["fullAA_"+part+"_part"]*long
                c=raw["constant_"+part+"_part"]*long
                net=raw[part+"_part"]*long
                assert np.allclose(c-f,net,rtol=1e-9,atol=1e-7)
                for mode,numerator in (("fullAA",f),("constant",c),("difference",net)):
                    direct=raw[("" if mode=="difference" else mode+"_")+part]
                    assert np.allclose(np.nan_to_num(direct)*size,numerator,rtol=1e-9,atol=1e-7)
                    trials.append((region,kind,mode,numerator,size))
        assert len(trials)==22
        # Each repeat contributes actual totals. Counts for an identical chain may vary across fits.
        numden=[(n.sum(0),d.sum(0)) for *_,n,d in trials]
        for (region,metric,mode,n,d),(estimate,_) in zip(trials,boot.ratios(numden)):
            assert np.allclose(estimate["estimate"],n.sum()/d.sum(),atol=1e-12,rtol=1e-12)
            results.append(dict(**unit(label),region=region,measure=metric,input=mode,numerator=n.sum(),
                                **estimate))
    assert len(results)==63*22
    emit("pooled_regions",results)