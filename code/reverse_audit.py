"""Document alternate optimal tracebacks when flipping query and reference in an alignment."""
from pathlib import Path
import csv, itertools
import parasail
from verify_separation import test_rule,records

def targets(root):
    dev=records(root/'development/chains.csv')
    train=records(root/'training/chains.csv')
    prior=records(root/'discovery/training_sequences.csv')[:1024]
    panel=records(root/'validation/chains.csv')
    assert tuple(map(len,(dev,train,prior,panel)))==(66,4264,1024,299)
    def axis(rows):return [(x['sample_id'],x['sequence']) for x in rows]
    return [('new_validation',axis(train),axis(panel)),('archived_validation',axis(prior),axis(panel)),
            ('dev_validation',axis(dev),axis(panel)),('new_dev',axis(train),axis(dev)),('validation_pairs',axis(panel),axis(panel))]

def check(series,save):
    results=[]
    for name,first,second in series:
        allhits=[];peak=None;examined=0;wide=0
        for part in range(0,len(first),100):
            def calculate():
                flags=[];record=None;n=0;full=0
                for i,(uid,q) in enumerate(first[part:part+100],part):
                    p=parasail.profile_create_16(q,parasail.blosum62)
                    for j,(vid,t) in enumerate(second):
                        if name=='validation_pairs' and j>=i:continue
                        trace=parasail.sw_trace_striped_profile_16(p,t,11,1)
                        if trace.saturated:raise OverflowError((uid,vid))
                        n+=1
                        if trace.score<=0:continue
                        tb=trace.traceback
                        a,b=tb.query,tb.ref
                        l=len(a);nq=l-a.count('-');nt=l-b.count('-')
                        total=sum(x==y for x,y in zip(a,b))
                        rule=test_rule(len(q),len(t),nq,nt,l,total,trace.score)
                        covered=nq*5>=len(q)*4 and nt*5>=len(t)*4
                        if covered:full+=1
                        if rule or covered and (record is None or total/l>record['identity']):
                            data=dict(query=uid,target=vid,query_length=len(q),target_length=len(t),score=trace.score,query_span=nq,
                                      target_span=nt,columns=l,identical=total,identity=total/l,rule=rule)
                            if covered and (record is None or total/l>record['identity']):record=data
                            if rule:flags.append(data)
                return dict(hits=flags,wide=full,maximum=record,n=n)
            record=save(name,part,calculate)
            rec=record['maximum']
            if rec and (peak is None or rec['identity']>peak['identity']):peak=rec
            allhits.extend(record['hits']);wide+=record['wide'];examined+=record['n']
        assert examined==(len(first)*(len(first)-1)//2 if name=='validation_pairs' else len(first)*len(second))
        results.append(dict(test=name,first=len(first),second=len(second),observations=examined,full=wide,maximum=peak,hits=allhits))
    return results
if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    print(json.dumps(check(targets(parser.parse_args().root),lambda k,j,fn:fn()),indent=2))