"""Recreate the display values and plotting inputs from archived arrays and aggregate tables."""
from pathlib import Path
import csv, numpy as np
from collections import defaultdict
from inference import table, formatted

NAMES = ('pairtrack','base','cnn')
ORIGIN = ('archive','n1024','n4096')

def readindex(path,cols):
    rows=table(path)
    d={tuple(x[k] for k in cols.split()):x for x in rows}
    assert len(rows)==len(d)
    return d

def f(x):
    return float(x) if x!='' else np.nan

def example_data(root,folder,scores,emit):
    meta={v['sample_id']:v for v in table(root/'validation/metadata.csv')}
    chains={v['sample_id']:v for v in table(root/'validation/chains.csv')}
    xyz=np.load(root/'validation/ca.npy',allow_pickle=False)
    chosen=table(folder/'examples.csv')
    summary=[];truth=[];pairs=[]
    with np.load(scores/'archive_pairtrack_20261023.npz',allow_pickle=False) as h:
        byid=dict(zip(h['sample_id'].tolist(),np.split(h['example'],h['sizes'].cumsum()[:-1])))
        means=h['x']
        epochs=list(zip(h['mode'],h['epoch']))
        ix=h['fields'].tolist().index('hit5')
        order=h['sample_id'].tolist()
    for number,m in enumerate(chosen,1):
        sid=m['sample_id']
        chain=chains[sid]
        begin=int(chain['offset'])
        L=int(chain['length'])
        C=xyz[begin:begin+L].astype('f8')
        use=np.flatnonzero(np.isfinite(C).all(axis=1))
        i,j=np.triu_indices(L,24)
        d=np.linalg.norm(C[i]-C[j],axis=1)
        contacts=d<8
        included=byid[sid]
        assert int(m['map_seed'])==20261023 and int(m['L5'])==L//5
        for u,v,r in zip(i[contacts],j[contacts],d[contacts]):
            truth.append(dict(sample_id=sid,i=u+1,j=v+1,ca_distance=r))
        for u,v,t,p,q,w1,w2 in included:
            u,v=int(u),int(v)
            assert v-u>=24 and w1+w2>0 and u-1 in use and v-1 in use
            distance=np.linalg.norm(C[u-1]-C[v-1])
            assert (distance<8)==bool(t)
            pairs.append(dict(sample_id=sid,i=u,j=v,contact=int(t),ca_distance=distance,
                              probability_full=p,probability_constant=q,share_full=w1,share_constant=w2))
        details={}
        for mode,t in [('fullAA',5),('constant',6)]:
            frac=included[:,t]
            assert abs(frac.sum()-L//5)<1e-9
            hits=np.dot(frac,included[:,2])
            assert abs(means[epochs.index((mode,40)),order.index(sid),ix]-hits)<1e-9
            details['map_hits_'+mode]=hits
            details['map_frac_'+mode]=int(np.sum((frac>0)&(frac<1)))
        summary.append(dict(number=number,role=m['role'],sample_id=sid,pdb=meta[sid]['pdb'],chain=meta[sid]['auth'],
                            length=L,resolved=int(chain['resolved']),long_contacts=int(contacts.sum()),slots=L//5,
                            mean_A=f(m['A']),mean_B=f(m['B']),mean_full=f(m['full_hits']),mean_constant=f(m['constant_hits']),
                            map_seed=20261023,**details))
    assert len(summary)==3
    emit('examples',summary)
    emit('illustrated_contacts',truth)
    emit('illustrated_rankings',pairs)

def derive(root,folder,scores,emit):
    est=readindex(folder/'estimates.csv','origin architecture visit measure')
    change=readindex(folder/'changes.csv','origin architecture clock measure')
    pooled=readindex(folder/'pooled.csv','origin architecture visit measure')
    decisions=readindex(folder/'decision.csv','origin architecture')
    directions=readindex(folder/'directions.csv','origin architecture visit case')
    curves=table(root/'trajectories.csv')
    weights=table(root/'weights.csv')
    table1=[];epoch=[];decomp=[];scale=[];equal=[];calib=[];selection=[];budget=[];sides=[]
    base=('archive','pairtrack','40')
    def value(key,name):return f(est[key+(name,)]['estimate'])
    def ci(key,meas):
        x=est[key+(meas,)]
        return {meas+post:f(x[col]) for post,col in (('','estimate'),('_lo','low'),('_hi','high'))}
    def point(key,measures):
        return {a:b for m in measures.split() for a,b in ci(key,m).items()}
    def ids(k):
        return dict(zip(('origin','architecture','visit'),k))
    for a in NAMES:
        for group in ORIGIN:
            ff=group,a,'40'
            rec=decisions[group,a]
            absolute=point(ff,'fullAA_long constant_long fullAA_precision5 constant_precision5 fullAA_hit5 constant_hit5 net5')
            ratio=lambda k:f(pooled[ff+(k,)]['estimate'])
            slots=sum(int(q['length'])//5 for q in table(root/'validation/chains.csv'))
            assert float(pooled[ff+('pooled_B5',)]['denominator'])==slots
            table1.append(dict(**rec,**absolute,slots=slots,pooled_full=ratio('fullAA_pooled_precision5'),
                               pooled_constant=ratio('constant_pooled_precision5'),pooled_B=ratio('pooled_B5'),
                               total_full=ratio('fullAA_pooled_precision5')*slots,total_constant=ratio('constant_pooled_precision5')*slots))
            for visit in ((['20','40'] if group=='archive' else [str(x) for x in range(5,45,5)])+['selected']):
                k=group,a,visit
                steps='' if visit=='selected' else int(visit)*(1024 if group=='n4096' else 256)
                epoch.append(dict(**ids(k),updates=steps,
                                  **point(k,'fullAA_macro constant_macro delta A B net5 fullAA_long constant_long fullAA_precision5 constant_precision5')))
                if visit in ('40','selected'):
                    sides.append(dict(**ids(k),**{'count_'+s:int(directions[k+(s,)]['count']) for s in ('A_neg_B_pos','A_pos_B_neg','A_neg_B_neg','A_pos_B_pos','A_zero','B_zero')},
                                 **point(k,'A_neg_B_pos A_pos_B_neg')))
                    for part in ('delta_binary','delta_within','delta_contact_binary_part','delta_other_binary_part','delta_contact_within_part',
                                 'delta_other_within_part','delta_contact_distance_part','delta_other_distance_part','union_distance_part','rest_distance_part',
                                 'union_binary_part','union_within_part','rest_binary_part','rest_within_part','delta_own_distance_part','delta_tail_distance_part'):
                        u=est[k+(part,)]
                        decomp.append(dict(**ids(k),part=part,n=u['n'],estimate=u['estimate'],low=u['low'],high=u['high']))
                    for mode in ('fullAA','constant'):
                        q=[w for w in weights if w['architecture']==a and w['origin']==group and w['mode']==mode and int(w['selected'])]
                        assert len(q)==5
                        q.sort(key=lambda t:int(t['seed']))
                        if visit=='selected':
                            selection.append(dict(origin=group,architecture=a,mode=mode,seeds='|'.join(v['seed'] for v in q),
                                                epochs='|'.join(v['epoch'] for v in q),updates='|'.join(v['updates'] for v in q),
                                                median_epoch=float(np.median([int(v['epoch']) for v in q])),selected40=sum(v['epoch']=='40' for v in q)))
                        for j in range(10):
                            p=pooled[k+(mode+'_bin%02d_score'%j,)]
                            t=pooled[k+(mode+'_bin%02d_observed'%j,)]
                            assert float(p['denominator'])==float(t['denominator'])
                            if float(t['denominator'])>0:
                                calib.append(dict(**ids(k),mode=mode,bin=j,lower=j/10,upper=(j+1)/10,
                                             mean_pairs=t['denominator'],mean_contacts=t['numerator'],score=p['estimate'],
                                             observed=t['estimate'],low=t['low'],high=t['high'],chains=t['n']))
                        budget.append(dict(**ids(k),mode=mode,**{m:value(k,mode+'_'+m) for m in ('ap','precision1','precision2','precision5','brier','hit5',
                                        'boundary_tie5','shortage5','tp','predicted','has_prediction','precision50','recall50','positives','prevalence')},
                                        **{m:ratio_k['estimate'] for m in ('pooled_precision50','pooled_recall50','pooled_predicted_fraction','pooled_brier')
                                           for ratio_k in [pooled[k+(mode+'_'+m,)]]}))
        for clock in ('epochs','updates'):
            for m in ('A','B','D','net5'):
                group='difference'
                row=change[group,a,clock,m]
                scale.append(dict(architecture=a,clock=clock,measure=m,small=change['n1024',a,clock,m]['estimate'],large=change['n4096',a,clock,m]['estimate'],
                                 difference=row['estimate'],low=row['low'],high=row['high'],family_low=row['simultaneous_low'],family_high=row['simultaneous_high'],
                                 repeat_sd=row['repeat_sd'],n=row['n']))
            for group in ('n1024','n4096'):
                e1,e2=('5','10') if (clock,group)==('updates','n4096') else ('20','40')
                n=int(group[1:])
                for e in (e1,e2):
                    k=group,a,e
                    equal.append(dict(**ids(k),clock=clock,updates=n*int(e)//4,exposure=n*int(e),distinct=n,
                                      **point(k,'fullAA_macro constant_macro delta A B net5 fullAA_long constant_long fullAA_precision5 constant_precision5')))
    trial_curves=[]
    assert len(curves)==2400
    for a in NAMES:
        for group in ('n1024','n4096'):
            for m in ('fullAA','constant'):
                for e in range(1,41):
                    pool=[q for q in curves if q['architecture']==a and q['train_n']==group[1:] and q['mode']==m and int(q['epoch'])==e]
                    assert len(pool)==5
                    out=dict(origin=group,architecture=a,epoch=e,mode=m,updates=pool[0]['updates'])
                    for task in ('train','dev'):
                        z=[float(q[task]) for q in pool if q[task]!='']
                        assert len(z)==(5 if task=='train' or e%5==0 else 0)
                        out[task]=np.mean(z) if z else ''
                        out[task+'_low']=min(z) if z else ''
                        out[task+'_high']=max(z) if z else ''
                    trial_curves.append(out)
    main=[]
    labeled={p['sample_id']:p['role'] for p in table(folder/'examples.csv')}
    for v in table(folder/'chain_means.csv'):
        if tuple(v[s] for s in ('origin','architecture','visit'))!=base:continue
        sid=v['sample_id']
        main.append(dict(sample_id=sid,mark=labeled.get(sid,''),**{k:v[k] for k in ('A','B','net5','fullAA_k5','fullAA_n','fullAA_positives',
                           'fullAA_hit5','constant_hit5','delta_binary','delta_within','union_distance_part','rest_distance_part')}))
    sens=[dict(v) for v in table(folder/'sensitivity.csv') if tuple(v[k] for k in ('origin','architecture','visit'))==base]
    rep=[dict(v) for v in table(folder/'repeats.csv') if tuple(v[k] for k in ('origin','architecture','visit'))==base and v['measure'] in ('A','B','net5','fullAA_hit5','constant_hit5')]
    assert len(main)==299 and len(table1)==9 and len(epoch)==63 and len(scale)==24 and len(equal)==24 and len(rep)==25
    for title,rows in [('epoch40',table1),('curves',epoch),('losses',decomp),('paired_changes',scale),('endpoint_comparisons',equal),
                       ('reliability',calib),('development_choice',selection),('diagnostics',budget),('directions',sides),('fitting',trial_curves),
                       ('chains',main),('subsets',sens),('primary_repeats',rep)]:
        emit(title,rows)
    example_data(root,folder,scores,emit)

def build(root,folder,scores,output):
    output.mkdir(parents=True,exist_ok=False)
    def write(n,r):
        with (output/(n+'.csv')).open('xb') as f:f.write(formatted(r))
    derive(root,folder,scores,write)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for n in ('root','results','scores','output'):p.add_argument(n,type=Path)
    a=p.parse_args()
    build(a.root,a.results,a.scores,a.output)