"""Check the registered contrasts directly from per-chain arrays, with index resampling."""
import numpy as np
import csv, hashlib, itertools, math, json
from pathlib import Path
from collections import defaultdict,Counter

def get(file):
    with Path(file).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)

def catalog(path,keys):
    out={}
    for x in get(path):
        k=tuple(x[a] for a in keys.split())
        assert k not in out,(path,k)
        out[k]=x
    return out

def near(value,text,what=None):
    target=float(text) if str(text) else np.nan
    if np.isnan(value) and np.isnan(target):return
    if not np.isfinite(target) or not abs(value-target)<2e-10:raise ValueError((what,value,target))

def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0.,atol=3e-10,equal_nan=True)

def entries(data):
    if data=='archive':return list(range(20261023,20261028))
    return [192481032,317284731,790424019,145621157,671395803]
def families():
    return ('pairtrack','base','cnn')
def paths():
    return ('archive','n1024','n4096')
def readings(o):
    return (['20','40'] if o=='archive' else [str(i) for i in range(5,45,5)])+['selected']

def selections(root):
    cat=list(get(root/'weights.csv'))
    records={}
    assert len(cat)==len(set(x['sha256'] for x in cat))==560
    for z in cat:
        o=z['origin']
        n=4096 if o=='n4096' else 1024
        assert int(z['train_n'])==int(z['distinct_chains'])==n
        assert int(z['updates'])*4==n*int(z['epoch'])==int(z['chains_exposed'])
        ident=o,z['architecture'],int(z['seed']),z['mode'],int(z['epoch'])
        assert ident not in records
        records[ident]=z
    legacy=list(get(root/'discovery/choices.csv'))
    choices={}
    for o,arch in itertools.product(paths(),families()):
        for seed,mode in itertools.product(entries(o),('constant','fullAA')):
            prefix=o,arch,seed,mode
            current={idx[-1]:d for idx,d in records.items() if idx[:-1]==prefix}
            if o=='archive':
                pool={int(d['epoch']):d for d in legacy if d['architecture']==arch and int(d['seed'])==seed and d['mode']==mode}
                assert list(sorted(pool))==list(range(5,41,5))
                pick=min(pool,key=lambda t:(float(pool[t]['development_nll']),t))
                assert sorted(current)==sorted({20,40,pick})
                for t,x in current.items():
                    assert x['sha256']==pool[t]['sha256']
                    near(float(x['dev_macro_NLL']),pool[t]['development_nll'])
            else:
                assert sorted(current)==list(range(5,41,5))
                pick=min(current,key=lambda t:(float(current[t]['dev_macro_NLL']),t))
            assert [t for t in current if int(current[t]['selected'])]==[pick]
            choices[prefix]=pick
    return choices

def end_values(folder,ids,nlong,positives,lengths,choice):
    status=Counter()
    byvisit=defaultdict(lambda:defaultdict(list))
    for o,a in itertools.product(paths(),families()):
        for sd in entries(o):
            with np.load(folder/('%s_%s_%d.npz'%(o,a,sd)),allow_pickle=False) as h:
                assert list(h['sample_id'])==ids
                modes=h['mode'];epochs=h['epoch']
                v=h['x']
                feature=h['fields'].tolist()
                values={key:vec for key,vec in zip(feature,v.transpose(2,0,1))}
                l=values
                n=l['n']
                assert np.all(n==nlong) and np.all(l['positives']==positives)
                assert np.all(n>0) and (l['error']<1e-9).all()
                same((l['short']+l['middle']+l['long'])/3,l['macro'])
                same(l['within']+l['binary'],l['long'])
                for p,f in [('distance','long'),('within','within'),('binary','binary')]:
                    for b,c in [('other','contact'),('own','tail')]:
                        same(l[b+'_'+p+'_part']+l[c+'_'+p+'_part'],l[f])
                for q in ('1','2','5'):
                    assert np.all(l['k'+q]==np.minimum(n,lengths//int(q)))
                    same(l['precision'+q],l['hit'+q]/l['k'+q])
                    assert (l['hit'+q]>=0).all() and np.all(l['hit'+q]<=np.minimum(l['k'+q],positives))
                assert np.array_equal(np.isnan(l['ap']),l['positives']==0)
                assert np.array_equal(np.isnan(l['precision50']),l['predicted']==0)
                assert np.array_equal(np.isnan(l['recall50']),l['positives']==0)
                bins=h['bins']
                same(bins[:,:,:,0].sum(-1),n)
                same(bins[:,:,:,2].sum(-1),l['positives'])
                assert np.all(bins[:,:,:,2]<=bins[:,:,:,0])
                assert (1.e-9+bins[:,:,:,1]>=np.arange(10)[None,None,:]*bins[:,:,:,0]/10).all()
                assert (bins[:,:,:,1]<=1.e-9+np.arange(1,11)[None,None,:]*bins[:,:,:,0]/10).all()
                status['chain_scores']+=v.shape[0]*len(ids)
                status['files']+=1
                F=dict(zip(zip(modes,epochs),[dict(zip(feature,w.T)) for w in v]))
                assert len(F)==len(v)
                pair=h['pair']
                columns=h['pair_fields'].tolist()
                for k in readings(o):
                    r=byvisit[o,a,k]
                    def locate(mode):
                        epoch=choice[o,a,sd,mode] if k=='selected' else int(k)
                        return F[mode,epoch]
                    f=locate('fullAA');c=locate('constant')
                    p=dict(zip(columns,pair[list(h['visits']).index(k)].T))
                    for label,x in [('constant',c),('fullAA',f)]:
                        for field in ('macro','long','precision5','hit5','hit1','hit2','k1','k2','positives','k5','n','binary','within','prevalence','brier','precision2','precision1','ap','predicted','tp','precision50','recall50','contact_distance','other_distance','contact_binary','contact_within','other_binary','other_within','own_distance_part','tail_distance_part','contact_distance_part','other_distance_part'):
                            r[label+'_'+field].append(x[field])
                    r['A'].append(c['long']-f['long'])
                    r['B'].append(100*(f['precision5']-c['precision5']))
                    r['net5'].append(f['hit5']-c['hit5'])
                    assert np.max(abs(r['B'][-1]-r['net5'][-1]*100/f['k5']))<1e-10
                    r['delta'].append(c['macro']-f['macro'])
                    for tag in ('binary','within','contact_distance_part','other_distance_part','contact_binary_part','other_binary_part','contact_within_part','other_within_part','own_distance_part','tail_distance_part','brier'):
                        r['delta_'+tag].append(c[tag]-f[tag])
                    for q in ('1','2'):r['B'+q].append(100*(f['precision'+q]-c['precision'+q]))
                    same(r['A'][-1],p['union_distance_part']+p['rest_distance_part'])
                    same(p['union_count']+p['rest_count'],nlong)
                    same(p['union_contacts']+p['rest_contacts'],positives)
                    same(p['union_count'],p['common']+p['exclusive_fullAA']+p['exclusive_constant'])
                    for name in ('union_count','common','union_distance_part','rest_distance_part','union_binary_part','union_within_part','rest_binary_part','rest_within_part'):
                        r[name].append(p[name])
                    status['paired_visits']+=len(ids)
    assert len(byvisit)==63 and status==dict(files=45,chain_scores=167440,paired_visits=94185)
    return {k:{f:np.stack(v) for f,v in val.items()} for k,val in byvisit.items()},status


def consensus(z):
    """Use bounded-denominator fractions to check the equal-budget identity independently."""
    from fractions import Fraction
    keep={}
    for size,statistic in [('1','B1'),('2','B2'),('5','B')]:
        columns=[z[m+q] for m in ('fullAA_','constant_') for q in ('hit'+size,'k'+size,'n')]
        a,b,c,d,e,f=columns
        assert np.array_equal(b,e) and np.array_equal(c,f)
        assert (b==b[0]).all() and (c==c[0]).all()
        effects=[];hit_change=[]
        for j,(budget,limit) in enumerate(zip(b[0].astype(int),c[0].astype(int))):
            def rate(x):
                if float(x).is_integer():return int(x)
                hit=Fraction(float(x)).limit_denominator(int(limit))
                assert abs(float(hit)-x)<=1.e-12
                return hit
            diffs=[rate(q)-rate(t) for q,t in zip(a[:,j],d[:,j])]
            change=sum(diffs,Fraction())/len(diffs)
            effects.append(float(100*change/int(budget)))
            hit_change.append(float(change))
        keep[statistic]=np.array(effects)
        same(z[statistic].mean(0),keep[statistic])
        if size=='5':
            keep['net5']=np.asarray(hit_change)
            same(keep['net5'],z['net5'].mean(0))
    return keep

def flat(z):
    arr=np.ma.masked_invalid(z)
    return arr.mean(0).filled(np.nan)

def compare_cells(root,ids,obs,tallies):
    estimates=catalog(root/'estimates.csv','origin architecture visit measure')
    paired=catalog(root/'chain_means.csv','origin architecture visit sample_id')
    repeat=catalog(root/'repeats.csv','origin architecture visit measure seed')
    assert len(paired)==18837
    checks={}
    for k,values in obs.items():
        mean={f:flat(v) for f,v in values.items()}
        mean.update(consensus(values))
        a,b=mean['A'],mean['B']
        signs={'A_neg_B_pos':(a<0)&(b>0),'A_pos_B_neg':(a>0)&(b<0),'A_pos_B_pos':(a>0)&(b>0),'A_neg_B_neg':(a<0)&(b<0),'A_zero':a==0,'B_zero':b==0}
        for name,mask in signs.items():mean[name]=mask.astype(float)
        for name,x in mean.items():
            q=estimates[k+(name,)]
            good=x[np.isfinite(x)]
            assert int(q['n'])==len(good)
            near(np.mean(good) if len(good) else np.nan,q['estimate'],k+(name,))
            assert int(q['positive'])==np.sum(good>0) and int(q['zero'])==np.sum(good==0) and int(q['negative'])==np.sum(good<0)
            if len(good)>0:
                for z,v in zip(('p05','p25','median','p75','p95'),np.percentile(good,[5,25,50,75,95])):
                    near(v,q[z])
            if name in values:
                avg=flat(values[name].T)
                good_avg=avg[np.isfinite(avg)]
                near(np.std(good_avg,ddof=1) if len(good_avg)>1 else np.nan,q['repeat_sd'])
                for sd,v in zip(entries(k[0]),avg):
                    near(v,repeat[k+(name,str(sd))]['estimate'])
                    tallies['repeat_means']+=1
            tallies['estimates']+=1
            if name in ('A','B','net5','delta','fullAA_long','constant_long','fullAA_precision5','constant_precision5','fullAA_hit5','constant_hit5','delta_binary','delta_within','union_distance_part','rest_distance_part','fullAA_macro','constant_macro') or k==('archive','pairtrack','40'):
                checks[k+(name,)]=(q,x)
        for i,sid in enumerate(ids):
            row=paired[k+(sid,)]
            for name in set(row)-{'sample_id','origin','architecture','visit'}:
                near(mean[name][i],row[name],k+(name,sid))
                tallies['chain_cells']+=1
    return checks

def contrast(obs,t):
    source,a,clock,m=t
    def window(o):
        left,right=('5','10') if (o,clock)==('n4096','updates') else ('20','40')
        last=obs[o,a,right]
        if m!='D':return last[m]
        return last['delta']-obs[o,a,left]['delta']
    if source=='difference':return window('n4096')-window('n1024')
    return window(source)

def contrast_tables(tables,obs,counts,draw):
    group=catalog(tables/'family.csv','origin architecture clock measure')
    rr=catalog(tables/'changes_by_repeat.csv','origin architecture clock measure seed')
    allrows=catalog(tables/'changes.csv','origin architecture clock measure')
    wanted=set()
    for a in families():
        for o in paths():
            if (o,a)!=('archive','pairtrack'):
                for m in ('A','B'):wanted.add((o,a,'epochs',m))
            if o!='archive':wanted.add((o,a,'epochs','D'))
        for c,m in itertools.product(('epochs','updates'),('A','B','D')):
            wanted.add(('difference',a,c,m))
    assert len(wanted)==40 and wanted==set(group)
    checks={}
    centers={}
    spread={}
    mx=np.zeros(len(draw))
    for t,row in allrows.items():
        assert (int(row['in_family'])==1)==(t in wanted)
        m=contrast(obs,t)
        assert m.shape==(5,299) and np.isfinite(m).all()
        for sd,x in zip(entries(t[0]),m):
            near(x.mean(),rr[t+(str(sd),)]['estimate'])
            counts['change_repeats']+=1
        a=np.mean(m,axis=0)
        checks[t]=(row,a)
        near(m.mean(),row['estimate'])
        near(m.mean(1).std(ddof=1),row['repeat_sd'])
        if t not in wanted:continue
        assert group[t]==row
        # Direct index expansion, no multiplicity matrix.
        q=np.concatenate([a[x].mean(axis=1) for x in np.split(draw,8)])
        centers[t]=m.mean()
        spread[t]=q.std(ddof=1)
        near(spread[t],row['bootstrap_sd'])
        assert spread[t]>0
        mx=np.maximum(mx,np.abs((q-centers[t])/spread[t]))
    cutoff=float(np.percentile(mx,95))
    for t,x in group.items():
        near(cutoff,x['critical'])
        near(centers[t]+cutoff*spread[t],x['simultaneous_high'])
        near(centers[t]-cutoff*spread[t],x['simultaneous_low'])
    counts['family']=len(wanted)
    return checks,cutoff

def interval_checks(draw,checks,tallies):
    # A second construction of the frequency table, with independent missing-data handling.
    counts=np.zeros(draw.shape,dtype=np.int16)
    np.add.at(counts,(np.arange(len(draw))[:,None],draw),1)
    w=counts.astype('f8')
    cells=list(checks.items())
    for j in range(0,len(cells),64):
        current=cells[j:j+64]
        m=np.stack([q[1][1] for q in current],axis=0)
        weights=np.isfinite(m).astype(float)@w.T
        sums=np.nan_to_num(m)@w.T
        rep=np.divide(sums,weights,out=np.full(sums.shape,np.nan),where=weights>0)
        for (k,(row,x)),est in zip(current,rep):
            valid=est[np.isfinite(est)]
            n=np.isfinite(x).sum()
            assert n==int(row['n'])
            assert len(est)-len(valid)==int(row['zero_denominator_draws'])
            assert int(row['effective_draws'])==(len(valid) if n>=2 else 0)
            lo,hi=np.percentile(valid,[2.5,97.5]) if n>=2 and len(valid) else (np.nan,np.nan)
            near(lo,row['low'],k)
            near(hi,row['high'],k)
            tallies['intervals']+=1

def decisions(tables,obs,draw):
    rows=catalog(tables/'decision.csv','origin architecture')
    exp=catalog(tables/'family.csv','origin architecture clock measure')
    support=None
    for k in itertools.product(paths(),families()):
        row=rows[k]
        direction=True
        supported=True
        assert int(row['n'])==299
        for name in ('A','B'):
            z=obs[k+('40',)]
            x=consensus(z)[name] if name=='B' else z[name].mean(0)
            value=x.mean()
            near(value,row[name])
            if k==('archive','pairtrack'):
                interval=np.percentile(x[draw].mean(1),[2.5,97.5])
            else:
                v=exp[k+('epochs',name)]
                interval=tuple(float(v[i]) for i in ('simultaneous_low','simultaneous_high'))
            near(interval[0],row[name+'_low'])
            near(interval[1],row[name+'_high'])
            direction=direction and (value<0 if name=='A' else value>0)
            supported=supported and (interval[1]<0 if name=='A' else interval[0]>0)
        if support is None:
            assert k==('archive','pairtrack')
            support=bool(supported)
        assert int(row['direction'])==int(direction)
        assert int(row['joint_support'])==int(support and supported)
    return support

def sensitivity(root,tables,obs,ids,tallies):
    chains={r['sample_id']:r for r in get(root/'validation/chains.csv')}
    info={r['sample_id']:r for r in get(root/'validation/metadata.csv')}
    hist={r['sample_id']:int(r['raw_score']) for r in get(root/'validation/historical_nearest.csv')}
    denom={r['query']:int(r['query_self']) for r in get(root/'validation/top_neighbors.csv')}
    normal=np.array([hist[k]/denom[k] for k in ids])
    complete=np.array([r['length']==r['resolved'] for r in map(chains.get,ids)])
    family=np.array([int(info[k]['supported'])==1 for k in ids])
    early=np.array([info[k]['release']<='2026-12-23' for k in ids])
    included=np.ones(len(ids),bool)
    included[np.argsort(-normal,kind='stable')[:len(ids)//10]]=False
    base={'all':np.ones(len(ids),bool),'annotated':family,'unannotated':~family,'complete':complete,'partial':~complete,
          'earlier':early,'post':~early,'omit_closest_tenth':included}
    sensitivities=catalog(tables/'sensitivity.csv','origin architecture visit subset measure')
    leave=catalog(tables/'leave_one_out.csv','origin architecture visit sample_id')
    checks={}
    for group in sorted({k[:3] for k in sensitivities}):
        z=obs[group]
        exact=consensus(z)
        a,b=z['A'].mean(0),exact['B']
        sets=base.copy()
        for name,arr in [('trim_A',a),('trim_B',b)]:
            sel=np.zeros(len(ids),bool)
            sel[np.argsort(arr,kind='stable')[len(ids)//20:len(ids)-len(ids)//20]]=True
            sets[name]=sel
        for idx,sid in enumerate(ids):
            q=leave[group+(sid,)]
            assert int(q['n'])==len(ids)-1
            near((a.sum()-a[idx])/(len(ids)-1),q['A'])
            near((b.sum()-b[idx])/(len(ids)-1),q['B'])
            assert int(q['omitted_closest'])==int(not included[idx])
            assert all(int(q[k])==int(not sets[k][idx]) for k in ('trim_A','trim_B'))
            tallies['leave_one_out']+=1
        for k,mask in sets.items():
            for m in ('A','B','net5','delta','B2','B1','A_neg_B_pos','A_pos_B_neg'):
                if m=='A_neg_B_pos':v=(a<0)&(b>0)
                elif m=='A_pos_B_neg':v=(a>0)&(b<0)
                elif m in exact:v=exact[m]
                else:v=z[m].mean(0)
                key=group+(k,m)
                row=sensitivities[key]
                assert int(row['available'])==int(row['n'])==mask.sum()
                near(v[mask].mean() if mask.any() else np.nan,row['estimate'],key)
                checks[key]=(row,np.where(mask,v,np.nan))
    assert len(checks)==len(sensitivities) and tallies['leave_one_out']==len(leave)
    return checks

def illustrated(tables,obs,ids):
    z=obs['archive','pairtrack','40']
    a,b=z['A'].mean(0),consensus(z)['B']
    def robust(v):
        lower,center,upper=np.percentile(v,[25,50,75])
        return abs(v-center)/(upper-lower if upper>lower else 1.)
    r=robust(a)+robust(b)
    idx=[int(r.argmin())]
    for sign in (-1,1):
        options=[i for i in range(len(ids)) if i not in idx and np.sign(b[i])*np.sign(b.mean())==sign]
        pick=max(options,key=lambda i:abs(b[i])) if options else min([i for i in range(len(ids)) if i not in idx],key=lambda i:abs(b[i]))
        idx.append(pick)
    examples=list(get(tables/'examples.csv'))
    assert len(examples)==3
    for t,i in zip(examples,idx):
        assert t['sample_id']==ids[i] and int(t['map_seed'])==20261023
        near(a[i],t['A'])
        near(b[i],t['B'])
        near(z['net5'][:,i].mean(),t['net'])
        near(r[i],t['median_distance'])
    return [ids[i] for i in idx]

def audit(root,scores,tables,draw_file):
    order=list(get(root/'validation/chains.csv'))
    ids=[v['sample_id'] for v in sorted(order,key=lambda v:v['cluster'])]
    assert len(set(ids))==299 and ids==[r['sample_id'] for r in order]
    mapped={r['sample_id']:r for r in get(root/'screen/validation_mapping.csv')}
    nlong,positives,lengths=[np.array([int(mapped[q][k]) for q in ids]) for k in ('long','positive','length')]
    assert nlong.sum()==2633804 and positives.sum()==41304 and (positives==0).sum()==10
    obs,cnt=end_values(scores,ids,nlong,positives,lengths,selections(root))
    print('Readouts validated',dict(cnt),flush=True)
    ref=np.load(draw_file,allow_pickle=False)
    assert ref.shape==(20000,299) and hashlib.sha256(ref.astype('<i4').tobytes()).hexdigest()=='dcbbec237c7cf188749d6a0215a3a010444cd1ff7e673d80f71920466b0fa82f'
    items=compare_cells(tables,ids,obs,cnt)
    print('Estimates checked',dict(cnt),flush=True)
    other,mx=contrast_tables(tables,obs,cnt,ref)
    extra=sensitivity(root,tables,obs,ids,cnt)
    interval_checks(ref,{**items,**other,**extra},cnt)
    joint=decisions(tables,obs,ref)
    cases=illustrated(tables,obs,ids)
    return dict(checks=dict(cnt),joint_support=joint,critical=mx,examples=cases)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ('root','scores','tables','draw_file'):p.add_argument(k,type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.scores,args.tables,args.draw_file),indent=2))