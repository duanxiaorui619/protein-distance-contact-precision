"""Re-read source PDB and mmCIF files without a network connection or a model."""
from collections import defaultdict
from pathlib import Path
import json,hashlib,re,gzip,csv,io
import numpy as np
import gemmi
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.Data.PDBData import protein_letters_3to1 as aa

def key(x):
    s=json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(s.encode()).hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)

def text0(x):return '' if x in ('?','.','\x00',' ') else str(x)
def best(lst):
    return min(lst,key=lambda x:0 if not x[0] else 1 if x[0]=='A' else 2)
def pdb1(r,m,raw):
    name=r['pdb']+'.pdb'
    src=raw/name
    blob=src.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==m['source_sha']
    entry=gemmi.read_pdb_string(blob)
    seqres=[]
    omitted={}
    auth=m['auth']
    for line in blob.decode('ascii','replace').splitlines():
        if line.startswith('SEQRES') and line[11]==auth:
            seqres.extend(aa[t] for t in line[19:70].split())
        if line.startswith('REMARK 465') and line[19:20]==auth:
            if line[15:18] in aa and line[11:14].strip() in ('1','') and re.fullmatch('-?[0-9]+',line[21:26].strip()):
                omitted[int(line[21:26]),line[26:27].strip()]=aa[line[15:18]]
    assert ''.join(seqres)==r['sequence']
    seen={}
    for chain in entry[0]:
        if chain.name!=auth:continue
        for res in chain:
            if res.het_flag!='A':continue
            code=(res.seqid.num,res.seqid.icode.strip())
            assert code not in omitted and code not in seen
            options=[(text0(a.altloc),[float(f'{b:.3f}') for b in a.pos]) for a in res if a.name=='CA' and a.element.name=='C']
            seen[code]=(aa[res.name],best(options) if options else ('',None),len(options))
    index=sorted(set(omitted)|set(seen))
    out=[];pos=[];alts=0
    assert len(index)==len(seqres)
    for k,letter in zip(index,seqres):
        if k in seen:
            residue,(alt,xyz),n=seen[k]
            alts+=int(n>1)
        else:residue,alt,xyz=omitted[k],'',None
        assert residue==letter
        out.append(xyz);pos.append([*k,alt])
    assert key(pos)==m['positions_hash']
    return out,alts,sum(bool(x[1]) for x in pos),m['source_sha']
def cif1(r,m,expected,raw):
    name=r['pdb']+'.cif.gz'
    file=raw/name
    payload=file.read_bytes()
    h=hashlib.sha256(payload).hexdigest()
    assert h==(m.get('source_sha') or m['file_hash'])
    d=MMCIF2Dict(io.StringIO(gzip.decompress(payload).decode('utf8')))
    def item(name,fields):
        return zip(*(d['_'+name+'.'+c] for c in fields.split()),strict=True)
    assert d['_entry.id'][0].upper()==r['pdb'] and 'X-RAY DIFFRACTION' in d['_exptl.method']
    entity=m['entity'].split('_')[-1];chain=r['chain']
    seq={int(j):aa[mon] for e,j,mon in item('entity_poly_seq','entity_id num mon_id') if e==entity}
    n=len(seq);assert ''.join(seq[j] for j in range(1,n+1))==r['sequence']
    scheme={int(j):(author,text0(k),text0(ins),mon) for label,j,author,k,ins,mon in item('pdbx_poly_seq_scheme','asym_id seq_id pdb_strand_id pdb_seq_num pdb_ins_code mon_id') if label==chain}
    cand=defaultdict(list)
    model=d['_atom_site.pdbx_PDB_model_num'][0]
    for label,name,atom,mol,typ,i,lh,auth,num,ins,mon,a,x,y,z in item('atom_site','label_asym_id label_atom_id id pdbx_PDB_model_num type_symbol label_seq_id label_entity_id auth_asym_id auth_seq_id pdbx_PDB_ins_code label_comp_id label_alt_id Cartn_x Cartn_y Cartn_z'):
        if label!=chain or name!='CA' or mol!=model or typ!='C':continue
        assert lh==entity and scheme[int(i)]==(auth,text0(num),text0(ins),mon)
        cand[int(i)].append((text0(a),[float(x),float(y),float(z)],atom))
    out=[];positions=[];alts=0
    for i in range(1,n+1):
        a,num,ins,mon=scheme[i]
        assert a==m['auth'] and aa[mon]==seq[i]
        choices=cand[i]
        alt,xyz,atom=best(choices) if choices else ('',None,'')
        alts+=int(len(choices)>1)
        positions.append([num,ins,alt]);out.append(xyz)
        if expected:
            q=expected[i-1]
            assert int(q['i'])==i and seq[i]==q['aa'] and mon==q['mon']
            assert [a,num,ins,alt,atom,len(choices)]==[q['auth_chain'],q['auth_num'],q['ins'],q['alt'],q['atom'],int(q['options'])]
    if not expected:assert key(positions)==m['positions_hash']
    return out,alts,sum(bool(x[1]) for x in positions),h

def check(r,m,points,stored,raw):
    sid=r['sample_id']
    assert 0<float(m['resolution'])<=3 and 40<=len(r['sequence'])<=256
    assert hashlib.sha256(r['sequence'].encode()).hexdigest()==r['sequence_sha256']
    if m.get('source')=='archive':a,alt,ins,sha1=pdb1(r,m,raw)
    else:a,alt,ins,sha1=cif1(r,m,points,raw)
    n=len(a);b=int(r['offset']);raw=stored[b:b+n]
    x=np.array([(np.nan,)*3 if t is None else t for t in a],dtype='<f8')
    ix=np.isfinite(x).all(axis=1)
    assert ix.sum()==int(r['resolved'])>=40 and 10*ix.sum()>=9*n
    assert np.array_equal(x,raw,equal_nan=True)
    h=hashlib.sha256(x[ix].tobytes()).hexdigest()
    assert h==r['ca_sha256']
    stats={}
    if points:
        i,j=np.nonzero(ix[:,None]&ix[None,:])
        keep=j-i>=4
        i,j=i[keep],j[keep]
        digest=hashlib.sha256(np.column_stack([i+1,j+1]).astype('<i4').tobytes()).hexdigest()
        assert digest==m['pair_hash']
        short=int(sum(j-i<12));mid=int(sum((j-i>=12)&(j-i<24)));lg=int(sum(j-i>=24))
        assert (short,mid,lg)==tuple(int(m[band]) for band in ['short','middle','long'])
        vals=((x[i]-x[j])**2).sum(axis=1)
        long=(j-i>=24)
        stats=dict(pair_hash=digest,short=short,middle=mid,long=lg,positive=int(np.sum((np.sqrt(vals)<8.)&long)),
                   exact_eight=int(np.sum((np.sqrt(vals)==8)&long)),on_cut=int(np.sum(((vals<64)!=(np.sqrt(vals)<8))&long)))
    return dict(sample_id=sid,source=m.get('source','validation'),file_sha256=sha1,seq_hash=r['sequence_sha256'],coordinates=h,
                length=n,resolved=int(sum(ix)),alt_residues=alt,insertions=ins,**stats)


def reread(root,raw,cohort,selected=None,boundary=lambda:None):
    """Use the original byte streams. A later file revision is a mismatch."""
    if not __debug__:raise RuntimeError('Enable assertions.')
    folder=root/cohort
    records=list(rows(folder/'chains.csv'))
    metadata={r['sample_id']:r for r in rows(folder/'metadata.csv')}
    checked={r['sample_id']:r for r in rows(root/'screen'/(cohort+'_mapping.csv'))}
    assert len(records)==len(metadata)==len(checked)==dict(training=4264,validation=299)[cohort]
    if selected:
        records=[r for r in records if r['sample_id'] in selected]
        if {r['sample_id'] for r in records}!=set(selected):raise ValueError('Unknown chain in the selected group')
    assert records
    coords=np.load(folder/'ca.npy',mmap_mode='r',allow_pickle=False)
    points=defaultdict(list)
    if cohort=='validation':
        for r in rows(folder/'positions.csv'):points[r['sample_id']].append(r)
    for i,r in enumerate(records):
        if i%25==0:boundary()
        sid=r['sample_id']
        assert re.fullmatch('[0-9A-Z]{4}',r['pdb'])
        source=raw(sid,metadata[sid]) if callable(raw) else raw
        got=check(r,metadata[sid],points[sid],coords,source)
        assert {k:str(v) for k,v in got.items()}==checked[sid],sid
        yield got

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('raw',type=Path,help='Folder containing the original files with upper-case accession stems')
    ap.add_argument('group',choices=['training','validation'])
    ap.add_argument('--ids',nargs='+',help='Optional sample identifiers, as in chains.csv')
    opt=ap.parse_args()
    results=list(reread(opt.root,opt.raw,opt.group,opt.ids))
    print(json.dumps(dict(group=opt.group,verified=len(results),residues=sum(r['length'] for r in results),
          resolved=sum(r['resolved'] for r in results),long_pairs=sum(r.get('long',0) for r in results)),indent=2))