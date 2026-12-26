"""Check for alternate optimal local alignments with each protected sequence as the query."""
from pathlib import Path
import json
import reverse_audit
from verify_separation import fasta, records

def check(root,save):
    prior=fasta(root/'screen/protected.fa')
    panel=records(root/'validation/chains.csv')
    assert len(prior)==95335 and len(panel)==299
    translate=str.maketrans('UO','XX')
    library=[(h,v.translate(translate)) for h,v in sorted(prior.items())]
    current=[(r['sample_id'],r['sequence']) for r in panel]
    output,=reverse_audit.check([('history_validation',library,current)],save)
    assert output['observations']==28505165
    return output

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    def direct(test,start,calculate):
        if start%2500==0:print(test,start,flush=True)
        return calculate()
    report=check(p.parse_args().root,direct)
    print(json.dumps(report,indent=2))
    if report['hits']:raise RuntimeError('Review the reported alignments.')