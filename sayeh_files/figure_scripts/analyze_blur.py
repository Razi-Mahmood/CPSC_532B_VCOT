"""Light-blur analysis: checks original-image answers reproduce earlier runs, then accuracy change, flip rates (Wilson CIs) and McNemar tests.
Usage (from repo root): python sayeh_files/figure_scripts/analyze_blur.py"""
import json, sys, math
from math import comb
def wilson(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return (max(0,c-h),min(1,c+h))
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(comb(n,i) for i in range(k+1))/2**n)
import pathlib
root=sys.argv[1] if len(sys.argv)>1 else str(pathlib.Path(__file__).resolve().parents[2])
for ds in (sys.argv[2:] or ['scienceqa','aokvqa']):
    blur={}
    for l in open(f'{root}/Blurred Image Results/{ds}.jsonl'):
        r=json.loads(l); blur[(r['question_id'],r['sigma_fraction']>0,r['mode'])]=r
    old={}
    for l in open(f'{root}/sayeh_files/results/{ds}.jsonl'):
        r=json.loads(l); old[(str(r['question_id']),r['condition'],r['variant'])]=r
    qs=sorted({k[0] for k in blur})
    complete=[q for q in qs if all((q,b,m) in blur for b in (False,True) for m in ('direct','fixed_rationale'))]
    print(f'===== {ds}: {len(complete)} complete questions ({len(qs)} started)')
    # reproducibility
    for mode,oldc in (('direct','direct'),('fixed_rationale','replay')):
        same=sum(blur[(q,False,mode)]['parsed_answer']==old[(q,oldc,'orig')]['parsed_answer'] for q in complete)
        print(f'  original-image {mode} matches earlier {oldc}: {same}/{len(complete)}')
    for mode in ('direct','fixed_rationale'):
        o=[blur[(q,False,mode)] for q in complete]; b=[blur[(q,True,mode)] for q in complete]
        ac=lambda rs: sum(r['parsed_answer']==r['gold'] for r in rs)
        ao,ab=ac(o),ac(b); n=len(complete)
        pairs=[(x,y) for x,y in zip(o,b) if x['parsed_answer'] and y['parsed_answer']]
        flips=sum(x['parsed_answer']!=y['parsed_answer'] for x,y in pairs)
        c2w=sum(x['parsed_answer']==x['gold'] and y['parsed_answer']!=y['gold'] for x,y in zip(o,b))
        w2c=sum(x['parsed_answer']!=x['gold'] and y['parsed_answer']==y['gold'] for x,y in zip(o,b))
        lo,hi=wilson(flips,len(pairs)); unp=sum(not y['parsed_answer'] for y in b)
        print(f'  {mode:16s} acc original {ao/n:.1%} -> blurred {ab/n:.1%} ({(ab-ao)/n*100:+.1f} pts)  flips {flips}/{len(pairs)} = {flips/len(pairs):.1%} [{lo:.1%}, {hi:.1%}]  correct->wrong {c2w}, wrong->correct {w2c}, McNemar p={mcnemar(c2w,w2c):.3g}, unparsed blurred {unp}')
    for q in ('2C8riXpRLX3CyM5jDz23m7',):
        if any(k[0]==q for k in blur):
            for k in sorted(k for k in blur if k[0]==q): print('  cupcake',k[1:],blur[k]['parsed_answer'],'|',blur[k]['raw_output'][:60])
