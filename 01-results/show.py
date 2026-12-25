import json,glob
for f in sorted(glob.glob('results/*.json')):
    d=json.load(open(f)); print(d['cond'],d['seed'],'agree',round(d['vote_agree'],3),'tgt',round(d['vote_target_base'],3),round(d['vote_target'],3))
    for l,v in d['layers'].items(): print('  L'+l,' '.join(f'{k}={x:.3f}' for k,x in v.items()))
