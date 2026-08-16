import argparse
from pathlib import Path
from mobility_crl.eval import grid_search_a3
p=argparse.ArgumentParser()
p.add_argument('--scenario',default='nominal')
p.add_argument('--seeds',nargs='+',type=int,default=[900,901,902])
p.add_argument('--episode-steps',type=int,default=100)
p.add_argument('--out',default='results/grid_search_a3.csv')
a=p.parse_args()
df=grid_search_a3(tuple(a.seeds),a.scenario,a.episode_steps)
Path(a.out).parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.out,index=False)
print(df.head(10).to_string(index=False)); print('\nSaved',a.out)
