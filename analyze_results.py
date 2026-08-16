import argparse, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, wilcoxon

p=argparse.ArgumentParser()
p.add_argument('--input',default='results_pilot_cpu_v6/all_eval.csv')
p.add_argument('--outdir',default=None)
a=p.parse_args()
df=pd.read_csv(a.input)
outdir=Path(a.outdir) if a.outdir else Path(a.input).parent
outdir.mkdir(parents=True,exist_ok=True)

metrics=[m for m in [
    'reward','throughput_mbps','p5_throughput_mbps','fairness','sla_violation','tail_shortfall',
    'ho_per_ue_min','pingpong_per_ue_min','ho_failure_per_ue_min','all_constraints_feasible',
    'cell_action_switches_per_cell_min','cell_action_switch_fraction',
    'heterogeneous_cell_decision_fraction','mean_unique_actions_per_decision','unique_actions_used',
    'dominant_action_fraction','empirical_action_entropy',
    'unique_hys_used','unique_ttt_used','unique_bias_used',
    'dominant_hys_fraction','dominant_ttt_fraction','dominant_bias_fraction'
] if m in df.columns]
learned={'residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl'}
rows=[]
for (method,scenario),g in df.groupby(['method','scenario']):
    if 'train_seed' in g.columns and method in learned and g['train_seed'].notna().any():
        units=g.groupby('train_seed')[metrics].mean(numeric_only=True); unit_name='train_seed_mean'
    else:
        units=g.groupby('seed')[metrics].mean(numeric_only=True) if 'seed' in g.columns else g[metrics]
        unit_name='eval_seed'
    for metric in metrics:
        vals=units[metric].dropna().to_numpy(float)
        if len(vals)==0: continue
        mean=float(vals.mean()); sd=float(vals.std(ddof=1)) if len(vals)>1 else float('nan')
        ci=float(t.ppf(.975,len(vals)-1)*sd/math.sqrt(len(vals))) if len(vals)>1 else float('nan')
        rows.append({'method':method,'scenario':scenario,'metric':metric,'mean':mean,'std':sd,
                     'ci95_halfwidth':ci,'n_independent_units':len(vals),'unit':unit_name})
pd.DataFrame(rows).to_csv(outdir/'summary_95ci.csv',index=False)

# Paired comparison vs tuned A3 on common evaluation seeds.
effects=[]
for scenario in sorted(df['scenario'].unique()):
    b=df[(df.scenario==scenario)&(df.method=='tuned_a3')]
    if b.empty: continue
    b=b.groupby('seed')[metrics].mean(numeric_only=True)
    for method in ['residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl']:
        g=df[(df.scenario==scenario)&(df.method==method)]
        if g.empty: continue
        g=g.groupby('seed')[metrics].mean(numeric_only=True)
        common=b.index.intersection(g.index)
        for metric in metrics:
            x=g.loc[common,metric].to_numpy(float); y=b.loc[common,metric].to_numpy(float)
            if len(x)<2: continue
            d=x-y
            try: stat,pv=wilcoxon(d,zero_method='zsplit',alternative='two-sided')
            except Exception: stat,pv=np.nan,np.nan
            effects.append({'scenario':scenario,'method':method,'baseline':'tuned_a3','metric':metric,
                            'mean_paired_delta':float(d.mean()),'median_paired_delta':float(np.median(d)),
                            'wilcoxon_stat':stat,'p_value':pv,'n_pairs':len(d)})
pd.DataFrame(effects).to_csv(outdir/'paired_effects_vs_tuned_a3.csv',index=False)

# Dedicated policy-adaptivity audit: the v2 failure mode was deterministic action collapse.
adapt=[m for m in ['unique_actions_used','dominant_action_fraction','heterogeneous_cell_decision_fraction',
                   'mean_unique_actions_per_decision','cell_action_switch_fraction','empirical_action_entropy',
                   'unique_hys_used','unique_ttt_used','unique_bias_used',
                   'dominant_hys_fraction','dominant_ttt_fraction','dominant_bias_fraction'] if m in df.columns]
if adapt:
    df[df.method.isin(learned)].groupby(['method','scenario'])[adapt].mean(numeric_only=True).reset_index().to_csv(
        outdir/'policy_adaptivity_audit.csv',index=False)
print('Saved',outdir/'summary_95ci.csv')
print('Saved',outdir/'paired_effects_vs_tuned_a3.csv')
if adapt: print('Saved',outdir/'policy_adaptivity_audit.csv')
