"""Fast go/no-go checks before the v6 full experiment."""
import argparse
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--input',default='results_pilot_cpu_v6/all_eval.csv')
a=p.parse_args()
df=pd.read_csv(a.input)

learned=['residual_ppo','predictive_residual_ppo','residual_crl','predictive_residual_crl']
proposed=['residual_crl','predictive_residual_crl']
print('V6 PILOT GATES\n')

passes={}
for m in learned:
    g=df[df.method==m]
    dom=float(g.dominant_action_fraction.mean())
    het=float(g.heterogeneous_cell_decision_fraction.mean())
    uniq=float(g.mean_unique_actions_per_decision.mean())
    hdom=float(g.dominant_hys_fraction.mean()) if 'dominant_hys_fraction' in g else 1.0
    tdom=float(g.dominant_ttt_fraction.mean()) if 'dominant_ttt_fraction' in g else 1.0
    bdom=float(g.dominant_bias_fraction.mean()) if 'dominant_bias_fraction' in g else 1.0
    head_adaptive=min(hdom,tdom,bdom)<0.95
    ok=(dom<0.95 and het>0.15 and uniq>1.15 and head_adaptive)
    passes[m]=ok
    print(
        f'{m:20s} adaptive={ok} joint_dom={dom:.3f} hetero={het:.3f} '
        f'unique/decision={uniq:.2f} head_dom(h/t/b)=({hdom:.3f}/{tdom:.3f}/{bdom:.3f})'
    )

for scenario in ['nominal','hotspot','unseen_combo']:
    ppo=df[(df.method=='residual_ppo')&(df.scenario==scenario)].mean(numeric_only=True)
    crl=df[(df.method=='residual_crl')&(df.scenario==scenario)].mean(numeric_only=True)
    if len(ppo)==0 or len(crl)==0:
        continue
    safer=(crl.get('pingpong_per_ue_min',1e9)<=ppo.get('pingpong_per_ue_min',-1) and
           crl.get('ho_failure_per_ue_min',1e9)<=ppo.get('ho_failure_per_ue_min',-1))
    thr_loss=(ppo.get('throughput_mbps',1.0)-crl.get('throughput_mbps',0.0))/max(1e-9,ppo.get('throughput_mbps',1.0))
    print(f'{scenario:20s} CRL safety-both={safer}; throughput_loss={100*thr_loss:.2f}%')

core_pass=all(passes.get(m,False) for m in proposed)
print('\nPROPOSED-METHOD ADAPTIVITY GATE:', 'PASS' if core_pass else 'FAIL - do not start full run')
