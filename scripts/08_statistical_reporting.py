import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config
from src.stats_utils import fisher_z, fisher_ci, mean_ci, bonferroni, kendalls_w, safe_wilcoxon, rank_biserial

def performance_summary(df, groups):
    rows=[]
    for keys,g in df.groupby(groups,dropna=False):
        if not isinstance(keys,tuple): keys=(keys,)
        row=dict(zip(groups,keys)); n,rm,rsd,rlo,rhi,zm,zsd=fisher_ci(g['r']); row.update({'n_folds':n,'r_mean':rm,'r_sd':rsd,'r_95ci_lower':rlo,'r_95ci_upper':rhi,'z_mean':zm,'z_sd':zsd})
        for m in ['rmse','rel_rmse_pct','mae','peak_abs_error_bw','impulse_abs_error_norm']:
            if m in g.columns:
                n,mean,sd,lo,hi=mean_ci(g[m]); row.update({f'{m}_mean':mean,f'{m}_sd':sd,f'{m}_95ci_lower':lo,f'{m}_95ci_upper':hi})
        rows.append(row)
    return pd.DataFrame(rows)

def friedman_pairwise(df,unit,cond,val,name):
    piv=df.pivot_table(index=unit,columns=cond,values=val,aggfunc='mean').dropna(); conditions=list(piv.columns); rows=[]; n=len(piv); k=len(conditions)
    if n<3 or k<2: return pd.DataFrame([{'test_name':name,'comparison_type':'overall','conditions':'insufficient_data','n_units':n,'test':'Friedman','statistic':np.nan,'p_value':np.nan,'p_adjusted':np.nan,'effect_size_name':'Kendall_W','effect_size':np.nan,'significant_0.05':False}])
    if k>=3:
        stat,p=friedmanchisquare(*[piv[c].values for c in conditions]); rows.append({'test_name':name,'comparison_type':'overall','conditions':' vs '.join(map(str,conditions)),'n_units':n,'test':'Friedman','statistic':float(stat),'p_value':float(p),'p_adjusted':np.nan,'effect_size_name':'Kendall_W','effect_size':kendalls_w(stat,n,k),'significant_0.05':bool(p<0.05)})
    prs=[]; ps=[]
    for i in range(k):
        for j in range(i+1,k):
            c1,c2=conditions[i],conditions[j]; stat,p=safe_wilcoxon(piv[c1].values,piv[c2].values); prs.append({'test_name':name,'comparison_type':'pairwise','conditions':f'{c1} vs {c2}','n_units':n,'test':'Wilcoxon signed-rank','statistic':stat,'p_value':p,'p_adjusted':np.nan,'effect_size_name':'rank_biserial_correlation','effect_size':rank_biserial(piv[c1].values,piv[c2].values),'significant_0.05':False}); ps.append(p)
    adj=iter(bonferroni([p for p in ps if np.isfinite(p)]))
    for r in prs:
        if np.isfinite(r['p_value']): r['p_adjusted']=float(next(adj)); r['significant_0.05']=bool(r['p_adjusted']<0.05)
    return pd.DataFrame(rows+prs)

def participant_variability(df):
    d=df[df.task!='Overall'].copy(); rows=[]
    for (comp,cfg),g in d.groupby(['component_label','input_config']):
        part=g.groupby('fold_test_participant').agg(rel_rmse_pct=('rel_rmse_pct','mean'),rmse=('rmse','mean'),r=('r','mean')).reset_index()
        for m in ['r','rel_rmse_pct','rmse']:
            v=part[m].dropna().astype(float); rows.append({'component_label':comp,'input_config':cfg,'metric':m,'n_participants':len(v),'mean':v.mean(),'sd':v.std(ddof=1),'median':v.median(),'q1':v.quantile(.25),'q3':v.quantile(.75),'min':v.min(),'max':v.max()})
    return pd.DataFrame(rows)

def main():
    cfg=parse_config(); pr=cfg['project_root']; out=pr/'outputs/08_statistical_reporting'; out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(pr/'outputs/07_fold_metrics/fold_metrics.csv')
    for c in ['r','rmse','rel_rmse_pct','mae','peak_abs_error_bw','impulse_abs_error_norm']: df[c]=pd.to_numeric(df[c],errors='coerce') if c in df.columns else np.nan
    df['fisher_z']=fisher_z(df['r'].clip(-.999999,.999999).values)
    performance_summary(df,['task','component_label','input_config']).to_csv(out/'performance_with_95ci.csv',index=False,encoding='utf-8-sig')
    tests=[]; overall=df[df.task=='Overall']
    tests.append(friedman_pairwise(overall.groupby(['fold_test_participant','component_label'],as_index=False)['fisher_z'].mean(),'fold_test_participant','component_label','fisher_z','Overall Pearson r difference among GRF components'))
    tests.append(friedman_pairwise(overall.groupby(['fold_test_participant','input_config'],as_index=False)['fisher_z'].mean(),'fold_test_participant','input_config','fisher_z','Overall Pearson r difference among input configurations'))
    for comp in sorted(df.component_label.unique()):
        tests.append(friedman_pairwise(overall[overall.component_label==comp].groupby(['fold_test_participant','input_config'],as_index=False)['fisher_z'].mean(),'fold_test_participant','input_config','fisher_z',f'Pearson r difference among input configurations for {comp}'))
        sub=df[(df.task.isin([a.lower() for a in cfg['activities']]))&(df.component_label==comp)].groupby(['fold_test_participant','task'],as_index=False)['fisher_z'].mean(); tests.append(friedman_pairwise(sub,'fold_test_participant','task','fisher_z',f'Pearson r difference among tasks for {comp}'))
    pd.concat(tests,ignore_index=True).to_csv(out/'statistical_tests_with_effect_sizes.csv',index=False,encoding='utf-8-sig')
    participant_variability(df).to_csv(out/'participant_level_variability.csv',index=False,encoding='utf-8-sig')
    (out/'statistical_reporting_report.md').write_text("# Statistical reporting

Pearson r was Fisher-z transformed before aggregation and tests. Fold/test participant was the paired unit. Friedman tests report Kendall's W; Wilcoxon tests report rank-biserial correlation.
",encoding='utf-8')
if __name__=='__main__': main()
