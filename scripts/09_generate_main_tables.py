import sys
from pathlib import Path
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config

def ci(mean,lo,hi,d):
    return '' if pd.isna(mean) else f'{mean:.{d}f} ({lo:.{d}f}, {hi:.{d}f})'

def main():
    cfg=parse_config(); out=cfg['project_root']/'outputs/09_main_tables'; out.mkdir(parents=True,exist_ok=True)
    perf=pd.read_csv(cfg['project_root']/'outputs/08_statistical_reporting/performance_with_95ci.csv')
    rows=[]
    for _,r in perf.iterrows(): rows.append({'Task':r.task,'GRF component':r.component_label,'Input configuration':r.input_config,'Pearson r, mean (95% CI)':ci(r.r_mean,r.r_95ci_lower,r.r_95ci_upper,3),'relRMSE %, mean (95% CI)':ci(r.rel_rmse_pct_mean,r.rel_rmse_pct_95ci_lower,r.rel_rmse_pct_95ci_upper,2),'RMSE, mean (95% CI)':ci(r.rmse_mean,r.rmse_95ci_lower,r.rmse_95ci_upper,3)})
    pd.DataFrame(rows).to_csv(out/'Table_performance_with_95ci.csv',index=False,encoding='utf-8-sig')
    for src,name in [('statistical_tests_with_effect_sizes.csv','Table_statistical_tests_effect_sizes.csv'),('participant_level_variability.csv','Supplementary_Table_participant_level_variability.csv')]:
        pd.read_csv(cfg['project_root']/f'outputs/08_statistical_reporting/{src}').to_csv(out/name,index=False,encoding='utf-8-sig')
if __name__=='__main__': main()
