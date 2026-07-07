import sys, json
from pathlib import Path
from datetime import datetime
import pandas as pd, numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config

def main():
    cfg=parse_config(); out=cfg['project_root']/'outputs/03_alignment_qc'; out.mkdir(parents=True,exist_ok=True)
    qc=pd.read_csv(cfg['project_root']/'outputs/02_alignment/alignment_log.csv'); qc['is_success']=qc['status'].astype(str).str.lower().eq('ok')
    qc['flag_alignment_failed']=~qc['is_success']; qc['flag_overlap_low']=qc['is_success']&(pd.to_numeric(qc['overlap_coverage'],errors='coerce')<0.90)
    qc['aligned_csv_exists']=qc['aligned_csv_path'].apply(lambda x: Path(str(x)).exists() if pd.notna(x) else False); qc['flag_missing_aligned_csv']=qc['is_success']&(~qc['aligned_csv_exists'])
    checks=[]
    for _,r in qc[qc['is_success']].iterrows():
        item={'manifest_row_index':r['manifest_row_index'],'participant':r['participant'],'activity':r['activity'],'trial_key':r['trial_key'],'aligned_csv_path':r['aligned_csv_path']}
        try:
            df=pd.read_csv(r['aligned_csv_path']); num=df.select_dtypes(include=[np.number]); item.update({'csv_readable':True,'has_nan':bool(num.isna().any().any()),'has_inf':bool(np.isinf(num.to_numpy()).any())})
        except Exception as e: item.update({'csv_readable':False,'csv_error':repr(e),'has_nan':False,'has_inf':False})
        checks.append(item)
    if checks: qc=qc.merge(pd.DataFrame(checks),on=['manifest_row_index','participant','activity','trial_key','aligned_csv_path'],how='left')
    for c in ['csv_readable','has_nan','has_inf']: qc[c]=qc.get(c,False).fillna(False)
    qc['flag_csv_not_readable']=qc['is_success']&(~qc['csv_readable']); qc['flag_nan']=qc['is_success']&qc['has_nan']; qc['flag_inf']=qc['is_success']&qc['has_inf']
    flags=['flag_alignment_failed','flag_overlap_low','flag_missing_aligned_csv','flag_csv_not_readable','flag_nan','flag_inf']; qc['n_flags']=qc[flags].sum(axis=1)
    qc['qc_decision']='pass'; hard=qc['flag_alignment_failed']|qc['flag_missing_aligned_csv']|qc['flag_csv_not_readable']|qc['flag_nan']|qc['flag_inf']; qc.loc[hard,'qc_decision']='exclude'; qc.loc[(qc.qc_decision=='pass')&(qc.n_flags>0),'qc_decision']='review'; qc['qc_notes']=qc.apply(lambda r:';'.join([f for f in flags if r[f]]),axis=1)
    qc.to_csv(out/'alignment_qc_flags.csv',index=False,encoding='utf-8-sig'); (out/'alignment_qc_summary.json').write_text(json.dumps({'created_at':datetime.now().isoformat(timespec='seconds'),'qc_decision_counts':qc.qc_decision.value_counts().to_dict()},indent=2),encoding='utf-8')
if __name__=='__main__': main()
