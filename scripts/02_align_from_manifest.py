import sys, json, traceback, importlib.util
from pathlib import Path
from datetime import datetime
import pandas as pd, numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config

def load_module(path):
    spec=importlib.util.spec_from_file_location('alignment_pipeline', path); mod=importlib.util.module_from_spec(spec); sys.modules['alignment_pipeline']=mod; spec.loader.exec_module(mod); return mod

def main():
    cfg=parse_config(); pr=cfg['project_root']; out=pr/'outputs/02_alignment'; ad=out/'aligned_csvs'; ad.mkdir(parents=True,exist_ok=True)
    ap=load_module(cfg['alignment_pipeline_path']); man=pd.read_csv(pr/'outputs/01_manifest_screening/locomotor_triad_manifest.csv')
    rows=[]; target_fs=float(cfg['target_fs'])
    for i,r in man.iterrows():
        participant=str(r.get('participant_clean',r['participant'])); activity=str(r.get('activity_clean',r['activity'])).lower(); trial=int(r['trial_key'])
        wp,wap,fp=Path(r['wrist_file_full_path']),Path(r['waist_file_full_path']),Path(r['fp_file_full_path']); op=ad/f'{participant}_{activity}_trial{trial:04d}_aligned.csv'
        log={'manifest_row_index':int(i),'participant':participant,'activity':activity,'trial_key':trial,'wrist_file':str(wp),'waist_file':str(wap),'force_file':str(fp),'aligned_csv_path':str(op)}
        try:
            tr=ap.TrialPaths(participant=participant,activity=activity,trial_num=trial,force_fp=fp,waist_fp=wap,wrist_fp=wp)
            res=ap.align_one_trial(tr=tr,target_fs=target_fs,xcorr_max_lag=float(cfg['alignment']['xcorr_max_lag']),min_coverage=float(cfg['alignment']['min_coverage']))
            df=res.get('df');
            if df is None: raise RuntimeError("align_one_trial returned no dataframe")
            df.to_csv(op,index=False,encoding='utf-8-sig')
            lag=res.get('lag',np.nan)
            log.update({'status':'ok','error':'','traceback':'','alignment_method':res.get('method',''),'lag':lag,'estimated_lag_ms':float(lag)/target_fs*1000 if pd.notna(lag) else np.nan,'overlap_coverage':res.get('coverage',np.nan),'cross_correlation_quality':res.get('corr',np.nan),'peak_orig':res.get('peak_orig',np.nan),'peak_win':res.get('peak_win',np.nan),'n':res.get('n',len(df))})
        except Exception as e:
            log.update({'status':'failed','error':repr(e),'traceback':traceback.format_exc(),'alignment_method':'','lag':np.nan,'estimated_lag_ms':np.nan,'overlap_coverage':np.nan,'cross_correlation_quality':np.nan,'peak_orig':np.nan,'peak_win':np.nan,'n':np.nan})
        rows.append(log); print(i+1, len(man), log['status'])
    d=pd.DataFrame(rows); d.to_csv(out/'alignment_log.csv',index=False,encoding='utf-8-sig'); d[d.status!='ok'].to_csv(out/'alignment_failure_reasons.csv',index=False,encoding='utf-8-sig')
    (out/'alignment_summary.json').write_text(json.dumps({'created_at':datetime.now().isoformat(timespec='seconds'),'status_counts':d['status'].value_counts().to_dict()},indent=2),encoding='utf-8')
if __name__=='__main__': main()
