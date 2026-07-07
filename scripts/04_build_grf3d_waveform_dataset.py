import sys, json
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config
from src.data_utils import estimate_body_weight_n, find_stance_indices, interpolate_to_points, first_existing_column

def main():
    cfg=parse_config(); out=cfg['project_root']/'outputs/04_grf3d_waveform_dataset'; arr=out/'arrays'; arr.mkdir(parents=True,exist_ok=True)
    qc=pd.read_csv(cfg['project_root']/'outputs/03_alignment_qc/alignment_qc_flags.csv'); cand=qc[qc.qc_decision.isin(['pass','review'])].copy()
    wrist_cols=['wrist_accX','wrist_accY','wrist_accZ','wrist_gyroX','wrist_gyroY','wrist_gyroZ','wrist_acc_mag']; waist_cols=['waist_accX','waist_accY','waist_accZ','waist_gyroX','waist_gyroY','waist_gyroZ','waist_acc_mag']
    Xw,Xa,Xwa,Y,rows=[],[],[],[],[]; npt=int(cfg['n_points']); thr=float(cfg['force_threshold_n']); q=cfg['waveform_qc']
    for _,r in cand.iterrows():
        base={'participant':r['participant'],'activity':str(r['activity']).lower(),'trial_key':int(r['trial_key']),'aligned_csv_path':r['aligned_csv_path'],'alignment_qc_decision':r.get('qc_decision',''),'alignment_qc_notes':r.get('qc_notes','')}
        try:
            df=pd.read_csv(r['aligned_csv_path']); time_col=first_existing_column(df,['time_s','time','t']); fx=first_existing_column(df,['force_x_N','force_X_N','Fx_N','force_x','Fx']); fy=first_existing_column(df,['force_y_N','force_Y_N','Fy_N','force_y','Fy']); fz=first_existing_column(df,['force_z_N','force_Z_N','Fz_N','force_z','Fz'])
            req=[time_col,fx,fy,fz]+wrist_cols+waist_cols
            for c in req: df[c]=pd.to_numeric(df[c],errors='coerce')
            if df[req].isna().any().any(): raise RuntimeError('NaN in required numeric columns')
            s,e=find_stance_indices(df[fz].to_numpy(float),thr)
            if s is None: raise RuntimeError('no_stance_detected')
            st=df.iloc[s:e+1]; t=st[time_col].to_numpy(float); dur=float(t[-1]-t[0])
            if dur<float(q['min_stance_duration_s']) or dur>float(q['max_stance_duration_s']): raise RuntimeError(f'stance_duration_out_of_range: {dur:.3f}')
            bw=estimate_body_weight_n(r)
            if not np.isfinite(bw) or bw<=0: raise RuntimeError('body_weight_unavailable')
            force=interpolate_to_points(t, st[[fx,fy,fz]].to_numpy(float)/bw, npt); peak=float(np.max(force[:,2]))
            if peak<float(q['min_peak_vgrf_bw']) or peak>float(q['max_peak_vgrf_bw']): raise RuntimeError(f'peak_vgrf_bw_out_of_range: {peak:.3f}')
            w=interpolate_to_points(t,st[wrist_cols].to_numpy(float),npt); a=interpolate_to_points(t,st[waist_cols].to_numpy(float),npt)
            wi=len(Y); Xw.append(w); Xa.append(a); Xwa.append(np.concatenate([w,a],axis=1)); Y.append(force); base.update({'waveform_index':wi,'status':'ok','error':'','body_weight_n':bw,'stance_duration_s':dur,'peak_vgrf_bw':peak})
        except Exception as e: base.update({'waveform_index':np.nan,'status':'failed','error':repr(e)})
        rows.append(base)
    meta=pd.DataFrame(rows); ok=meta[meta.status=='ok'].copy().sort_values('waveform_index').reset_index(drop=True)
    Xw=np.stack(Xw); Xa=np.stack(Xa); Xwa=np.stack(Xwa); Y=np.stack(Y)
    np.save(arr/'X_wrist.npy',Xw); np.save(arr/'X_waist.npy',Xa); np.save(arr/'X_wrist_waist.npy',Xwa); np.save(arr/'y_grf_3d.npy',Y); np.savez_compressed(arr/'grf3d_waveform_dataset.npz',X_wrist=Xw,X_waist=Xa,X_wrist_waist=Xwa,y_grf_3d=Y)
    meta.to_csv(out/'waveform_metadata_all.csv',index=False,encoding='utf-8-sig'); ok.to_csv(out/'metadata_grf3d.csv',index=False,encoding='utf-8-sig')
    summary={'created_at':datetime.now().isoformat(timespec='seconds'),'n_successful_waveforms':int(len(ok)),'array_shapes':{'X_wrist':list(Xw.shape),'X_waist':list(Xa.shape),'X_wrist_waist':list(Xwa.shape),'y_grf_3d':list(Y.shape)},'activity_counts':ok.activity.value_counts().to_dict()}
    (out/'waveform_dataset_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
