import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config
from src.metrics import all_components

def main():
    cfg=parse_config(); pr=cfg['project_root']; dat=pr/'outputs/04_grf3d_waveform_dataset'; arr=dat/'arrays'; out=pr/'outputs/05_grf3d_baseline_models'; pred=out/'predictions'; pred.mkdir(parents=True,exist_ok=True)
    y=np.load(arr/'y_grf_3d.npy'); meta=pd.read_csv(dat/'metadata_grf3d.csv'); meta['activity']=meta.activity.astype(str).str.lower(); meta['participant']=meta.participant.astype(str)
    comps=cfg.get('component_order',['apGRF','mlGRF','vGRF']); participants=sorted(meta.participant.unique()); summary=[]; trials=[]
    for name in ['global_mean','activity_mean']:
        yp=np.zeros_like(y)
        for test in participants:
            tm=meta.participant.values==test; tr=~tm; ytr=y[tr]; yte=y[tm]; mt=meta.loc[tr].reset_index(drop=True); mte=meta.loc[tm].reset_index(drop=True); gm=ytr.mean(axis=0); fold_pred=np.zeros_like(yte)
            if name=='global_mean': fold_pred[:]=gm
            else:
                for i,act in enumerate(mte.activity.values):
                    am=mt.activity.values==act; fold_pred[i]=ytr[am].mean(axis=0) if am.sum()>0 else gm
            yp[tm]=fold_pred
            for row in all_components(yte,fold_pred,comps): row.update({'model_name':name,'fold_test_participant':test,'task':'Overall','level':'fold'}); summary.append(row)
            for li,gi in enumerate(np.where(tm)[0]):
                for row in all_components(y[gi:gi+1],fold_pred[li:li+1],comps): row.update({'model_name':name,'participant':meta.iloc[gi].participant,'activity':meta.iloc[gi].activity,'fold_test_participant':test,'waveform_index':int(meta.iloc[gi].get('waveform_index',gi)),'level':'trial'}); trials.append(row)
        np.save(pred/f'{name}_y_pred.npy',yp)
        for row in all_components(y,yp,comps): row.update({'model_name':name,'task':'Overall','level':'overall'}); summary.append(row)
    pd.DataFrame(summary).to_csv(out/'grf3d_baseline_summary.csv',index=False,encoding='utf-8-sig'); pd.DataFrame(trials).to_csv(out/'grf3d_baseline_trial_metrics.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__': main()
