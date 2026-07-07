import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config
from src.metrics import component_metrics, DISPLAY_TO_RAW, RAW_TO_CHANNEL

def main():
    cfg=parse_config(); pr=cfg['project_root']; dat=pr/'outputs/04_grf3d_waveform_dataset'; pred=pr/'outputs/06_grf3d_residual_cnn/predictions'; out=pr/'outputs/07_fold_metrics'; out.mkdir(parents=True,exist_ok=True)
    y=np.load(dat/'arrays/y_grf_3d.npy'); rows=[]; acts=[a.lower() for a in cfg['activities']]; comps=cfg.get('component_order',['apGRF','mlGRF','vGRF'])
    for config in cfg['input_configs'].keys():
        yp=np.load(pred/f'{config}_y_pred.npy'); meta=pd.read_csv(pred/f'{config}_selected_metadata.csv'); meta['activity']=meta.activity.astype(str).str.lower(); meta['participant']=meta.participant.astype(str)
        for p in sorted(meta.participant.unique()):
            fm=meta.participant.values==p
            for task in ['Overall']+acts:
                tm=fm if task=='Overall' else fm & (meta.activity.values==task)
                if tm.sum()==0: continue
                for comp in comps:
                    ci=RAW_TO_CHANNEL[DISPLAY_TO_RAW[comp]]; m=component_metrics(y[tm,:,ci],yp[tm,:,ci],comp); m.update({'input_config':config,'fold_test_participant':p,'task':task}); rows.append(m)
    pd.DataFrame(rows).to_csv(out/'fold_metrics.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__': main()
