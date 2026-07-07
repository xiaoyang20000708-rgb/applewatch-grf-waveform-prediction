import sys, random
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config
from src.models import GRF3DDataset, ResidualCNN3D
from src.metrics import all_components

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def choose_validation_participant(trainval_meta):
    counts=trainval_meta.groupby('participant').size(); med=counts.median(); an=trainval_meta.groupby('participant')['activity'].nunique(); target=trainval_meta['activity'].nunique(); cand=counts.index[an[counts.index]==target].tolist() or counts.index.tolist(); return (counts.loc[cand]-med).abs().sort_values().index[0]

def standardize_x(Xtr,Xv,Xte):
    mean=Xtr.reshape(-1,Xtr.shape[-1]).mean(axis=0); sd=Xtr.reshape(-1,Xtr.shape[-1]).std(axis=0); sd[sd<1e-8]=1.0
    return (Xtr-mean.reshape(1,1,-1))/sd.reshape(1,1,-1),(Xv-mean.reshape(1,1,-1))/sd.reshape(1,1,-1),(Xte-mean.reshape(1,1,-1))/sd.reshape(1,1,-1),mean,sd

def static_features(meta, acts, stance_mean=None, stance_sd=None):
    ids={a:i for i,a in enumerate(acts)}; oh=np.zeros((len(meta),len(acts)))
    for i,a in enumerate(meta.activity.astype(str).str.lower().values):
        if a in ids: oh[i,ids[a]]=1
    st=meta['stance_duration_s'].astype(float).values.reshape(-1,1) if 'stance_duration_s' in meta.columns else np.zeros((len(meta),1))
    if stance_mean is None: stance_mean=float(st.mean())
    if stance_sd is None: stance_sd=float(st.std())
    if stance_sd<1e-8: stance_sd=1.0
    return np.concatenate([oh,(st-stance_mean)/stance_sd],axis=1),stance_mean,stance_sd

def activity_mean(y,meta,acts):
    gm=y.mean(axis=0); d={'_global':gm}
    for a in acts:
        m=meta.activity.values==a; d[a]=y[m].mean(axis=0) if m.sum()>0 else gm
    return d

def mean_for_meta(meta,d):
    out=np.zeros((len(meta),101,3))
    for i,a in enumerate(meta.activity.values): out[i]=d.get(a,d['_global'])
    return out

def train_fold(Xtr,Ytr,Str,Xv,Yv,Sv,settings,device):
    model=ResidualCNN3D(Xtr.shape[-1],Str.shape[1],tuple(settings['filters']),float(settings['dropout'])).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=float(settings['learning_rate']),weight_decay=float(settings['weight_decay'])); lossfn=nn.MSELoss()
    tl=DataLoader(GRF3DDataset(Xtr,Str,Ytr),batch_size=int(settings['batch_size']),shuffle=True); vl=DataLoader(GRF3DDataset(Xv,Sv,Yv),batch_size=int(settings['batch_size']),shuffle=False)
    best=np.inf; state=None; patience=0; logs=[]; best_epoch=-1
    for epoch in range(1,int(settings['max_epochs'])+1):
        model.train(); train=[]
        for xb,sb,yb in tl:
            xb,sb,yb=xb.to(device),sb.to(device),yb.to(device); opt.zero_grad(); l=lossfn(model(xb,sb),yb); l.backward(); opt.step(); train.append(l.item())
        model.eval(); val=[]
        with torch.no_grad():
            for xb,sb,yb in vl:
                val.append(lossfn(model(xb.to(device),sb.to(device)),yb.to(device)).item())
        tr=float(np.mean(train)); va=float(np.mean(val)); logs.append({'epoch':epoch,'train_loss':tr,'val_loss':va})
        if va<best-1e-8: best=va; best_epoch=epoch; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; patience=0
        else: patience+=1
        if patience>=int(settings['patience']): break
    model.load_state_dict(state); return model,pd.DataFrame(logs),best_epoch,best

def predict(model,X,S,settings,device):
    dl=DataLoader(GRF3DDataset(X,S),batch_size=int(settings['batch_size']),shuffle=False); out=[]; model.eval()
    with torch.no_grad():
        for xb,sb,_ in dl: out.append(model(xb.to(device),sb.to(device)).cpu().numpy())
    return np.concatenate(out,axis=0)

def main():
    cfg=parse_config(); set_seed(int(cfg['seed'])); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pr=cfg['project_root']; dat=pr/'outputs/04_grf3d_waveform_dataset'; arr=dat/'arrays'; out=pr/'outputs/06_grf3d_residual_cnn'; pred=out/'predictions'; mdl=out/'saved_models'; logs_dir=out/'training_logs'
    for d in [out,pred,mdl,logs_dir]: d.mkdir(parents=True,exist_ok=True)
    y=np.load(arr/'y_grf_3d.npy'); meta=pd.read_csv(dat/'metadata_grf3d.csv'); meta['activity']=meta.activity.astype(str).str.lower(); meta['participant']=meta.participant.astype(str)
    acts=[a.lower() for a in cfg['activities']]; comps=cfg.get('component_order',['apGRF','mlGRF','vGRF']); participants=sorted(meta.participant.unique()); settings=cfg['model']
    summary=[]; trials=[]; fold_rows=[]; log_frames=[]
    for config_name,fn in cfg['input_configs'].items():
        X=np.load(arr/fn); yp_all=np.zeros_like(y)
        for test in participants:
            test_m=meta.participant.values==test; trainval_m=~test_m; val=choose_validation_participant(meta.loc[trainval_m].copy()); val_m=meta.participant.values==val; train_m=trainval_m & (~val_m)
            Xtr,Xv,Xte,_,_=standardize_x(X[train_m],X[val_m],X[test_m]); ytr,yv,yte=y[train_m],y[val_m],y[test_m]
            mt=meta.loc[train_m].reset_index(drop=True); mv=meta.loc[val_m].reset_index(drop=True); mte=meta.loc[test_m].reset_index(drop=True)
            Str,sm,ss=static_features(mt,acts); Sv,_,_=static_features(mv,acts,sm,ss); Ste,_,_=static_features(mte,acts,sm,ss)
            md=activity_mean(ytr,mt,acts); ymtr=mean_for_meta(mt,md); ymv=mean_for_meta(mv,md); ymte=mean_for_meta(mte,md)
            model,lg,bep,bval=train_fold(Xtr,(ytr-ymtr).reshape(ytr.shape[0],-1),Str,Xv,(yv-ymv).reshape(yv.shape[0],-1),Sv,settings,device)
            lg['input_config']=config_name; lg['fold_test_participant']=test; lg['val_participant']=val; log_frames.append(lg)
            pred_res=predict(model,Xte,Ste,settings,device).reshape(yte.shape[0],101,3); ypred=ymte+pred_res; yp_all[test_m]=ypred
            torch.save(model.state_dict(),mdl/f'{config_name}_test_{test}.pt')
            for row in all_components(yte,ypred,comps): row.update({'model_name':'grf3d_activity_residual_cnn','input_config':config_name,'fold_test_participant':test,'task':'Overall','level':'fold'}); summary.append(row)
            for li,gi in enumerate(np.where(test_m)[0]):
                for row in all_components(y[gi:gi+1],ypred[li:li+1],comps): row.update({'model_name':'grf3d_activity_residual_cnn','input_config':config_name,'participant':meta.iloc[gi].participant,'activity':meta.iloc[gi].activity,'fold_test_participant':test,'val_participant':val,'waveform_index':int(meta.iloc[gi].get('waveform_index',gi)),'level':'trial'}); trials.append(row)
            fold_rows.append({'input_config':config_name,'fold_test_participant':test,'val_participant':val,'n_train':int(train_m.sum()),'n_val':int(val_m.sum()),'n_test':int(test_m.sum()),'best_epoch':int(bep),'best_val_loss':float(bval)})
            print(config_name,test,'done')
        np.save(pred/f'{config_name}_y_pred.npy',yp_all); np.save(pred/f'{config_name}_y_true.npy',y); meta.to_csv(pred/f'{config_name}_selected_metadata.csv',index=False,encoding='utf-8-sig')
        for row in all_components(y,yp_all,comps): row.update({'model_name':'grf3d_activity_residual_cnn','input_config':config_name,'fold_test_participant':'all','task':'Overall','level':'overall'}); summary.append(row)
    pd.DataFrame(summary).to_csv(out/'grf3d_residual_cnn_summary.csv',index=False,encoding='utf-8-sig'); pd.DataFrame(trials).to_csv(out/'grf3d_residual_cnn_trial_metrics.csv',index=False,encoding='utf-8-sig'); pd.DataFrame(fold_rows).to_csv(out/'grf3d_residual_cnn_fold_summary.csv',index=False,encoding='utf-8-sig')
    if log_frames: pd.concat(log_frames,ignore_index=True).to_csv(logs_dir/'grf3d_residual_cnn_training_logs.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__': main()
