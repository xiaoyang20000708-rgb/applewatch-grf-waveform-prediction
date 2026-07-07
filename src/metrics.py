import numpy as np
DISPLAY_TO_RAW={'apGRF':'Fy_BW','mlGRF':'Fx_BW','vGRF':'Fz_BW'}
RAW_TO_CHANNEL={'Fx_BW':0,'Fy_BW':1,'Fz_BW':2}

def safe_corr(a,b):
    a=np.asarray(a).reshape(-1); b=np.asarray(b).reshape(-1)
    m=np.isfinite(a)&np.isfinite(b); a=a[m]; b=b[m]
    if len(a)<3 or np.std(a)<1e-12 or np.std(b)<1e-12: return np.nan
    return float(np.corrcoef(a,b)[0,1])

def rmse(a,b): return float(np.sqrt(np.mean((np.asarray(b)-np.asarray(a))**2)))

def relrmse_jbiomech(a,b):
    a=np.asarray(a); b=np.asarray(b); denom=0.5*((np.nanmax(a)-np.nanmin(a))+(np.nanmax(b)-np.nanmin(b)))
    return float(rmse(a,b)/denom*100) if denom>1e-12 else np.nan

def component_metrics(y_true,y_pred,component_label):
    y_true=np.asarray(y_true); y_pred=np.asarray(y_pred); x=np.linspace(0,1,y_true.shape[1])
    tp=np.max(y_true,axis=1); pp=np.max(y_pred,axis=1)
    ti=np.trapezoid(y_true,x=x,axis=1); pi=np.trapezoid(y_pred,x=x,axis=1)
    return {'component_label':component_label,'n_trials':int(y_true.shape[0]),'rmse':rmse(y_true,y_pred),'rel_rmse_pct':relrmse_jbiomech(y_true,y_pred),'r':safe_corr(y_true,y_pred),'mae':float(np.mean(np.abs(y_pred-y_true))),'peak_abs_error_bw':float(np.mean(np.abs(pp-tp))),'impulse_abs_error_norm':float(np.mean(np.abs(pi-ti)))}

def all_components(y_true,y_pred,component_order=('apGRF','mlGRF','vGRF')):
    rows=[]
    for comp in component_order:
        ci=RAW_TO_CHANNEL[DISPLAY_TO_RAW[comp]]
        rows.append(component_metrics(y_true[:,:,ci], y_pred[:,:,ci], comp))
    return rows
