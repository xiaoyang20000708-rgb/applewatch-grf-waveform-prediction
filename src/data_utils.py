from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d

def to_bool(x):
    if isinstance(x, bool): return x
    if x is None: return False
    return str(x).strip().lower() in {'true','1','yes','y'}

def resolve_manifest_path(path_value, dataset_root):
    if path_value is None or str(path_value).strip() == '': return None
    s = str(path_value).strip()
    server_root = '/home/805478/Dataset'
    dataset_root = Path(dataset_root)
    if s.startswith(server_root): return dataset_root / s.replace(server_root, '', 1).lstrip('/')
    p = Path(s)
    return p if p.is_absolute() else dataset_root / p

def estimate_body_weight_n(row):
    for col in ['body_mass_kg','mass_kg','weight_kg']:
        if col in row.index:
            try:
                v=float(row[col])
                if np.isfinite(v) and v>0: return v*9.80665
            except Exception: pass
    for col in ['aligned_csv_path','force_file','wrist_file','waist_file']:
        if col in row.index:
            for part in Path(str(row[col])).parts:
                if part.startswith('P') and '-' in part:
                    toks=part.split('-')
                    if len(toks)>=4:
                        try: return float(toks[-1])*9.80665
                        except Exception: pass
    return np.nan

def find_stance_indices(force_z, threshold=50.0):
    contact=np.asarray(force_z)>threshold
    if not contact.any(): return None, None
    idx=np.where(contact)[0]
    breaks=np.where(np.diff(idx)>1)[0]
    starts=np.r_[idx[0], idx[breaks+1]]
    ends=np.r_[idx[breaks], idx[-1]]
    j=int(np.argmax(ends-starts+1))
    return int(starts[j]), int(ends[j])

def interpolate_to_points(time, values, n_points=101):
    time=np.asarray(time,dtype=float); values=np.asarray(values,dtype=float)
    if len(time)<2 or abs(time[-1]-time[0])<1e-12: raise ValueError('Invalid time vector for interpolation')
    tn=(time-time[0])/(time[-1]-time[0])
    return interp1d(tn, values, kind='linear', bounds_error=False, fill_value='extrapolate', axis=0)(np.linspace(0,1,n_points))

def first_existing_column(df, candidates):
    for c in candidates:
        if c in df.columns: return c
    raise RuntimeError(f'None of these columns were found: {candidates}')
