import sys, json
from pathlib import Path
from datetime import datetime
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import parse_config
from src.data_utils import to_bool, resolve_manifest_path

def main():
    cfg=parse_config(); out=cfg['project_root']/ 'outputs/01_manifest_screening'; out.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(cfg['trial_manifest'])
    required=['participant','activity','trial_key','wrist_file','waist_file','fp_file','triad_complete']
    miss=[c for c in required if c not in m.columns]
    if miss: raise RuntimeError(f'Missing manifest columns: {miss}')
    m['activity_clean']=m['activity'].astype(str).str.lower().str.strip(); m['participant_clean']=m['participant'].astype(str).str.strip(); m['triad_complete_bool']=m['triad_complete'].apply(to_bool)
    activities=[a.lower() for a in cfg['activities']]
    d=m[m['triad_complete_bool'] & m['activity_clean'].isin(activities)].copy().reset_index(drop=True)
    for col in ['wrist_file','waist_file','fp_file']:
        d[col+'_full_path']=d[col].apply(lambda x: str(resolve_manifest_path(x,cfg['dataset_root'])) if resolve_manifest_path(x,cfg['dataset_root']) else '')
        d[col+'_exists']=d[col+'_full_path'].apply(lambda x: Path(x).exists() if x else False)
    valid=d[d['wrist_file_exists'] & d['waist_file_exists'] & d['fp_file_exists']].copy().reset_index(drop=True); valid['sample_index']=range(len(valid))
    d.to_csv(out/'locomotor_triad_manifest_all_candidates.csv',index=False,encoding='utf-8-sig')
    valid.to_csv(out/'locomotor_triad_manifest.csv',index=False,encoding='utf-8-sig')
    d[~(d['wrist_file_exists'] & d['waist_file_exists'] & d['fp_file_exists'])].to_csv(out/'missing_file_check.csv',index=False,encoding='utf-8-sig')
    summary={'created_at':datetime.now().isoformat(timespec='seconds'),'manifest_rows':int(len(m)),'candidate_trials':int(len(d)),'valid_trials':int(len(valid)),'activity_counts':valid['activity_clean'].value_counts().to_dict(),'participant_counts':valid['participant_clean'].value_counts().to_dict()}
    (out/'manifest_screening_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
