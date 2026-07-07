from pathlib import Path
import argparse, yaml

def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args = parser.parse_args()
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    for key in ['project_root', 'dataset_root', 'trial_manifest', 'alignment_pipeline_path']:
        cfg[key] = Path(cfg[key]).expanduser().resolve()
    return cfg
