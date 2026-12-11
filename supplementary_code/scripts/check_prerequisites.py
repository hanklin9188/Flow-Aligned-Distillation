"""Read-only path preflight. Does not load a model or dataset."""
from pathlib import Path
import os, sys

def main():
    missing=[]
    for key in ('FAD_WORKSPACE_ROOT','FAD_TEACHER_CKPT','FAD_CANONICAL_ROOT','FAD_TRAIN_SPLIT','FAD_VAL_SPLIT'):
        value=os.environ.get(key,'')
        exists=bool(value) and Path(value).exists()
        print(f'[{"ok" if exists else "missing"}] {key}')
        if not exists: missing.append(key)
    teacher=os.environ.get('FAD_TEACHER_CKPT','')
    canonical=os.environ.get('FAD_CANONICAL_ROOT','')
    paths=[]
    if teacher: paths.append((Path(teacher)/'config.json','teacher config'))
    if canonical:
        paths += [(Path(canonical)/'phase1_atlas'/name,name) for name in ('atlas_state.pt','final_structure_prior.pt','sharing_policy.json')]
    for path,label in paths:
        exists=path.is_file();print(f'[{"ok" if exists else "missing"}] {label}')
        if not exists: missing.append(label)
    print('Path existence does not certify historical checkpoint, split or geometry identity.')
    return 2 if missing else 0

if __name__=='__main__':
    raise SystemExit(main())
