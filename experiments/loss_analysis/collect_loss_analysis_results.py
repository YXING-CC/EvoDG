"""Collect the useful EvoDG loss-study outputs into ONE compact upload ZIP.
No training, no PyTorch, no changes to the original results.
Usage: python collect_loss_analysis_results.py /path/to/folder/containing/summary.csv
Or place this script in that folder and run without arguments.
"""
import argparse
import csv
import json
from pathlib import Path
import zipfile
import tempfile

ROOT_FILES = ('summary.csv','summary.txt','fold_results.csv','paired_differences.csv','run_config.json')
DIAGNOSTICS = {
    'loss_curves': ('summary.csv',),
    'gradient_conflicts': ('cosine_summary.csv','magnitude_summary.csv'),
    'graph_evolution': ('window_summary.csv','gate_summary.csv'),
}
RUN_FILES = (
    'completed.json',
    'loss_curves/epoch_history.csv',
    'gradient_conflicts/pairwise_gradients.csv',
    'gradient_conflicts/gradient_magnitudes.csv',
    'graph_evolution/window_summary.csv',
    'graph_evolution/gate_by_window.csv',
)

def csv_rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def resolve_root(root):
    if (root/'summary.csv').is_file() and list(root.glob('scenario_*/full')):
        return root
    candidates=[p.parent for p in root.glob('*/summary.csv') if list(p.parent.glob('scenario_*/full'))]
    if len(candidates)==1:return candidates[0]
    raise SystemExit('Please specify the exact results folder containing summary.csv and scenario_1/full.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results_dir',nargs='?',default='.')
    ap.add_argument('--output',default=None,help='ZIP path; defaults to loss_analysis_for_paper.zip in results folder')
    a=ap.parse_args()
    root=resolve_root(Path(a.results_dir).expanduser().resolve())
    out=Path(a.output).expanduser().resolve() if a.output else root/'loss_analysis_for_paper.zip'
    if out.exists():raise SystemExit(f'ZIP already exists: {out}. Use --output to choose another name.')
    if out.suffix.lower()!='.zip':raise SystemExit('Output filename must end in .zip')
    selected=set(); missing=[]; warnings=[]
    def add(p, required=True):
        if p.is_file():selected.add(p)
        elif required:missing.append(str(p.relative_to(root)))
    for f in ROOT_FILES:add(root/f)
    rows=csv_rows(root/'summary.csv')
    expected_cfg=['full','aux0','aux06','smooth0','smooth02','shared0','shared02','res0','res010','geo0','geo010']
    scenarios=sorted(root.glob('scenario_*'))
    scenarios=[p for p in scenarios if p.is_dir()]
    if not scenarios:raise SystemExit('No scenario directories found.')
    for sc in scenarios:
        full=sc/'full'
        if not full.is_dir():
            warnings.append(f'{sc.name}: no full configuration')
            continue
        scenario=sc.name.split('_',1)[1]
        by_cfg={r['config']:r for r in rows if str(r.get('scenario'))==scenario}
        for name in expected_cfg:
            rec=by_cfg.get(name)
            if rec is None:warnings.append(f'{sc.name}/{name}: absent from summary.csv')
            elif rec.get('complete','').lower()!='true':
                warnings.append(f'{sc.name}/{name}: {rec.get("completed_runs","?")}/{rec.get("expected_runs","?")} completed runs')
        add(full/'fold_results.csv')
        # Aggregate diagnostics ONLY for full. No PNGs from the ten variants.
        for d, files in DIAGNOSTICS.items():
            for f in files:add(full/d/f)
            for p in sorted((full/d).glob('*.png')):add(p)
        # Small run-level CSVs preserve exact data for redraws and audit.
        # Never collect model weights, EEG arrays or all graph NPZs.
        runs=sorted((p for p in full.glob('repeat_*_fold_*') if p.is_dir() and (p/'completed.json').is_file()),
                    key=lambda p:(int(p.name.split('_')[3]),int(p.name.split('_')[1])))
        if not runs:warnings.append(f'{sc.name}/full: no completed fold folders')
        for run in runs:
            for f in RUN_FILES:
                add(run/f,required=not f.startswith('gradient_conflicts/'))
        if runs:
            # The existing example/class-mean plots use this first completed fold.
            add(runs[0]/'graph_evolution'/'adjacency_means_and_examples.npz',required=False)
        # Partition metadata is small; excludes actual input data and checkpoints.
        for p in sorted((sc/'partitions').glob('fold_*.json')):add(p)
    lines=['EvoDG loss-analysis evidence package','Source: '+root.name,
           'Original results unchanged. No checkpoint files or raw EEG included.',
           'Root summary.csv: all loss-weight settings; classification metrics in percent.',
           'Full diagnostic summaries: aggregated across completed folds and repeats.',
           'Fold examples and class-mean graph images: first completed fold/repeat only.',
           '', 'COMPLETENESS WARNINGS:']+(warnings or ['None detected from summary.csv'])+[
           '', 'MISSING EXPECTED FILES (diagnostics may be disabled or incomplete):']+(missing or ['None'])+[
           '', 'INCLUDED FILES:']+[str(p.relative_to(root)) for p in sorted(selected)]
    out.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation avoids overwriting any previous package.
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(selected):z.write(p,p.relative_to(root).as_posix())
        z.writestr('READ_ME_FIRST.txt','\n'.join(lines)+'\n')
    with zipfile.ZipFile(out) as z:
        bad=z.testzip()
        if bad:raise RuntimeError(f'ZIP verification failed: {bad}')
    print(f'Created: {out}\nCollected {len(selected)} files ({out.stat().st_size/1024/1024:.2f} MB).')
    if warnings or missing:
        print('Some results are incomplete or missing; see READ_ME_FIRST.txt inside the ZIP.')
    print('Upload this single ZIP for analysis. No training required.')

if __name__=='__main__':main()
