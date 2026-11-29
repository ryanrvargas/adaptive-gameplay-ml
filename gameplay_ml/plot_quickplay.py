"""Create paper figures using only the archived E05-E08 aggregate metrics."""

import argparse
import csv
from pathlib import Path

import numpy as np
from gameplay_ml.plot_results import BLUE, GRAY, INK, TEAL, MODELS, LABELS, plt, read_models, save, style


AUTO = 'AutoGluon (two families)'
SELECTED = 'XGBoost (tuned)'


def load_metrics(root):
    baseline = read_models(root / 'E05' / 'model_comparison.csv')
    tuned = read_models(root / 'E06' / 'tuned_comparison.csv')
    with (root / 'E06' / 'candidate_metrics.csv').open(newline='', encoding='utf-8-sig') as file:
        candidates = {(r['model'], r['candidate']): r for r in csv.DictReader(file)}
    for name in MODELS:
        original = candidates[(name, tuned[name]['original_candidate'])]
        tuned[name]['original_ap_std'] = original['average_precision_std']
    auto = read_models(root / 'E07' / 'model_comparison.csv')['AutoGluon']
    test = {}
    for group in ('manual', 'automl'):
        with (root / 'E08' / group / 'test_metrics.csv').open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                key = (row['model'], row['group'])
                if key in test:
                    raise ValueError('Duplicate holdout row.')
                expected = {'all': 44109, 'seen_in_training': 36079, 'not_seen_in_training': 8030}
                if int(row['test_rows']) != expected[row['group']] or sum(int(row[k]) for k in ['tn', 'fp', 'fn', 'tp']) != expected[row['group']]:
                    raise ValueError('Unexpected holdout counts.')
                test[key] = row
    names = ['Dummy'] + [f'{n} ({v})' for n in MODELS for v in ('untuned', 'tuned')] + [AUTO]
    if set(test) != {(n, g) for n in names for g in ['all', 'seen_in_training', 'not_seen_in_training']}:
        raise ValueError('Missing holdout model or subgroup.')
    for n in MODELS:
        if abs(float(baseline[n]['average_precision_mean']) - float(tuned[n]['average_precision_baseline'])) > 1e-6:
            raise ValueError('E05 and E06 baselines do not match.')
    return baseline, tuned, auto, test


def tuning_plot(baseline, tuned, output):
    x = np.arange(3)
    old = [float(tuned[n]['average_precision_baseline']) for n in MODELS]
    new = [float(tuned[n]['average_precision_tuned']) for n in MODELS]
    old_sd = [float(tuned[n]['original_ap_std']) for n in MODELS]
    new_sd = [float(tuned[n]['average_precision_tuned_std']) for n in MODELS]
    fig, ax = plt.subplots(figsize=(7.1, 3.9), layout='constrained')
    style(ax, 'Quickplay: tuning improves the tree models', 'Mean loss average precision (AP)')
    # Use both the original and tuned settings rerun on Windows in E06.
    ax.bar(x-.18, old, .34, color=GRAY, yerr=old_sd, capsize=3, label='Untuned')
    ax.bar(x+.18, new, .34, color=BLUE, yerr=new_sd, capsize=3, label='Tuned')
    ax.axhline(float(baseline['Dummy']['average_precision_mean']), color='#596875', linestyle='--', label='Dummy AP')
    for i, (a,b,sd) in enumerate(zip(old,new,new_sd)):
        ax.text(i+.18,b+sd+.025,f'+{b-a:.3f}',ha='center',fontsize=9,color=INK,weight='bold')
    ax.set_xticks(x,LABELS)
    ax.set_ylim(0,1)
    ax.legend(loc='upper left', frameon=False, ncol=3, fontsize=9)
    save(fig, output, 'quickplay_tuning')


def holdout_plot(baseline, tuned, auto, test, output):
    names = [n+' (tuned)' for n in MODELS] + [AUTO]
    val = [float(tuned[n]['average_precision_tuned']) for n in MODELS] + [float(auto['average_precision_mean'])]
    held = [float(test[(n,'all')]['average_precision']) for n in names]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(7.1, 3.9), layout='constrained')
    style(ax, 'Quickplay: validation and later held-out attempts', 'Loss average precision (AP)')
    ax.bar(x-.18,val,.34,color=GRAY,label='Validation mean')
    ax.bar(x+.18,held,.34,color=TEAL,label='Held-out test')
    ax.axhline(float(baseline['Dummy']['average_precision_mean']),color='#687581',linestyle=':',label='Validation dummy')
    ax.axhline(float(test[('Dummy','all')]['average_precision']),color=INK,linestyle='--',label='Test dummy')
    for i,a in enumerate(held):
        ax.text(i+.18,a+.015,f'{a:.3f}',ha='center',fontsize=9,color=INK)
    ax.set_xticks(x,LABELS+['AutoGluon\n(two families)'])
    ax.set_ylim(0,1)
    ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
    save(fig,output,'quickplay_validation_vs_test')


def subgroup_plot(test, output):
    fig, axes = plt.subplots(1,2,figsize=(7.1,3.8),layout='constrained')
    fig.suptitle('Tuned XGBoost: held-out outcomes by player history', fontsize=12,weight='bold',color=INK)
    for ax,group,title in zip(axes,['seen_in_training','not_seen_in_training'],['Seen in training','Absent from training']):
        r = test[(SELECTED,group)]
        counts = np.array([[int(r['tn']),int(r['fp'])],[int(r['fn']),int(r['tp'])]])
        rates = counts / counts.sum(axis=1,keepdims=True)
        ax.imshow(rates,vmin=0,vmax=1,cmap='Blues')
        for a in range(2):
            for b in range(2):
                ax.text(b,a,f'{counts[a,b]:,}\n({rates[a,b]:.1%})',ha='center',va='center',
                        color='white' if rates[a,b]>.55 else INK,fontsize=10,weight='bold')
        ax.set_title(f"{title}\n{int(r['test_rows']):,} attempts · AP {float(r['average_precision']):.3f}",fontsize=10,color=INK)
        ax.set_xticks([0,1],['Win','Loss']); ax.set_yticks([0,1],['Win','Loss'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.tick_params(length=0)
    save(fig,output,'quickplay_subgroup_confusion')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments',type=Path,default=Path('docs/experiments'))
    parser.add_argument('--output',type=Path,default=Path('results/quickplay_figures'))
    args=parser.parse_args()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','svg.hashsalt':'quickplay_e08','axes.labelcolor':INK,'text.color':INK})
    baseline,tuned,auto,test=load_metrics(args.experiments)
    args.output.mkdir(parents=True,exist_ok=False)
    tuning_plot(baseline,tuned,args.output)
    holdout_plot(baseline,tuned,auto,test,args.output)
    subgroup_plot(test,args.output)
    print(f'Saved three quickplay figures as PNG and SVG in {args.output}')


if __name__=='__main__':
    main()
