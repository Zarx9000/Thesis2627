"""Evaluator JSONs of the oracle runs -> markdown tables for docs/03_error_budget.md.

Usage: python3 tools/error_budget_table.py ~/data/results/error_budget <tag>
"""
import json
import os
import sys

d, tag = sys.argv[1], sys.argv[2]
MODES = [('yolox', 'flat_ground', 'A. YOLOX + flat ground (default)'),
         ('yolox', 'lidar_oracle', 'B. YOLOX + LiDAR range'),
         ('gt_2d_oracle', 'flat_ground', 'C. GT 2D boxes + flat ground'),
         ('gt_2d_oracle', 'lidar_oracle', 'D. GT 2D boxes + LiDAR range')]
pct = lambda x: f'{100 * x:.0f}%' if x is not None else '-'  # noqa: E731
m_ = lambda x: f'{x:.2f}' if x is not None else '-'  # noqa: E731
runs = {}
for im, rs, name in MODES:
    p = os.path.join(d, f'{tag}_{im}_{rs}.json')
    if os.path.exists(p):
        runs[name] = json.load(open(p))

bins = [b['bin'] for b in next(iter(runs.values()))['stages']['lifted']['by_range']]
print('### Lifted, default gate (2 m + 5% of range): recall / precision, mean error [m]\n')
print('| mode | all | ' + ' | '.join(bins) + ' | frames |')
print('|---|---|' + '---|' * len(bins) + '---|')
for name, s in runs.items():
    st = s['stages']['lifted']
    print(f"| {name} | {pct(st['recall'])} / {pct(st['precision'])} | " +
          ' | '.join(f"{pct(b['recall'])}, {m_(b['err'])} m" for b in st['by_range']) + f" | {s['frames']} |")

for gate in ['0.5 m', '1 m', '2 m', '4 m', '10% range']:
    print(f'\n### Lifted, gate {gate}: recall / precision per range bin\n')
    print('| mode | all | ' + ' | '.join(bins) + ' |')
    print('|---|---|' + '---|' * len(bins))
    for name, s in runs.items():
        g = s['stages']['lifted']['by_threshold'][gate]
        print(f"| {name} | {pct(g['recall'])} / {pct(g['precision'])} | " +
              ' | '.join(f"{pct(b['recall'])} / {pct(b['precision'])}" for b in g['by_range']) + ' |')

print('\n### Error split of pairs within 4 m: radial bias / mean |radial| / mean |lateral| [m]\n')
print('| mode | ' + ' | '.join(bins) + ' |')
print('|---|' + '---|' * len(bins))
for name, s in runs.items():
    print(f'| {name} | ' + ' | '.join(f"{m_(e['radial_bias'])} / {m_(e['radial_abs'])} / {m_(e['lateral_abs'])}"
                                     for e in s['stages']['lifted']['error_split']) + ' |')

print('\n### Tracked, default gate: recall / precision\n')
print('| mode | all | ' + ' | '.join(bins) + ' |')
print('|---|---|' + '---|' * len(bins))
for name, s in runs.items():
    st = s['stages']['tracked']
    print(f"| {name} | {pct(st['recall'])} / {pct(st['precision'])} | " +
          ' | '.join(f"{pct(b['recall'])}" for b in st['by_range']) + ' |')

s = runs[MODES[0][2]]
im = s['image_2d']
print(f"\n### 2D detector (YOLOX vs projected GT), {im['n_gt_boxes']} GT boxes, {im['n_det_boxes']} YOLOX boxes\n")
print('| | all | ' + ' | '.join(bins) + ' |')
print('|---|---|' + '---|' * len(bins))
for k in ['iou_0.3', 'iou_0.5']:
    print(f"| recall {k.replace('_', ' ')} (precision) | {pct(im[k]['recall'])} ({pct(im[k]['precision'])}) | " +
          ' | '.join(pct(b['recall']) for b in im[k]['by_range']) + ' |')
print('| bottom edge YOLOX - GT, mean (mean abs) [px] | | ' +
      ' | '.join(f"{m_(b['mean'])} ({m_(b['mean_abs'])})" for b in im['bottom_edge_px']) + ' |')
print('\n### Decomposition (mode A): p_2d / p_3d given 2d / p_3d\n')
print('| | ' + ' | '.join(bins) + ' |')
print('|---|' + '---|' * len(bins))
for k in ['n_visible', 'p_2d', 'p_3d_given_2d', 'p_3d']:
    for name, s in runs.items():
        if name != MODES[0][2] and not (k == 'p_3d_given_2d' and 'LiDAR' in name and 'YOLOX' in name):
            continue
        f = (lambda x: str(x)) if k == 'n_visible' else pct
        print(f'| {k} ({name[:2]}) | ' + ' | '.join(f(e[k]) for e in s['decomposition']) + ' |')
