"""
Table of the channel-count study: segmentation IoU against the number of greedy voltages, with the detector's boxes and
with ground-truth boxes, mean and std (ddof 1) over the three segmenter seeds. Reads the eval_*.json files that main_seg_eval.py
wrote through bash_files/launch_greedyk_seg.sh:
    python main_greedyk_table.py --recipes clean aug        # -> docs/paper/tables/greedyk_iou.csv
Columns: iou_pred_box = full image, the detector's own boxes (level full_det); iou_gt_box = full image, ground-truth boxes
(full_oracle); iou_gt_box_roi = the same inside the box crop (roi_oracle, the "(a)" column of docs/paper/results_summary.md).
Detector-seed spread (final recipe, SAM2.1 + box): one row per channel count, the segmenter of seed 0 for every detector seed, so
the std (ddof 1) is over detectors alone and every detector weighs the same:
    python main_greedyk_table.py --det_seeds 42 1 2         # -> docs/paper/tables/greedyk_iou_detseeds.csv
greedyk_iou.csv has ONE detector (seed 42) per channel count, so its three segmenters share their boxes and its std leaves the detector
out; greedyk_iou_detseeds.csv is the curve of docs/paper/figure_data/channel_count/. Do not mix numbers of the two tables.
"""
import os
import csv
import json
import argparse
import numpy as np

MODELS = ['sam2unet', 'sam2box', 'zoomnext']
CHANNELS = [1, 3, 4, 7, 10, 15, 20, 24]
LEVELS = {'iou_pred_box': 'full_det', 'iou_gt_box': 'full_oracle', 'iou_gt_box_roi': 'roi_oracle'}


def get_args_parser():
    parser = argparse.ArgumentParser('Channel-count table')
    parser.add_argument('--recipes', type=str, nargs='+', default=['clean', 'aug'], choices=['clean', 'aug'])
    parser.add_argument('--results_dir', type=str, default='results')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--out', type=str, default='', help='default docs/paper/tables/greedyk_iou.csv, with --det_seeds greedyk_iou_detseeds.csv')
    parser.add_argument('--det_seeds', type=int, nargs='+', default=[], help='tabulate these detector seeds instead of the segmenter seeds')
    return parser


def det_seed_rows(args):
    rows = []
    for k in [c for c in CHANNELS if c != 24]:
        row = dict(recipe='final', model='sam2box', channels=k, n_det_seeds=len(args.det_seeds))
        for c in ('iou_pred_box', 'iou_gt_box'):
            v = []
            for d in args.det_seeds:
                tag = '' if d == 42 else f'_d{d}'
                path = os.path.join(args.results_dir, f'seg_greedyk_aug{tag}', 'sam2box_s0', f'seg_sam2box_ec{k}f{tag}_s0', f'eval_{LEVELS[c]}.json')
                with open(path) as f:
                    e = json.load(f)
                want = f"sel{k}g_aug_A{'' if d == 42 else f'_s{d}'}_m99"
                assert e['det_run'] == want, f"{path} used the boxes of {e['det_run']}, not {want}"
                v.append(float(e['summary']['IoU']))
            row[c] = round(float(np.mean(v)), 4)
            row[c + '_std'] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0
            row.update({f'{c}_det{d}': round(x, 4) for d, x in zip(args.det_seeds, v)})
        rows.append(row)
    return rows


def write(rows, out):
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main(args):
    args.out = args.out or f"docs/paper/tables/greedyk_iou{'_detseeds' if args.det_seeds else ''}.csv"
    if args.det_seeds:
        rows = det_seed_rows(args)
        write(rows, args.out)
        for r in rows:
            print(f"{r['channels']:3d} ch | " + ' | '.join(f"{c} {r[c]:.3f} +- {r[c + '_std']:.3f} ({' '.join(format(r[f'{c}_det{d}'], '.3f') for d in args.det_seeds)})"
                                                           for c in ('iou_pred_box', 'iou_gt_box')))
        print(f"wrote {args.out} ({len(rows)} rows)")
        return
    rows = []
    for recipe in args.recipes:
        for m in MODELS:
            for k in CHANNELS:
                vals = {c: [] for c in LEVELS}
                info = None
                for s in args.seeds:
                    run = f"seg_{m}_ec{k}{'f' if recipe == 'aug' else ''}_s{s}"
                    d = os.path.join(args.results_dir, f'seg_greedyk_{recipe}', f'{m}_s{s}', run)
                    for c, lvl in LEVELS.items():
                        path = os.path.join(d, f'eval_{lvl}.json')
                        if os.path.exists(path):
                            with open(path) as f:
                                e = json.load(f)
                            vals[c].append(float(e['summary']['IoU']))
                            info = e if lvl == 'full_det' else info
                if info is None:
                    continue
                row = dict(recipe='reference' if recipe == 'clean' else 'final', model=m, channels=k, detector=info['det_run'], n_seeds=len(vals['iou_pred_box']))
                for c, v in vals.items():
                    row[c] = round(float(np.mean(v)), 4)
                    row[c + '_std'] = round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0
                row.update(frames_without_box=info['n_frames_no_roi'], boxes=info['n_det_rois'], fp_boxes=info['n_fp_rois'])
                rows.append(row)
    assert rows, f"no eval_*.json under {args.results_dir}/seg_greedyk_*"
    write(rows, args.out)
    for r in rows:
        print(f"{r['recipe']:9s} {r['model']:9s} {r['channels']:3d} ch | pred box {r['iou_pred_box']:.3f} +- {r['iou_pred_box_std']:.3f} | "
              f"GT box {r['iou_gt_box']:.3f} +- {r['iou_gt_box_std']:.3f} | n = {r['n_seeds']}")
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == '__main__':
    main(get_args_parser().parse_args())
