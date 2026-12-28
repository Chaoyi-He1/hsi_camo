'''Arm 'cam': the segmenter fed with the dataset's own RGB/<id>.jpg, the input of the --rgb_images detectors.'''
import json
import numpy as np
import pytest
import torch

pytest.importorskip('py_sod_metrics')
import main_det
import main_seg
import main_seg_eval
from data_loader.cube_cache import build_cube_cache
from data_loader.my_dataset import HyperCOD_data
from data_loader.roi_crops import HyperCOD_roi, build_crop_cache, seg_collate_fn
from models.seg_models import build_front_end
from models.seg_stem import IMAGENET_MEAN, IMAGENET_STD
from tests.conftest import write_sample
from tests.test_main_seg import _det_ckpt
from tests.test_main_seg_eval import BoxEcho, FP_BOX, OBJ_BOX, _eval_args, _write_run

KW = dict(grow=2.0, min_side=8, min_area=10, num_workers=0)
ROI = {'rois': [[16, 6, 30, 20, 0.9]], 'boxes': [[19, 9, 27, 17, 0.9]]}


def _det(root, path, *argv):
    ck = torch.load(_det_ckpt(root, path, *argv), weights_only=False)
    a = main_det.get_args_parser().parse_args([]); a.__dict__.update(ck['args'])
    return a, HyperCOD_data(split='train', **main_det.dataset_kwargs(a)), ck['model']


def _cam_cache(root, tmp_path, arms=('cam',)):
    split = tmp_path / 'val.json'; split.write_text(json.dumps({'seed': 0, 'n_val': 1, 'val_ids': ['10']}))
    files = {}
    for arm in arms:
        for s, frame in (('train', '3'), ('val', '10')):
            p = tmp_path / f'rois_{arm}_{s}.json'; p.write_text(json.dumps({frame: ROI}))
            files.setdefault(arm, {})[s] = str(p)
    build_crop_cache(str(root), str(tmp_path / 'crops'), files, split_file=str(split), **KW)
    return tmp_path / 'crops'


def test_cam_items_are_the_jpeg_the_detector_reads(synthetic_root, tmp_path):
    '''No cube cache is built: the crop cache holds JPEG windows, and an item equals the --rgb_images loader's fp16 values bit for bit.'''
    root, _, _ = synthetic_root
    ds = HyperCOD_roi(str(_cam_cache(root, tmp_path)), 'val', 'cam', roi_min=0, canvas=32, train=False)
    full = HyperCOD_data(str(root), split='train', ids=['10'], crop_size=0, rgb_images=True, out_dtype='float16')[0][0]     # [3, H, W]
    assert len(ds) == 2                                                          # the oracle ROI and the matched detector ROI
    for img, mask, box_map, valid, meta in (ds[0], ds[1]):
        x1, y1, x2, y2 = [int(v) for v in meta['roi']]
        want = full[:, y1:y2, x1:x2]
        assert img.shape == (3, 32, 32) and img.dtype == np.float16 and meta['s'] == 1.0
        np.testing.assert_array_equal(img[:, valid[0] > 0].reshape(3, *want.shape[1:]), want)
        assert want.std() > 0 and mask.sum() == 36


def test_cam_cannot_share_a_cache_with_the_cube_arms(synthetic_root, tmp_path):
    with pytest.raises(AssertionError, match='cannot share'):
        _cam_cache(synthetic_root[0], tmp_path, arms=('raw', 'cam'))


def test_cam_front_end_and_its_detector_go_together(synthetic_root, tmp_path):
    root, _, _ = synthetic_root
    rgb, raw = _det(root, tmp_path / 'rgb_A' / 'm', '--rgb_images'), _det(root, tmp_path / 'raw_A' / 'm', '--raw-bands')
    fe = build_front_end('cam', *rgb[:2])
    x = torch.rand(2, 3, 8, 8).half()
    want = (x.float() - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    assert fe.n_out == 3 and torch.allclose(fe(x), want) and fe(x).dtype == torch.float32
    with pytest.raises(AssertionError, match='takes RGB frames'):
        fe(torch.rand(1, 133, 8, 8))
    for arm, det in (('cam', raw), ('raw', rgb), ('rgb', rgb), ('ec3', rgb)):
        det[0].name = 'det'
        with pytest.raises(AssertionError, match='rgb_images'):
            build_front_end(arm, *det[:2])
        with pytest.raises(AssertionError, match='rgb_images'):
            main_seg.check_arm(arm, det[0])


def test_cam_stem_fold_is_the_identity(synthetic_root, tmp_path):
    root, _, _ = synthetic_root
    a, ds, _ = _det(root, tmp_path / 'rgb_A' / 'm', '--rgb_images')
    items = HyperCOD_roi(str(_cam_cache(root, tmp_path)), 'train', 'cam', roi_min=0, canvas=32, train=False)
    P, q, r2 = main_seg.fit_arm_rgb_map(build_front_end('cam', a, ds), items, ds.wavelens, torch.device('cpu'), n_pixels=2000, n_items=2)
    np.testing.assert_allclose(P, np.eye(3), atol=1e-5); np.testing.assert_allclose(q, 0, atol=1e-5); np.testing.assert_allclose(r2, 1, atol=1e-6)


def test_cam_runs_are_scored_on_the_jpegs_and_not_with_cube_runs(synthetic_root, tmp_path, monkeypatch):
    root, _, _ = synthetic_root
    write_sample(str(root), 'test', '8', np.random.default_rng(1))
    cam = _det_ckpt(root, tmp_path / 'rgb_det' / 'model_best', '--rgb_images')
    seen = []
    monkeypatch.setattr(main_seg_eval, 'build_seg_model', lambda a, n_in, P, q: BoxEcho(n_in))
    monkeypatch.setattr(main_seg_eval, 'load_detector', lambda path, a, dev: (None, _args_of(path, a), path.split('/')[-2]))
    predict = main_seg_eval.predict
    monkeypatch.setattr(main_seg_eval, 'predict', lambda m, fe, items, *a, **k: seen.extend(i[0].shape for i in items) or predict(m, fe, items, *a, **k))
    rois = {'7': {'rois': [[18.5, 8.5, 27.5, 17.5, 0.9], [0.5, 34.5, 9.5, 43.5, 0.4]], 'boxes': [OBJ_BOX + [0.9], FP_BOX + [0.4]], 'gt_boxes': [OBJ_BOX]},
            '8': {'rois': [], 'boxes': [], 'gt_boxes': [OBJ_BOX]}}
    for run in ('rgb_det', 'raw_det'):
        (tmp_path / f'rois_{run}_test.json').write_text(json.dumps(rois))
    _write_run(tmp_path, 'c_s0', 'cam', 0, cam)
    main_seg_eval.main(_eval_args(root, tmp_path, tmp_path, '--runs', 'c_s0'))       # no cube cache exists: only JPEGs are read
    iou = {lvl: json.loads((tmp_path / 'seg' / 'c_s0' / f'eval_{lvl}.json').read_text())['summary']['IoU'] for lvl in main_seg_eval.LEVELS}
    assert iou['full_oracle'] == pytest.approx(1.0) and iou['full_det'] == pytest.approx(0.25)
    assert seen and set(seen) == {(3, 32, 32)}
    build_cube_cache(str(root), 'test', num_workers=0)
    _write_run(tmp_path, 'r_s0', 'raw', 0, _det_ckpt(root, tmp_path / 'raw_det' / 'model_best', '--raw-bands'))
    with pytest.raises(AssertionError, match='separate calls'):
        main_seg_eval.main(_eval_args(root, tmp_path, tmp_path, '--runs', 'c_s0', 'r_s0'))


def _args_of(path, cli):
    '''The detector's flags as main_det_rois.load_detector returns them, without a network behind the checkpoint stub.'''
    import main_det_rois
    return main_det_rois.detector_args(torch.load(path, weights_only=False)['args'], cli)
