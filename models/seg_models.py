'''
Stage-2 segmentation models (spec §5.4) and the arm front end that feeds them.

  build_front_end(arm, det_args, dataset)  p99-scaled 133-band canvas [B, 133, c, c] -> the arm's channels [B, N, c, c]
  build_seg_model(args, n_in, P, q)        SAM2UNetSeg | SAM2BoxSeg | ZoomNeXtSeg, all with one API:
      forward(x [B, n_in + 1, c, c], box_xyxy [B, 4] canvas px) -> list of logits [B, 1, c, c]
                                            (index 0 = main output, deep-supervision outputs after it)
      loss(outputs, mask [B, 1, c, c])  -> (total tensor, {name: float})
      param_groups(args)                -> AdamW param groups, the folded stem at args.stem_lr
      set_progress(t)                   -> training progress t in [0, 1] (ZoomNeXt's UAL weight; a no-op elsewhere)

The input x is cat(front_end(img) * valid, box_map) (train_eval_seg.seg_inputs); (P, q) is the arm's least-squares map
from its channels to the ImageNet-normalised pseudo-RGB render (seg_stem.fit_rgb_map), folded into each model's
pretrained RGB stem (seg_stem.fold_stem) so the network sees the pseudo-RGB image at initialisation (spec §3).
'''
import os
import sys
import math
import types
import warnings
import contextlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.filter_bank import build_filter_bank
from models.seg_stem import pseudo_rgb, imagenet_normalize, fold_stem
from third_party.sam2_unet.sam2unet import SAM2UNet, build_hiera_trunk, structure_loss

ARM_PCA = {f'ec{k}': k for k in (1, 3, 4, 7, 10, 15, 20, 24)}   # whitened channels of the arm's detector (--pca-channels)
ARMS = ('raw', *ARM_PCA, 'cam', 'rgb')                # cam: the dataset's camera JPEG; rgb: pseudo-RGB rendered from the cube

SAM2UNET_CFG = 'configs/sam2/sam2_hiera_l.yaml'       # pip sam2's SAM2 v1 Hiera-L config (SAM2-UNet uses v1, not 2.1)
SAM2UNET_CKPT = 'weights/pretrained/sam2_hiera_large.pt'


class ArmFrontEnd(nn.Module):
    '''
    The arm's fixed sensor model on the GPU: raw / ec10 / ec24 = the detector's FilterBank (standardised raw bands, or
    the EC readings whitened to 10 / 24 channels), rgb = the pseudo-RGB render normalised with the ImageNet mean/std,
    cam = the dataset's own RGB frame (/255, the input of the --rgb_images detectors) normalised the same way.
    Nothing here trains: every parameter is frozen and the module stays in eval mode whatever train() is called with.
    The computation runs in fp32 with autocast off. Under the bf16 autocast of training the whitened channels would
    otherwise be off by up to 0.34 (ec10) / 0.43 (ec24) standardised units on a real window (recon, fb_check.py); in
    fp32 they are the reference values (the detectors themselves saw fp16-rounded channels).
    '''

    def __init__(self, arm, fb=None, wavelens=None):
        super(ArmFrontEnd, self).__init__()
        assert arm in ARMS, f"arm must be one of {ARMS}, got {arm!r}"
        self.arm = arm
        self.fb = fb
        if arm == 'rgb':
            assert wavelens is not None, "the rgb arm needs the band centres (dataset.wavelens)"
            self.wavelens = np.asarray(wavelens, dtype=np.float64)                         # [133] nm
            self.n_out = 3
        elif arm == 'cam':
            self.n_out = 3
        else:
            assert fb is not None, f"arm '{arm}' needs its detector's FilterBank"
            self.n_out = fb.n_channels
        for p in self.parameters():
            p.requires_grad_(False)
        super(ArmFrontEnd, self).train(False)

    def train(self, mode=True):
        # a fixed sensor model: always eval (FilterBank has no train-mode behaviour that Stage 2 wants)
        return super(ArmFrontEnd, self).train(False)

    def forward(self, x):
        '''x: [B, 133, h, w] p99-scaled bands (cam: [B, 3, h, w] RGB / 255), any float dtype -> [B, N, h, w] float32'''
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()                                                                  # [B, 133, h, w]
            if self.arm == 'cam':
                assert x.shape[1] == 3, f"arm 'cam' takes RGB frames [B, 3, h, w], got {tuple(x.shape)}: a crop cache or test set of cubes?"
                y = imagenet_normalize(x)                                                  # [B, 3, h, w]
            elif self.fb is None:
                y = imagenet_normalize(pseudo_rgb(x, self.wavelens))                       # [B, 3, h, w]
            else:
                y = self.fb(x)                                                             # [B, N, h, w]
        return y.float()


def check_filter_bank(fb, det_state):
    '''
    Assert that a rebuilt FilterBank equals the one stored in the detector checkpoint (det_state = ckpt['model'], keys
    'filter_bank.<buffer>'), so the arm's channels are those its detector saw (spec §3, §9). Equality up to float rounding
    (rtol 1e-5): the checkpoints of the EMA detectors (main_det --ema, before 2026-10-21) hold the constant buffers after
    thousands of x * d + x * (1 - d) updates, 1e-7 away from the rebuilt values; a wrong detector differs at O(1).
    '''
    ref = {k[len('filter_bank.'):]: v for k, v in det_state.items() if k.startswith('filter_bank.')}
    own = fb.state_dict()
    assert set(ref) == set(own), f"filter bank tensors differ from the detector checkpoint: rebuilt {sorted(own)}, checkpoint {sorted(ref)}"
    bad = [k for k in own if own[k].shape != ref[k].shape
           or not torch.allclose(own[k].cpu().float(), ref[k].cpu().float(), rtol=1e-5, atol=1e-6)]
    assert not bad, f"rebuilt filter bank != detector checkpoint in {bad} (wrong --det_ckpt for this arm, or changed band stats?)"


def build_front_end(arm, det_args, dataset, det_state=None):
    '''
    The arm's front end, rebuilt from its detector's arguments exactly as Stage 1 built it (filter_bank.build_filter_bank).
      arm        'raw' | 'ec<K>' | 'cam' | 'rgb'
      det_args   the detector checkpoint's args as a Namespace (main_det_rois.detector_args: parser defaults overlaid
                 with ckpt['args']); rgb uses the raw detector raw133_A (its ROIs; only the band centres matter)
      dataset    a HyperCOD_data built with main_det.dataset_kwargs(det_args): it supplies the band statistics, the EC
                 response matrix of the detector's voltages and wavelens
      det_state  optional detector state dict (ckpt['model']): the rebuilt FilterBank must equal its 'filter_bank.*'
    Returns an ArmFrontEnd with .n_out = N (133 / 10 / 24 / 3).
    '''
    assert arm in ARMS, f"arm must be one of {ARMS}, got {arm!r}"
    raw = bool(getattr(det_args, 'raw_bands', False))
    k = int(getattr(det_args, 'pca_channels', 0) or 0)
    cam = bool(getattr(det_args, 'rgb_images', False))
    assert cam == (arm == 'cam'), f"arm '{arm}' and its detector disagree: rgb_images={cam} (arm 'cam' <-> a --rgb_images detector)"
    if arm == 'cam':
        pass
    elif arm in ('raw', 'rgb'):
        assert raw, f"arm '{arm}' needs the raw-band detector (--raw-bands, raw133_A); this detector uses EC readings ({k} whitened channels)"
    else:
        assert not raw, f"arm '{arm}' needs an EC detector; this one is the raw-band detector"
        assert k == ARM_PCA[arm], f"arm '{arm}' needs a detector with --pca-channels {ARM_PCA[arm]}, this one has {k}"
    if arm == 'rgb':
        fe = ArmFrontEnd(arm, wavelens=dataset.wavelens)
    elif arm == 'cam':
        fe = ArmFrontEnd(arm)
    else:
        fb, volts = build_filter_bank(det_args, dataset)
        if det_state is not None:
            check_filter_bank(fb, det_state)
        fe = ArmFrontEnd(arm, fb=fb)
        expect = dataset.n_bands if arm == 'raw' else ARM_PCA[arm]
        assert fe.n_out == expect, f"arm '{arm}' front end gives {fe.n_out} channels, expected {expect}"
    print(f"front end '{arm}': {fe.n_out} channels" + (" (pseudo-RGB, ImageNet-normalised)" if arm == 'rgb' else " (camera RGB, ImageNet-normalised)" if arm == 'cam' else
                                                      f" (FilterBank {fe.fb.n_readings} readings -> {fe.fb.n_channels} channels)"))
    return fe


def param_groups_by_name(model, args, stem_prefix, lr=None):
    '''
    AdamW groups over the trainable parameters, by name: 'decay' (weights, args.weight_decay), 'no_decay' (biases and
    1-D tensors such as norms, no decay, as main_det.build_optimizer) and 'stem' (the folded input conv, every tensor
    whose name starts with stem_prefix, at args.stem_lr without decay: it starts from the pretrained RGB kernel, and
    main_det keeps its rebuilt first conv out of the decay too). lr defaults to args.lr. Empty groups are dropped;
    each group carries a 'name' for logging.
    '''
    lr = args.lr if lr is None else lr
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    stem = [p for n, p in named if n.startswith(stem_prefix)]
    assert stem, f"no trainable parameter under '{stem_prefix}'"
    rest = [(n, p) for n, p in named if not n.startswith(stem_prefix)]
    decay = [p for n, p in rest if p.ndim > 1 and not n.endswith('.bias')]
    no_decay = [p for n, p in rest if p.ndim <= 1 or n.endswith('.bias')]
    groups = [{'name': 'decay', 'params': decay, 'lr': lr, 'weight_decay': args.weight_decay},
              {'name': 'no_decay', 'params': no_decay, 'lr': lr, 'weight_decay': 0.0},
              {'name': 'stem', 'params': stem, 'lr': args.stem_lr, 'weight_decay': 0.0}]
    return [g for g in groups if g['params']]


class SAM2UNetSeg(nn.Module):
    '''
    SAM2-UNet (vendored, third_party/sam2_unet): the SAM2 v1 Hiera trunk, frozen, with a trainable bottleneck adapter in
    front of every block, four RFB modules and a U-Net decoder. The trunk's 3-channel patch-embed conv
    (Conv2d(3, 144, 7, stride 4, pad 3) for Hiera-L) is replaced by the folded (n_in + 1)-channel stem, trainable.
    The box enters only through the box channel of x, so box_xyxy is unused.
    Outputs, all [B, 1, c, c] logits: [main (stride-4 head), side1 (stride 16), side2 (stride 8)].
    Loss: SAM2-UNet's structure loss (weighted BCE + weighted IoU) summed over the three outputs.
    args: sam2unet_cfg (hydra config of the pip sam2 package, default SAM2 v1 Hiera-L; the tests pass
          'configs/sam2/sam2_hiera_t.yaml'), sam2unet_ckpt (SAM2 v1 checkpoint, default SAM2UNET_CKPT; '' or 'none' keeps
          the trunk random, for tests only), lr, stem_lr, weight_decay.
    '''
    STEM = 'net.encoder.patch_embed.proj.'

    def __init__(self, args, n_in, P, q):
        super(SAM2UNetSeg, self).__init__()
        cfg = getattr(args, 'sam2unet_cfg', None) or SAM2UNET_CFG
        ckpt = getattr(args, 'sam2unet_ckpt', None)
        ckpt = SAM2UNET_CKPT if ckpt is None else ckpt
        ckpt = None if ckpt in ('', 'none') else ckpt
        assert ckpt is None or os.path.exists(ckpt), f"SAM2 v1 checkpoint {ckpt} not found: run bash bash_files/setup_third_party.sh"
        self.n_in = n_in
        self.net = SAM2UNet(build_hiera_trunk(cfg, ckpt))                       # trunk frozen; adapters, RFB, decoder trainable
        self.net.up4.requires_grad_(False)                                      # defined but never called upstream: keep it out of the optimiser
        old = self.net.encoder.patch_embed.proj                                 # pretrained RGB stem Conv2d(3, C, 7, 4, 3)
        assert old.in_channels == 3, f"expected the RGB patch-embed conv, got {old}"
        self.net.encoder.patch_embed.proj = fold_stem(old, P, q, n_extra=1)    # Conv2d(n_in + 1, C, 7, 4, 3), box slice zero
        self.net.encoder.patch_embed.proj.requires_grad_(True)                  # swapped in AFTER the trunk freeze: trainable
        print(f"SAM2UNetSeg: {cfg}, trunk {'from ' + ckpt if ckpt else 'RANDOM (no checkpoint)'}, stem {self.net.encoder.patch_embed.proj}")

    def forward(self, x, box_xyxy=None):
        '''x: [B, n_in + 1, c, c] (arm channels + box channel), c a multiple of 32 -> [main, side1, side2] logits [B, 1, c, c]'''
        assert x.shape[1] == self.n_in + 1, f"expected {self.n_in} + 1 input channels, got {x.shape[1]}"
        # Hiera tiles its 8 x 8 window position embedding over the stride-4 grid, so the side must be a multiple of 32
        assert x.shape[-2] % 32 == 0 and x.shape[-1] % 32 == 0, f"canvas side must be a multiple of 32, got {tuple(x.shape[-2:])}"
        out, out1, out2 = self.net(x)
        return [out, out1, out2]

    def loss(self, outputs, mask):
        '''structure_loss on every output, in fp32 (outputs come out bf16 under autocast); mask [B, 1, c, c] float in {0, 1}'''
        items, total = {}, 0.0
        with torch.autocast(mask.device.type, enabled=False):
            for name, o in zip(('main', 's16', 's8'), outputs):
                l = structure_loss(o.float(), mask.float())
                items[f'loss_{name}'] = float(l.detach())
                total = total + l
        items['loss'] = float(total.detach())
        return total, items

    def param_groups(self, args):
        # adapters, RFB and decoder at args.lr (spec §7: 1e-3), the folded stem at args.stem_lr (1e-4)
        return param_groups_by_name(self, args, self.STEM)

    def set_progress(self, t):
        pass


# ---------------------------------------------------------------------------------------------------------------------
# SAM2.1 + box prompt + LoRA
# ---------------------------------------------------------------------------------------------------------------------

SAM2_CFG = 'configs/sam2.1/sam2.1_hiera_l.yaml'             # hydra config inside the pip sam2 package (SAM2.1 Hiera-L)


class LoRALinear(nn.Module):
    '''
    Low-rank adapter around a frozen nn.Linear: y = W x + b + (alpha / r) * B(A(x)).
    A starts Kaiming-uniform and B at zero, so at initialisation the wrapped layer IS the pretrained one (the zero-shot
    model is unchanged until training moves B). W and b are frozen here; only A and B train.
    '''

    def __init__(self, base, r=8, alpha=8):
        super(LoRALinear, self).__init__()
        assert isinstance(base, nn.Linear), f"LoRALinear wraps an nn.Linear, got {type(base).__name__}"
        assert r > 0, f"LoRA rank must be positive, got {r}"
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features, self.out_features = base.in_features, base.out_features
        self.lora_A = nn.Linear(base.in_features, r, bias=False)             # [r, in]
        self.lora_B = nn.Linear(r, base.out_features, bias=False)            # [out, r]
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.scale = float(alpha) / float(r)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


def dice_bce_loss(logits, mask, smooth=1.0):
    '''
    Mean BCE over pixels plus the soft Dice loss per image, averaged over the batch (spec §7, SAM2.1 + box).
    logits, mask: [B, 1, h, w]; computed in fp32 (logits may come out of bf16 autocast). smooth keeps the Dice term
    finite and near 0 for an all-zero target with an all-zero prediction (false-positive items).
    '''
    logits, mask = logits.float(), mask.float()
    bce = F.binary_cross_entropy_with_logits(logits, mask, reduction='mean')
    prob = torch.sigmoid(logits)
    inter = (prob * mask).sum(dim=(2, 3))                                    # [B, 1]
    denom = prob.sum(dim=(2, 3)) + mask.sum(dim=(2, 3))                       # [B, 1]
    dice = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return bce, dice.mean()


class SAM2BoxSeg(nn.Module):
    '''
    Box-prompted SAM2.1 (spec §3 "SAM2.1 + box + LoRA", §5.4), built from the pip sam2 package at image size = canvas.

    Trainable: the folded N+1-channel patch-embed stem (sam.image_encoder.trunk.patch_embed.proj), LoRA (r = args.lora_r)
    on every Hiera block's attn.qkv and attn.proj (exact names: stage-change blocks also own a block-level Linear `proj`,
    which stays frozen), and the mask decoder (its conv_s0 / conv_s1 high-resolution projections included).
    Frozen: the rest of the Hiera trunk, the FPN neck, the prompt encoder, no_mem_embed, the memory modules (unused for
    single images), and the decoder's IoU and object-score heads (a mask-only loss gives them no gradient; frozen, the
    trainable set equals the set that receives gradients, which also keeps DDP free of find_unused_parameters).

    The image path is SAM2's own single-image path (sam2_base.forward_image -> _prepare_backbone_features, + no_mem_embed on
    the stride-16 level, as SAM2ImagePredictor.set_image does); the predictor itself is not used because it hard-codes the
    1024-px feature sizes. The box goes in the way SAM2ImagePredictor._predict passes it, as two points labelled 2 / 3 in
    canvas pixels (x first) plus the padding point, the path SAM2 was trained with. The decoder's single 128 x 128 (canvas /
    4) mask is upsampled bilinearly to the canvas. Built with apply_postprocessing=False: the default switches on
    dynamic_multimask_via_stability, which in eval mode can swap the single mask for a multimask one, so training and
    evaluation would see different heads. The decoder's object-score gating (NO_OBJ_SCORE in sam2_base) is not applied.

    Zero-shot control (spec §3): arm 'rgb' with P = eye(3), q = zeros(3) folds the stem into exactly the pretrained RGB
    kernel plus a zero box slice and LoRA's B is zero, so the untrained model is SAM2.1-L at image size canvas.
    '''

    def __init__(self, args, n_in, P, q):
        super(SAM2BoxSeg, self).__init__()
        from sam2.build_sam import build_sam2                                    # here, not at module top: `import sam2` initialises hydra
        canvas = int(args.canvas)
        assert canvas % 32 == 0, f"SAM2 needs a canvas divisible by 32 (Hiera stride 4 x window 8), got {canvas}"
        cfg = getattr(args, 'sam2_cfg', None) or SAM2_CFG
        ckpt = getattr(args, 'sam2_ckpt', None) or None                          # None / '' -> random init (unit tests only)
        assert ckpt is None or os.path.isfile(ckpt), f"--sam2_ckpt {ckpt} not found: run bash_files/setup_third_party.sh"
        sam = build_sam2(cfg, ckpt_path=ckpt, device='cpu', mode='train', hydra_overrides_extra=[f'++model.image_size={canvas}'],
                         apply_postprocessing=False)                             # strict load of the {"model": state_dict} file
        assert sam.image_size == canvas and tuple(sam.sam_prompt_encoder.input_image_size) == (canvas, canvas), \
            f"image size override failed: model {sam.image_size}, prompt encoder {sam.sam_prompt_encoder.input_image_size}"
        for p in sam.parameters():
            p.requires_grad = False

        # LoRA on the attention projections of every Hiera block (48 blocks in L, 12 in T)
        r = int(getattr(args, 'lora_r', 8) or 8)
        alpha = float(getattr(args, 'lora_alpha', None) or r)                   # alpha = r -> LoRA scale 1
        trunk = sam.image_encoder.trunk
        for blk in trunk.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, r, alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, r, alpha)
        self.n_lora = 2 * len(trunk.blocks)

        # N + 1-channel stem: swapped in AFTER the freeze, so the new conv's parameters stay trainable
        old = trunk.patch_embed.proj                                             # Conv2d(3, C, 7, stride 4, pad 3, bias=True)
        assert old.in_channels == 3, f"expected the pretrained RGB patch embed, got {old.in_channels} input channels"
        trunk.patch_embed.proj = fold_stem(old, P, q, n_extra=1)                 # Conv2d(n_in + 1, C, 7, 4, 3)
        assert trunk.patch_embed.proj.in_channels == n_in + 1

        # mask decoder trained, except the two heads the mask loss does not reach
        dec = sam.sam_mask_decoder
        for p in dec.parameters():
            p.requires_grad = True
        unused = [dec.iou_prediction_head] + ([dec.pred_obj_score_head] if getattr(dec, 'pred_obj_scores', False) else [])
        for m in unused:
            for p in m.parameters():
                p.requires_grad = False
        self.sam = sam
        self.n_in = int(n_in)
        self.canvas = canvas

    def set_progress(self, t):
        '''Training progress t in [0, 1] (used by ZoomNeXt's loss ramp only; nothing here depends on it).'''
        return None

    def forward(self, x, box_xyxy):
        '''
        x: [B, n_in + 1, c, c] (arm channels * valid, then the box channel); box_xyxy: [B, 4] canvas pixels of the
        pre-expansion box. Returns [logits [B, 1, c, c]] (one output, no deep supervision).
        '''
        B, C, h, w = x.shape
        assert C == self.n_in + 1, f"expected {self.n_in + 1} input channels, got {C}"
        assert h == w == self.canvas, f"SAM2BoxSeg was built for a {self.canvas} canvas, got {h} x {w}"
        assert box_xyxy.shape == (B, 4), f"box_xyxy must be [B, 4], got {tuple(box_xyxy.shape)}"
        sam = self.sam
        backbone_out = sam.forward_image(x)                                      # trunk + FPN; levels 0/1 through conv_s0/conv_s1
        _, vision_feats, _, feat_sizes = sam._prepare_backbone_features(backbone_out)   # list of [HW, B, C]
        if sam.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + sam.no_mem_embed               # single image: "no memory" embedding (predictor path)
        feats = [f.permute(1, 2, 0).reshape(B, -1, *hw) for f, hw in zip(vision_feats, feat_sizes)]
        # feats: [B, 32, c/4, c/4], [B, 64, c/8, c/8], [B, 256, c/16, c/16]
        coords = box_xyxy.to(device=x.device, dtype=torch.float32).reshape(B, 2, 2)      # [B, 2, 2] (x1, y1), (x2, y2)
        labels = torch.tensor([[2, 3]], dtype=torch.int, device=x.device).expand(B, 2)    # box corners: top-left 2, bottom-right 3
        sparse, dense = sam.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)   # [B, 3, 256], [B, 256, c/16, c/16]
        low_res, _, _, _ = sam.sam_mask_decoder(image_embeddings=feats[-1], image_pe=sam.sam_prompt_encoder.get_dense_pe(),
                                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                                multimask_output=False, repeat_image=False, high_res_features=feats[:-1])
        return [F.interpolate(low_res, size=(h, w), mode='bilinear', align_corners=False)]   # [B, 1, c, c]

    def loss(self, outputs, mask):
        bce, dice = dice_bce_loss(outputs[0], mask)
        total = bce + dice
        return total, {'bce': float(bce.detach()), 'dice': float(dice.detach())}

    def param_groups(self, args):
        '''
        AdamW groups: the folded stem at args.stem_lr without weight decay (it starts from the pretrained RGB kernel, the
        convention of Task 8's param_groups_by_name and of main_det's first conv), LoRA and the mask decoder at args.lr
        (spec §7: 1e-4 for all three).
        '''
        stem, lora, decoder = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith('sam.image_encoder.trunk.patch_embed.'):
                stem.append(p)
            elif '.lora_A.' in name or '.lora_B.' in name:
                lora.append(p)
            elif name.startswith('sam.sam_mask_decoder.'):
                decoder.append(p)
            else:
                raise AssertionError(f"unexpected trainable parameter {name}")
        return [dict(params=stem, lr=float(args.stem_lr), weight_decay=0.0, name='stem'),
                dict(params=lora, lr=float(args.lr), weight_decay=float(args.weight_decay), name='lora'),
                dict(params=decoder, lr=float(args.lr), weight_decay=float(args.weight_decay), name='decoder')]


# ---------------------------------------------------------------------------------------------------------------------
# ZoomNeXt-B2
# ---------------------------------------------------------------------------------------------------------------------

ZOOMNEXT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'third_party', 'zoomnext')
ZOOMNEXT_CKPT = 'weights/pretrained/pvtv2-b2-zoomnext.pth'                   # COD checkpoint (setup_third_party.sh)
ZOOMNEXT_SCALES = (0.5, 1.0, 1.5)                                            # image_s / image_m / image_l (main_for_image.ms_resize)


@contextlib.contextmanager
def no_cuda_query():
    '''
    ZoomNeXt's PVTv2 (methods/backbone/pvt_v2_eff.py:89, Attention.__init__) calls torch.cuda.get_device_properties('cuda')
    unconditionally to choose its SDPA kernels, so without a GPU (CPU tests, CUDA_VISIBLE_DEVICES="") construction raises
    "No CUDA GPUs are available". Stub the query during construction only, and only when CUDA is absent: the clone stays
    pristine at its pinned commit and a GPU machine takes the original path (A4500 = sm_86 -> math + mem-efficient kernels).
    '''
    orig = torch.cuda.get_device_properties
    if not torch.cuda.is_available():
        torch.cuda.get_device_properties = lambda *a, **k: types.SimpleNamespace(major=0, minor=0)
    try:
        yield
    finally:
        torch.cuda.get_device_properties = orig


def import_zoomnext(zoomnext_dir=ZOOMNEXT_DIR):
    '''
    PvtV2B2_ZoomNeXt from the git-ignored clone (bash_files/setup_third_party.sh, pinned commit). The clone is APPENDED to
    sys.path: its top-level configs/ and utils/ must not shadow anything, and only its `methods` package is imported
    (the model code needs timm and einops; ZoomNeXt's own utils/, mmengine and albumentations are not used).
    '''
    zoomnext_dir = os.path.realpath(zoomnext_dir)
    src = os.path.join(zoomnext_dir, 'methods', 'zoomnext', 'zoomnext.py')
    assert os.path.isfile(src), f"ZoomNeXt code not found at {src}: run bash_files/setup_third_party.sh"
    if zoomnext_dir not in sys.path:
        sys.path.append(zoomnext_dir)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)                       # timm.models.layers is deprecated in timm 1.x
        import methods
        from methods.zoomnext.zoomnext import PvtV2B2_ZoomNeXt
    found = os.path.realpath(os.path.dirname(methods.__file__))
    assert found == os.path.join(zoomnext_dir, 'methods'), f"`methods` was imported from {found}, not from the ZoomNeXt clone {zoomnext_dir}"
    return PvtV2B2_ZoomNeXt


def zoomnext_ual_coef(t):
    '''ZoomNeXt's uncertainty-aware loss weight: (1 - cos(pi t)) / 2, 0 -> 1 over training (get_coef, method 'cos', milestones (0, 1)).'''
    t = min(max(float(t), 0.0), 1.0)
    return (1.0 - math.cos(math.pi * t)) / 2.0


class ZoomNeXtSeg(nn.Module):
    '''
    ZoomNeXt-B2 (PvtV2B2_ZoomNeXt from third_party/zoomnext) with its image-COD checkpoint, fully fine-tuned (spec §3, §5.4).

    - Built with input_norm=False: the original PixelNormalizer holds [3, 1, 1] ImageNet buffers that cannot broadcast to
      N + 1 channels, and the ImageNet normalisation is already inside the folded stem (rgb_norm ~ P z + q).
    - The checkpoint is loaded into the 3-channel model FIRST (normalizer.* dropped; it lacks the BatchNorm
      num_batches_tracked buffers, so it is overlaid on the model's own state dict before a strict load, as ZoomNeXt's
      utils/io/params.py does), THEN encoder.patch_embed1.proj (Conv2d(3, 64, 7, stride 4, pad 3)) is folded into the
      n_in + 1-channel stem, so the fold starts from the COD-trained RGB kernel. patch_embed1.norm keeps its weights.
      Unlike the original (get_grouped_params freezes patch_embed1), every parameter trains, the stem included.
    - forward builds the multi-scale triplet from the canvas, scales 0.5 / 1.0 / 1.5 bilinear (the box channel is
      resized with it), runs ZoomNeXt's body() in both modes and returns [logits [B, 1, c, c]]; box_xyxy is unused (the
      box enters through the box channel). The module's own forward() is not used: in training it needs data['mask'] and
      returns a dict with its own loss.
    - loss = BCE + ual_coef(t) * mean(1 - |2 p - 1|^2), ZoomNeXt's own loss; t is the training progress set by
      set_progress() (train_one_epoch calls it every step), defaulting to 1 (the full weight, ZoomNeXt's forward default).
    The canvas must be divisible by 64 so that the 0.5 scale stays divisible by PVT's stride 32.
    '''

    def __init__(self, args, n_in, P, q):
        super(ZoomNeXtSeg, self).__init__()
        canvas = int(args.canvas)
        assert canvas % 64 == 0, f"ZoomNeXt needs a canvas divisible by 64 (0.5 scale / PVT stride 32), got {canvas}"
        Net = import_zoomnext(getattr(args, 'zoomnext_dir', None) or ZOOMNEXT_DIR)
        with no_cuda_query(), warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            net = Net(pretrained=False, num_frames=1, input_norm=False,
                      use_checkpoint=bool(getattr(args, 'grad_ckpt', False)))   # pretrained=False: the COD ckpt holds the whole encoder
        ckpt = getattr(args, 'zoomnext_ckpt', None) or None                     # None / '' -> random init (unit tests only)
        if ckpt is not None:
            assert os.path.isfile(ckpt), f"--zoomnext_ckpt {ckpt} not found: run bash_files/setup_third_party.sh"
            sd = torch.load(ckpt, map_location='cpu', weights_only=True)
            assert isinstance(sd, dict), f"{ckpt}: expected a plain state_dict, got {type(sd).__name__}"
            sd = {k: v for k, v in sd.items() if not k.startswith('normalizer.')}
            own = net.state_dict()
            unexpected = sorted(set(sd) - set(own))
            missing = sorted(k for k in set(own) - set(sd) if not k.endswith('num_batches_tracked'))
            assert not unexpected and not missing, f"{ckpt}: unexpected keys {unexpected[:5]}, missing keys {missing[:5]}"
            bad = [k for k in sd if tuple(sd[k].shape) != tuple(own[k].shape)]
            assert not bad, f"{ckpt}: shape mismatch on {bad[:5]}"
            own.update(sd)
            net.load_state_dict(own, strict=True)
        old = net.encoder.patch_embed1.proj                                     # Conv2d(3, 64, 7, stride 4, pad 3, bias=True)
        assert old.in_channels == 3, f"expected the RGB patch_embed1, got {old.in_channels} input channels"
        net.encoder.patch_embed1.proj = fold_stem(old, P, q, n_extra=1)         # Conv2d(n_in + 1, 64, 7, 4, 3)
        for p in net.parameters():
            p.requires_grad = True                                               # full fine-tune, stem included
        self.net = net
        self.n_in = int(n_in)
        self.canvas = canvas
        self.progress = 1.0

    def set_progress(self, t):
        '''Training progress t in [0, 1] (iteration / total iterations) for the UAL weight ramp.'''
        self.progress = float(t)

    def forward(self, x, box_xyxy=None):
        '''x: [B, n_in + 1, c, c]; box_xyxy unused (API parity). Returns [logits [B, 1, c, c]].'''
        B, C, h, w = x.shape
        assert C == self.n_in + 1, f"expected {self.n_in + 1} input channels, got {C}"
        assert h % 64 == 0 and w % 64 == 0, f"ZoomNeXt needs sides divisible by 64, got {h} x {w}"
        # SimpleASPP's global-pool branch has a BatchNorm on a [B, 64, 1, 1] map: one item gives a single value per channel,
        # which BatchNorm rejects in training (the train loader uses drop_last=True)
        assert B >= 2 or not self.training, f"ZoomNeXt trains on a batch of at least 2 items, got {B}"
        s, m, l = ZOOMNEXT_SCALES
        data = {'image_s': F.interpolate(x, size=(int(h * s), int(w * s)), mode='bilinear', align_corners=False),   # [B, C, c/2, c/2]
                'image_m': x,                                                                                        # [B, C, c, c]
                'image_l': F.interpolate(x, size=(int(h * l), int(w * l)), mode='bilinear', align_corners=False)}   # [B, C, 1.5c, 1.5c]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)                       # pvt_v2_eff's torch.backends.cuda.sdp_kernel is deprecated
            logits = self.net.body(data)                                         # [B, 1, c, c] (the image_m size)
        return [logits]

    def loss(self, outputs, mask):
        logits = outputs[0].float()
        bce = F.binary_cross_entropy_with_logits(logits, mask.float(), reduction='mean')
        prob = logits.sigmoid()
        ual = (1.0 - (2.0 * prob - 1.0).abs().pow(2)).mean()                   # pushes probabilities away from 0.5
        coef = zoomnext_ual_coef(self.progress)
        total = bce + coef * ual
        return total, {'bce': float(bce.detach()), 'ual': float(ual.detach()), 'ual_coef': float(coef)}

    def param_groups(self, args):
        '''
        AdamW groups: the stem (encoder.patch_embed1.*, the folded conv and its LayerNorm) at args.stem_lr without weight
        decay (the convention of Task 8's param_groups_by_name), the rest of the PVT encoder at args.lr *
        args.encoder_lr_mult (default 1: spec §7, lr 1e-4 for the whole network; the original recipe uses 0.1), the
        decoder at args.lr.
        '''
        mult = float(getattr(args, 'encoder_lr_mult', None) or 1.0)
        stem, encoder, decoder = [], [], []
        for name, p in self.net.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith('encoder.patch_embed1.'):
                stem.append(p)
            elif name.startswith('encoder.'):
                encoder.append(p)
            else:
                decoder.append(p)
        return [dict(params=stem, lr=float(args.stem_lr), weight_decay=0.0, name='stem'),
                dict(params=encoder, lr=float(args.lr) * mult, weight_decay=float(args.weight_decay), name='encoder'),
                dict(params=decoder, lr=float(args.lr), weight_decay=float(args.weight_decay), name='decoder')]


# --seg_model name -> class. Task 9 adds 'sam2box': SAM2BoxSeg and Task 10 'zoomnext': ZoomNeXtSeg to this one line.
SEG_MODELS = {'sam2unet': SAM2UNetSeg, 'sam2box': SAM2BoxSeg, 'zoomnext': ZoomNeXtSeg}


def build_seg_model(args, n_in, P, q):
    '''
    The --seg_model network for n_in arm channels (+ 1 box channel), its stem folded from (P [3, n_in], q [3]).
    Every class is constructed as Cls(args, n_in, P, q) and shares the API of the module docstring.
    '''
    assert args.seg_model in SEG_MODELS, f"--seg_model must be one of {sorted(SEG_MODELS)}, got {args.seg_model!r}"
    P, q = np.asarray(P, dtype=np.float32), np.asarray(q, dtype=np.float32)
    assert P.shape == (3, n_in) and q.shape == (3,), f"stem map must be P [3, {n_in}], q [3]; got {P.shape}, {q.shape}"
    model = SEG_MODELS[args.seg_model](args, n_in, P, q)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"{args.seg_model}: {n_in} + 1 input channels, {n_train / 1e6:.2f}M trainable of {n_all / 1e6:.1f}M parameters")
    return model
