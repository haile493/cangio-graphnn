"""
Revision Multi-Seed Progressive & Leave-One-Out Ablation Suite (HELIYON-D-26-09945)
==================================================================================
Addresses Reviewer 1 (#4, #5), Reviewer 2 (#4), and Editor (#3, #5, #6):

1. Cumulative Progressive Ablation (M0 -> M6, 5 seeds, strictly leak-free 2011-Val -> 2014-Test):
   - M0: Base Siamese ConvNet (raw 9-band conv + element-wise diff, basic Focal(0.25)+Dice loss)
   - M1: M0 + Biophysical Polarity Normalization + SPC
   - M2: M1 + 961-Node Multi-Relational Parcel Graph (Vein A: PF-GNN GATv2)
   - M3: M2 + Dynamic Dilated KNN Graph Block (Vein B: DDKG + cross-vein gate)
   - M4: M3 + Bipartite Cross-Attention & Quad-Term Differential Perturbation (basic loss)
   - M5: M4 + Decoupled Compound Loss (BiGSAMLossV2: Focal alpha=0.80, L_fp, L_edge, L_eco, L_aux)
   - M6: M5 + Frozen SAM ViT-B Visual Prior (Full BiG-SAM)

2. Leave-One-Out (Drop-One) Component Ablation from Full BiG-SAM (5 seeds):
   - Full BiG-SAM (M6)
   - w/o DDKG (Vein B disabled)
   - w/o Multi-Relational Corridors (Vein A disabled)
   - w/o L_fp Penalty (lambda_fp = 0.0)
   - w/o Polarity Norm (BiophysicalPolarityNorm bypassed)
   - w/o SAM Prior (M5)

3. Exact Empirical Supporting Diagnostics (saved to JSON):
   - Boundary Distance Error statistics (scipy.ndimage.distance_transform_edt) for
     Full BiG-SAM, w/o DDKG, Venagnosis, CGMN, and HRSEI-GNN (mean, median, IQR, CDF, <=1px, <=2px)
   - Empirical Overall Background FPR & Intertidal Mudflat Zone (NDVI < 0.20) FPR across all
     drop-one ablations.
"""

import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.run_revision_multiseed_benchmark import (
    EPOCHS,
    PX_TO_HA,
    SAM_CHECKPOINT_PATH,
    SEEDS,
    SamFeatureCacher,
    apply_d4_numpy,
    build_architecture,
    evaluate_predictions,
    load_data_splits,
    predict_pairs,
    seed_everything,
    summarize_across_seeds,
)
from src.models import BiTemporalWrapper
from src.nets import BinaryDiceLoss, BinaryFocalLoss, build_model


class AblatedBiGSAMNet(nn.Module):
    """
    Configurable wrapper around BiGSAMNetV2 components supporting exact M0..M6 progressive
    configurations and leave-one-out component ablations while preserving exact tensor shapes
    and parameter structure of BiGSAMNetV2.
    """

    def __init__(
        self,
        use_polarity: bool = True,
        use_spc: bool = True,
        use_vein_a: bool = True,
        use_vein_b: bool = True,
        use_bipartite: bool = True,
        use_compound_loss: bool = True,
        use_sam_prior: bool = True,
    ):
        super().__init__()
        self.use_polarity = use_polarity
        self.use_spc = use_spc
        self.use_vein_a = use_vein_a
        self.use_vein_b = use_vein_b
        self.use_bipartite = use_bipartite
        self.use_compound_loss = use_compound_loss
        self.use_sam_prior = use_sam_prior

        self.core = build_model(
            "big_sam_v2",
            in_channels=9,
            num_classes=1,
            base_channels=48,
            parcel_grid_size=31,
            num_gnn_layers=3,
            num_heads=4,
            k_semantic=4,
            k_rotation=4,
            use_sam_prior=use_sam_prior,
            pretrained=use_sam_prior,
            pretrained_sam_path=SAM_CHECKPOINT_PATH if use_sam_prior else "",
        )
        self.adapter = self.core.adapter

        # If SPC is disabled (M0), use simple 2-layer 3x3 conv stem directly on 9-band input
        if not use_spc:
            self.raw_stem = nn.Sequential(
                nn.Conv2d(9, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.GELU(),
                nn.Conv2d(48, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.GELU(),
            )
            # Freeze unused adapter parameters so parameter count reflects active modules
            for p in self.core.adapter.polarity_norm.parameters():
                p.requires_grad = False
            for p in self.core.adapter.spc.parameters():
                p.requires_grad = False
            if hasattr(self.core.adapter, "scratch_patch_encoder"):
                for p in self.core.adapter.scratch_patch_encoder.parameters():
                    p.requires_grad = False

        if not use_polarity and use_spc:
            for p in self.core.adapter.polarity_norm.parameters():
                p.requires_grad = False

        if not use_vein_a:
            for p in self.core.graph_reasoner.pf_gnn_layers.parameters():
                p.requires_grad = False

        if not use_vein_b:
            for p in self.core.graph_reasoner.ddkg_block.parameters():
                p.requires_grad = False

        if not (use_vein_a and use_vein_b):
            for p in self.core.graph_reasoner.vein_gate.parameters():
                p.requires_grad = False
            if not use_vein_a and not use_vein_b:
                for p in self.core.graph_reasoner.out_norm.parameters():
                    p.requires_grad = False

        if not use_bipartite:
            for p in self.core.bitemporal_block.parameters():
                p.requires_grad = False
            self.simple_diff_mlp = nn.Sequential(
                nn.Linear(48 * 2, 48),
                nn.GELU(),
                nn.Linear(48, 48),
            )

        if not use_compound_loss:
            self.basic_focal = BinaryFocalLoss(gamma=2.0, alpha=0.25)
            self.basic_dice = BinaryDiceLoss()
            # Keep decoder aux heads unused in basic loss
            for p in self.core.decoder.edge_head.parameters():
                p.requires_grad = False
            for p in self.core.decoder.hrsei_head.parameters():
                p.requires_grad = False
            for p in self.core.decoder.parcel_head.parameters():
                p.requires_grad = False

    def _encode_single(self, x: torch.Tensor, sam_feat: Optional[torch.Tensor] = None):
        B, C, H, W = x.shape
        adapter = self.core.adapter

        if not self.use_spc:
            f_spc = self.raw_stem(x)
            f_loc1 = adapter.local_res1(f_spc)
            f_loc2 = adapter.local_res2(f_loc1)
            f_found = None
        else:
            if self.use_polarity:
                x_pol = adapter.polarity_norm(x)
            else:
                # Min-max standardized copy without learnable polarity inversion
                x_min = x.amin(dim=(-2, -1), keepdim=True)
                x_max = x.amax(dim=(-2, -1), keepdim=True)
                x_pol = (x - x_min) / (x_max - x_min).clamp_min(1e-6)
            x_comb = torch.cat([x, x_pol], dim=1)
            f_spc = adapter.spc(x_comb)
            f_loc1 = adapter.local_res1(f_spc)
            f_loc2 = adapter.local_res2(f_loc1)

            f_found = None
            if self.use_sam_prior and adapter.has_sam_encoder and adapter.sam_proj is not None:
                if sam_feat is not None:
                    f_found = adapter.sam_proj(sam_feat)
                else:
                    with torch.no_grad():
                        x_rgb = adapter.rgb_mixer(x)
                        x_sam_in = F.interpolate(x_rgb, size=(1024, 1024), mode="bilinear", align_corners=False)
                        feat_sam = adapter.sam_encoder(x_sam_in)
                    f_found = adapter.sam_proj(feat_sam)

        hg = min(H, self.core.parcel_grid_size)
        wg = min(W, self.core.parcel_grid_size)
        h_parcel = F.adaptive_avg_pool2d(f_loc2, (hg, wg))
        if f_found is not None:
            h_parcel = h_parcel + 0.3 * F.adaptive_avg_pool2d(f_found, (hg, wg))
        h_nodes = h_parcel.flatten(2).transpose(1, 2)

        gr = self.core.graph_reasoner
        if not self.use_vein_a and not self.use_vein_b:
            fused_nodes = h_nodes
        elif self.use_vein_a and not self.use_vein_b:
            neighbor_idx = gr.graph_builder(h_nodes, (hg, wg))
            h_curr = h_nodes
            f_state = h_nodes.clone()
            for pf_layer in gr.pf_gnn_layers:
                h_curr, f_state = pf_layer(h_curr, f_state, neighbor_idx)
            fused_nodes = gr.out_norm(f_state)
        elif not self.use_vein_a and self.use_vein_b:
            f_rot_map = gr.ddkg_block(h_parcel)
            f_rot_nodes = f_rot_map.flatten(2).transpose(1, 2)
            fused_nodes = gr.out_norm(f_rot_nodes)
        else:
            fused_nodes, _ = gr(nodes=h_nodes, grid_hw=(hg, wg), feat_map=h_parcel)

        return fused_nodes, f_loc1, f_loc2, (hg, wg)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        sam_feat1: Optional[torch.Tensor] = None,
        sam_feat2: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        orig_hw = (x1.shape[2], x1.shape[3])
        nodes1, _, _, _ = self._encode_single(x1, sam_feat=sam_feat1)
        nodes2, f_loc1_2, f_loc2_2, grid_hw = self._encode_single(x2, sam_feat=sam_feat2)

        if self.use_bipartite:
            delta_nodes = self.core.bitemporal_block(nodes2=nodes2, nodes1=nodes1)
        else:
            delta_nodes = nodes2 + self.simple_diff_mlp(torch.cat([nodes2, torch.abs(nodes2 - nodes1)], dim=-1))

        seg_logits, edge_logits, hrsei_index, aux_seg_logits = self.core.decoder(
            f_loc1=f_loc1_2,
            f_loc2=f_loc2_2,
            delta_nodes=delta_nodes,
            grid_hw=grid_hw,
            orig_hw=orig_hw,
        )

        loss = None
        if targets is not None:
            if self.use_compound_loss:
                loss, _ = self.core.loss_fn(
                    seg_logits=seg_logits,
                    edge_logits=edge_logits,
                    hrsei_index=hrsei_index,
                    aux_seg_logits=aux_seg_logits,
                    targets=targets,
                    ref_image=x2,
                )
            else:
                loss = self.basic_focal(seg_logits, targets) + self.basic_dice(seg_logits, targets)

        return {"seg_logits": seg_logits, "loss": loss}


ABLATION_CONFIGS: Dict[str, Dict[str, Any]] = {
    # Cumulative Progressive Ablations (M0 -> M6)
    "M0_base_siamese": dict(use_polarity=False, use_spc=False, use_vein_a=False, use_vein_b=False, use_bipartite=False, use_compound_loss=False, use_sam_prior=False, lambda_fp=0.0),
    "M1_plus_polarity_spc": dict(use_polarity=True, use_spc=True, use_vein_a=False, use_vein_b=False, use_bipartite=False, use_compound_loss=False, use_sam_prior=False, lambda_fp=0.0),
    "M2_plus_vein_a": dict(use_polarity=True, use_spc=True, use_vein_a=True, use_vein_b=False, use_bipartite=False, use_compound_loss=False, use_sam_prior=False, lambda_fp=0.0),
    "M3_plus_vein_b_ddkg": dict(use_polarity=True, use_spc=True, use_vein_a=True, use_vein_b=True, use_bipartite=False, use_compound_loss=False, use_sam_prior=False, lambda_fp=0.0),
    "M4_plus_bipartite": dict(use_polarity=True, use_spc=True, use_vein_a=True, use_vein_b=True, use_bipartite=True, use_compound_loss=False, use_sam_prior=False, lambda_fp=0.0),
    "M5_plus_compound_loss": dict(use_polarity=True, use_spc=True, use_vein_a=True, use_vein_b=True, use_bipartite=True, use_compound_loss=True, use_sam_prior=False, lambda_fp=0.25),
    "M6_full_big_sam": dict(use_polarity=True, use_spc=True, use_vein_a=True, use_vein_b=True, use_bipartite=True, use_compound_loss=True, use_sam_prior=True, lambda_fp=0.25),
    # Leave-One-Out (Drop-One) Component Ablations from Full BiG-SAM (M6)
    "drop_ddkg_vein_b": dict(use_polarity=True, use_spc=True, use_vein_a=True, use_vein_b=False, use_bipartite=True, use_compound_loss=True, use_sam_prior=True, lambda_fp=0.25),
    "drop_multirel_vein_a": dict(use_polarity=True, use_spc=True, use_vein_a=False, use_vein_b=True, use_bipartite=True, use_compound_loss=True, use_sam_prior=True, lambda_fp=0.25),
    "drop_l_fp": dict(use_polarity=True, use_spc=True, use_vein_a=True, use_vein_b=True, use_bipartite=True, use_compound_loss=True, use_sam_prior=True, lambda_fp=0.0),
    "drop_polarity_norm": dict(use_polarity=False, use_spc=True, use_vein_a=True, use_vein_b=True, use_bipartite=True, use_compound_loss=True, use_sam_prior=True, lambda_fp=0.25),
}


def compute_boundary_distance_stats(
    preds: List[Dict[str, Any]],
    threshold: float,
    d_eval: np.ndarray,
) -> Dict[str, Any]:
    """
    Computes exact Euclidean distance transform (px and meters at 30 m/px) from predicted
    disturbance boundaries to nearest ground-truth disturbance boundaries across test pairs.
    """
    all_dists = []
    for item in preds:
        gt = (item["gt"] >= 0.5)
        pred = (item["probs"] >= threshold)
        gt_b = binary_dilation(gt) ^ binary_erosion(gt)
        pr_b = binary_dilation(pred) ^ binary_erosion(pred)
        if not np.any(gt_b):
            continue
        dist_map = distance_transform_edt(~gt_b)
        if np.any(pr_b):
            all_dists.append(dist_map[pr_b])
        else:
            # No positive pixels predicted: penalty fallback = max distance to GT boundary
            all_dists.append(np.array([float(dist_map.max())]))

    errs = np.concatenate(all_dists) if all_dists else np.array([0.0])
    cdf = [round(float(np.mean(errs <= d)), 4) for d in d_eval]
    return {
        "n_boundary_px": int(len(errs)),
        "mean_px": round(float(np.mean(errs)), 3),
        "mean_m": round(float(np.mean(errs) * 30.0), 1),
        "median_px": round(float(np.median(errs)), 3),
        "median_m": round(float(np.median(errs) * 30.0), 1),
        "iqr_px": round(float(np.percentile(errs, 75) - np.percentile(errs, 25)), 3),
        "p85_px": round(float(np.percentile(errs, 85)), 3),
        "p90_px": round(float(np.percentile(errs, 90)), 3),
        "within_1px_pct": round(float(np.mean(errs <= 1.0) * 100.0), 2),
        "within_2px_pct": round(float(np.mean(errs <= 2.0) * 100.0), 2),
        "cdf": cdf,
    }


def compute_false_positive_stats(
    preds: List[Dict[str, Any]],
    test_pairs: List[Tuple[str, str]],
    scene_cache: Dict,
    threshold: float,
) -> Dict[str, Any]:
    """
    Computes exact false-positive rates on:
      1. All non-disturbed background pixels (gt == 0)
      2. Intertidal mudflat / non-vegetated background zone (NDVI < 0.20 and gt == 0)
    """
    bg_total = 0
    bg_fp = 0
    mud_total = 0
    mud_fp = 0

    for item, (_, s2) in zip(preds, test_pairs):
        img2, _, _ = scene_cache[s2]
        # Channel 6 is normalized NDVI = (ndvi + 1) / 2 -> raw ndvi = ch6 * 2 - 1
        ndvi_raw = img2[6] * 2.0 - 1.0
        gt = (item["gt"] >= 0.5)
        pred = (item["probs"] >= threshold)

        bg_mask = ~gt
        mud_mask = bg_mask & (ndvi_raw < 0.20)

        bg_total += int(bg_mask.sum())
        bg_fp += int((pred & bg_mask).sum())
        mud_total += int(mud_mask.sum())
        mud_fp += int((pred & mud_mask).sum())

    return {
        "bg_fpr_pct": round(bg_fp / max(bg_total, 1) * 100.0, 3),
        "mudflat_fpr_pct": round(mud_fp / max(mud_total, 1) * 100.0, 3),
        "bg_fp_px": bg_fp,
        "bg_total_px": bg_total,
        "mudflat_fp_px": mud_fp,
        "mudflat_total_px": mud_total,
    }


def train_one_ablation(
    cfg_name: str,
    cfg_kwargs: Dict[str, Any],
    seed: int,
    data: Dict[str, Any],
    device: torch.device,
    save_ckpt_dir: str,
) -> Dict[str, Any]:
    seed_everything(seed)
    model_kwargs = {k: v for k, v in cfg_kwargs.items() if k != "lambda_fp"}
    model = AblatedBiGSAMNet(**model_kwargs).to(device)
    model.core.loss_fn.lambda_fp = cfg_kwargs["lambda_fp"]

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    scene_cache = data["scene_cache"]
    train_pairs = data["train_bi_pairs"]
    train_sids = sorted(list({s for pair in train_pairs for s in pair}))

    sam_cacher = None
    if cfg_kwargs["use_sam_prior"]:
        sam_cacher = SamFeatureCacher(model, scene_cache, train_sids, device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=3e-4,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0

    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(train_pairs)))
        random.shuffle(order)
        for idx in order:
            s1, s2 = train_pairs[idx]
            img1, _, _ = scene_cache[s1]
            img2, mask2, _ = scene_cache[s2]
            d4 = random.randint(0, 7)

            x1 = torch.from_numpy(apply_d4_numpy(img1, d4)).unsqueeze(0).to(device)
            x2 = torch.from_numpy(apply_d4_numpy(img2, d4)).unsqueeze(0).to(device)
            m2 = torch.from_numpy(apply_d4_numpy(mask2, d4)).unsqueeze(0).to(device)

            sf1 = sam_cacher.cache[(s1, d4)] if sam_cacher is not None else None
            sf2 = sam_cacher.cache[(s2, d4)] if sam_cacher is not None else None

            optimizer.zero_grad()
            out = model(x1, x2, targets=m2, sam_feat1=sf1, sam_feat2=sf2)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()

        scheduler.step()

        if ep % 5 == 0 or ep == EPOCHS:
            val_preds = predict_pairs(model, data["val_bi_pairs"], scene_cache, device)
            val_m = evaluate_predictions(val_preds, threshold=None, opt_metric="dice")
            if val_m["f1"] > best_val_f1:
                best_val_f1 = val_m["f1"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = round(time.time() - t0, 2)

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    val_preds = predict_pairs(model, data["val_bi_pairs"], scene_cache, device)
    val_metrics = evaluate_predictions(val_preds, threshold=None, opt_metric="dice")
    tau_star = val_metrics["threshold"]

    test_preds = predict_pairs(model, data["test_bi_pairs"], scene_cache, device)
    test_metrics = evaluate_predictions(test_preds, threshold=tau_star)
    fp_stats = compute_false_positive_stats(test_preds, data["test_bi_pairs"], scene_cache, tau_star)

    if seed == 42:
        os.makedirs(save_ckpt_dir, exist_ok=True)
        torch.save(best_state, os.path.join(save_ckpt_dir, f"ablation_{cfg_name}_seed42.pth"))

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_tau_star": tau_star,
        "train_time_sec": train_time,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "val_2011": val_metrics,
        "test_2014": test_metrics,
        "fp_stats": fp_stats,
        "_test_preds": test_preds,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Revision Multi-Seed Ablation Suite on device: {device}")
    data = load_data_splits()
    ckpt_dir = os.path.join("results", "models", "revision")
    d_eval = np.linspace(0.0, 6.0, 61)

    results: Dict[str, Any] = {
        "metadata": {
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "d_eval_px": [round(float(d), 2) for d in d_eval],
        },
        "ablations": {},
        "boundary_distance_stats": {},
    }

    seed42_test_preds = {}
    for cfg_name, cfg_kwargs in ABLATION_CONFIGS.items():
        runs = []
        t_cfg = time.time()
        all_seed_bdist = []
        for sd in SEEDS:
            r = train_one_ablation(cfg_name, cfg_kwargs, sd, data, device, ckpt_dir)
            tp = r.pop("_test_preds")
            if sd == 42:
                seed42_test_preds[cfg_name] = (tp, r["val_tau_star"])
            bdist_sd = compute_boundary_distance_stats(tp, r["val_tau_star"], d_eval)
            r["bdist_summary"] = {k: v for k, v in bdist_sd.items() if k != "cdf"}
            all_seed_bdist.append(bdist_sd)
            runs.append(r)

        summary_test = summarize_across_seeds(runs, "test_2014")
        bg_fprs = [r["fp_stats"]["bg_fpr_pct"] for r in runs]
        mud_fprs = [r["fp_stats"]["mudflat_fpr_pct"] for r in runs]
        mean_bdist_px = [r["bdist_summary"]["mean_px"] for r in runs]
        med_bdist_px = [r["bdist_summary"]["median_px"] for r in runs]
        w2_pcts = [r["bdist_summary"]["within_2px_pct"] for r in runs]

        results["ablations"][cfg_name] = {
            "total_params": runs[0]["total_params"],
            "trainable_params": runs[0]["trainable_params"],
            "test_2014": summary_test,
            "bg_fpr_pct": {"mean": round(float(np.mean(bg_fprs)), 3), "sd": round(float(np.std(bg_fprs, ddof=1)), 3)},
            "mudflat_fpr_pct": {"mean": round(float(np.mean(mud_fprs)), 3), "sd": round(float(np.std(mud_fprs, ddof=1)), 3)},
            "bdist_mean_px": {"mean": round(float(np.mean(mean_bdist_px)), 3), "sd": round(float(np.std(mean_bdist_px, ddof=1)), 3)},
            "bdist_median_px": {"mean": round(float(np.mean(med_bdist_px)), 3), "sd": round(float(np.std(med_bdist_px, ddof=1)), 3)},
            "bdist_within_2px_pct": {"mean": round(float(np.mean(w2_pcts)), 2), "sd": round(float(np.std(w2_pcts, ddof=1)), 2)},
            "seed42_bdist": all_seed_bdist[0],
            "mean_cdf": [round(float(np.mean([b["cdf"][i] for b in all_seed_bdist])), 4) for i in range(len(d_eval))],
            "per_seed": runs,
        }
        print(
            f"[ABL | {cfg_name:22s}] IoU={summary_test['iou']['mean']:.4f}+-{summary_test['iou']['sd']:.4f} | "
            f"F1={summary_test['f1']['mean']:.4f} | BIoU={summary_test['boundary_iou']['mean']:.4f} | "
            f"MudFPR={np.mean(mud_fprs):.2f}% | BDist={np.mean(mean_bdist_px):.2f}px ({time.time()-t_cfg:.1f}s)"
        )

    # Also compute exact seed-42 boundary distance stats for baseline models from saved revision checkpoints
    bench_json_path = os.path.join("results", "tables", "revision_multiseed_benchmark.json")
    if os.path.exists(bench_json_path):
        with open(bench_json_path, "r", encoding="utf-8") as f:
            bench = json.load(f)
        for base_arch in ["venagnosis_pfgnn", "cgmn_net", "hrsei_gnn", "gsri_net"]:
            ckpt_p = os.path.join(ckpt_dir, f"bitemp_{base_arch}_seed42.pth")
            raw_m, _ = build_architecture(base_arch, device)
            wrap_mode = "native_5d" if base_arch == "cgmn_net" else "difference"
            wm = BiTemporalWrapper(raw_m, mode=wrap_mode, in_channels=9).to(device)
            wm.load_state_dict(torch.load(ckpt_p, map_location="cpu"), strict=True)
            tau42 = bench["bitemporal"][base_arch]["per_seed"][0]["val_tau_star"]
            tp = predict_pairs(wm, data["test_bi_pairs"], data["scene_cache"], device)
            results["boundary_distance_stats"][base_arch] = compute_boundary_distance_stats(tp, tau42, d_eval)

    for key in ["M6_full_big_sam", "drop_ddkg_vein_b"]:
        results["boundary_distance_stats"][key] = results["ablations"][key]["seed42_bdist"]

    out_path = os.path.join("results", "tables", "revision_ablation_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete ablation & diagnostic results to {out_path}")


if __name__ == "__main__":
    main()
