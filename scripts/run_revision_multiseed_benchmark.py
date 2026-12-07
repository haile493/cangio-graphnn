"""
Revision Multi-Seed Leak-Free Benchmark Suite (HELIYON-D-26-09945)
================================================================
Addresses Reviewer 1 (#2, #3, #4, #6), Reviewer 2 (#3, #4), and Editor (#3, #4, #7):

1. Strict Three-Way Chronological Separation (Zero Temporal Leakage, Zero Validation-Test Leakage):
   - Training Set (2006-2010): 8 labeled LT05 scenes -> 7 consecutive bi-temporal pairs
   - Validation Set (2011):      2 labeled LT05 scenes -> 1 consecutive bi-temporal pair (2011-02-07 -> 2011-10-21)
     Used EXCLUSIVELY for checkpoint selection and optimal threshold (tau*) tuning.
   - Held-Out Test Set (2014):   4 labeled LC08 scenes -> 4 consecutive bi-temporal pairs
     (Pair 2: 2011-10-21 -> 2014-02-15 [cross-sensor], Pairs 3-5: intra-2014 LC08 pairs).
     NEVER accessed during training, checkpoint selection, or threshold selection.
   - Zero-Tuning Audit: Also evaluates final-epoch (epoch 50) weights at fixed tau=0.50 across
     both 2014 Test and the full 2011-2014 archive (5 pairs / 6 scenes).

2. Multi-Seed Uncertainty & Statistical Significance:
   - 5 independent random seeds: [42, 123, 456, 789, 2024]
   - Reports Mean +- SD and 95% t-distribution CI across seeds
   - Computes paired two-sided t-test, Wilcoxon signed-rank test, and seed-42 McNemar test

3. Per-Pair, Per-Scene, and Quadrant-Wise Canopy Area Reporting:
   - Exact per-pair breakdown across all 5 evaluation pairs (2011 Val + 2014 Test)
   - Exact per-scene breakdown across all 6 evaluation scenes
   - Exact disturbed canopy area (1 pixel = 0.09 ha) across the 4 spatial quadrants of the 124x124 tile

4. All 6 Architectures in Both Modes (Bi-Temporal & Single-Date):
   - hrsei_gnn, gsri_net, cgmn_net, venagnosis_pfgnn, big_sam_v2 (Scratch), big_sam_v2 (Pretrained SAM)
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
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.config import Config
from src.dataset import BiTemporalCanGioDataset, CanGioDataset, discover_scenes
from src.evaluate import compute_binary_metrics, compute_boundary_iou
from src.models import BiTemporalWrapper
from src.nets import BinaryDiceLoss, BinaryFocalLoss, build_loss, build_model

SAM_CHECKPOINT_PATH = os.environ.get(
    "SAM_CHECKPOINT",
    os.path.join("results", "models", "sam_vit_b_01ec64.pth"),
)
SEEDS = [42, 123, 456, 789, 2024]
EPOCHS = 50
PX_TO_HA = 0.09  # 30 m x 30 m = 900 m^2 = 0.09 ha

QUADRANTS = [
    ("Sub-Zone A (NW Core)", slice(0, 62), slice(0, 62)),
    ("Sub-Zone B (NE Riverine)", slice(0, 62), slice(62, 124)),
    ("Sub-Zone C (SW Coastal Mudflat)", slice(62, 124), slice(0, 62)),
    ("Sub-Zone D (SE Aquaculture)", slice(62, 124), slice(62, 124)),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def apply_d4_numpy(arr: np.ndarray, d4_id: int) -> np.ndarray:
    """Deterministic D4 dihedral transform (0..7) on (C, H, W) array."""
    flip_h = (d4_id >> 2) & 1
    k_rot = d4_id & 3
    out = arr
    if flip_h:
        out = np.flip(out, axis=2)
    if k_rot > 0:
        out = np.rot90(out, k=k_rot, axes=(1, 2))
    return np.ascontiguousarray(out)


def compute_gt_edge(mask: torch.Tensor) -> torch.Tensor:
    max_p = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
    min_p = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
    return (max_p - min_p).clamp(0.0, 1.0)


def compute_baseline_singledate_loss(
    arch: str,
    outputs: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    images: torch.Tensor,
    ven_loss_fn: nn.Module,
    cgmn_loss_fn: nn.Module,
    dice_fn: nn.Module,
) -> torch.Tensor:
    seg_logits = outputs["seg_logits"]
    if arch == "venagnosis_pfgnn":
        loss, _ = ven_loss_fn(outputs, targets)
        return loss
    elif arch == "cgmn_net":
        loss, _ = cgmn_loss_fn(outputs, targets, ref_image=images)
        return loss
    elif arch == "gsri_net":
        l_seg = ven_loss_fn._focal(seg_logits, targets) + dice_fn(seg_logits, targets)
        edge_gt = compute_gt_edge(targets)
        l_edge = F.binary_cross_entropy_with_logits(outputs["edge_logits"], edge_gt)
        return l_seg + 0.3 * l_edge
    elif arch == "hrsei_gnn":
        l_seg = ven_loss_fn._focal(seg_logits, targets) + dice_fn(seg_logits, targets)
        ndvi_ch = images[:, 6:7]
        nbr_ch = images[:, 7:8]
        eco_target = ((0.5 * ndvi_ch + 0.5 * nbr_ch) * (1.0 - targets)).clamp(0.0, 1.0)
        l_eco = F.mse_loss(outputs["hrsei_index"], eco_target)
        return l_seg + 0.25 * l_eco
    else:
        return ven_loss_fn._focal(seg_logits, targets) + dice_fn(seg_logits, targets)


def load_data_splits():
    cfg = Config(data_source="anhgoc")
    scenes = discover_scenes(cfg.data_dir, source="anhgoc")
    scenes_sorted = sorted(scenes, key=lambda s: s["date"])

    train_scenes = [s for s in scenes_sorted if s["year_folder"] in ["Cut_2006_2007", "Cut_2008", "Cut_2010"]]
    val_scenes = [s for s in scenes_sorted if s["year_folder"] == "Cut_2011"]
    test_scenes = [s for s in scenes_sorted if s["year_folder"] == "Cut_2014"]

    # For bi-temporal test, include last 2011 scene (LT05_20111021) strictly as T1 pre-event anchor
    # so Pair 2 (2011-10-21 -> 2014-02-15) + Pairs 3-5 (intra-2014) all have 2014 targets.
    test_bi_scenes = [val_scenes[-1]] + test_scenes

    # Preload numpy arrays once for fast, reproducible execution
    base_loader = CanGioDataset(scenes_sorted, augment=False, require_gt=False)
    scene_cache: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
    for sc in scenes_sorted:
        img, mask, meta = base_loader.load_scene_numpy(sc)
        scene_cache[sc["scene_id"]] = (img, mask, meta)

    # Construct explicit pair lists (matching BiTemporalCanGioDataset consecutive pairing)
    train_bi_pairs = [
        (train_scenes[i - 1]["scene_id"], train_scenes[i]["scene_id"])
        for i in range(1, len(train_scenes))
    ]
    val_bi_pairs = [
        (val_scenes[i - 1]["scene_id"], val_scenes[i]["scene_id"])
        for i in range(1, len(val_scenes))
    ]
    test_bi_pairs = [
        (test_bi_scenes[i - 1]["scene_id"], test_bi_scenes[i]["scene_id"])
        for i in range(1, len(test_bi_scenes))
    ]
    all_eval_bi_pairs = val_bi_pairs + test_bi_pairs

    train_sg_ids = [s["scene_id"] for s in train_scenes if s.get("groundtruth_path")]
    val_sg_ids = [s["scene_id"] for s in val_scenes if s.get("groundtruth_path")]
    test_sg_ids = [s["scene_id"] for s in test_scenes if s.get("groundtruth_path")]
    all_eval_sg_ids = val_sg_ids + test_sg_ids

    return {
        "scene_cache": scene_cache,
        "train_bi_pairs": train_bi_pairs,
        "val_bi_pairs": val_bi_pairs,
        "test_bi_pairs": test_bi_pairs,
        "all_eval_bi_pairs": all_eval_bi_pairs,
        "train_sg_ids": train_sg_ids,
        "val_sg_ids": val_sg_ids,
        "test_sg_ids": test_sg_ids,
        "all_eval_sg_ids": all_eval_sg_ids,
    }


class SamFeatureCacher:
    """
    Bit-exact cache for frozen SAM ViT-B features (which sit inside `with torch.no_grad():`
    in MultiSpectralFoundationAdapterV2 alongside frozen-by-absence rgb_mixer).
    """

    def __init__(self, model: nn.Module, scene_cache: Dict, scene_ids: List[str], device: torch.device):
        self.cache: Dict[Tuple[str, int], torch.Tensor] = {}
        self.model = model
        self.device = device
        self.enabled = hasattr(model, "adapter") and getattr(model.adapter, "has_sam_encoder", False)
        if not self.enabled:
            return

        adapter = model.adapter
        adapter.eval()
        with torch.no_grad():
            for sid in scene_ids:
                img_np, _, _ = scene_cache[sid]
                for d4 in range(8):
                    x_aug = torch.from_numpy(apply_d4_numpy(img_np, d4)).unsqueeze(0).to(device)
                    x_rgb = adapter.rgb_mixer(x_aug)
                    x_sam_in = F.interpolate(x_rgb, size=(1024, 1024), mode="bilinear", align_corners=False)
                    feat_sam = adapter.sam_encoder(x_sam_in)
                    self.cache[(sid, d4)] = feat_sam.detach()

    def verify_bit_exact(self, scene_cache: Dict, sid: str, d4: int = 3) -> None:
        if not self.enabled:
            return
        adapter = self.model.adapter
        img_np, _, _ = scene_cache[sid]
        x_aug = torch.from_numpy(apply_d4_numpy(img_np, d4)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, _, _, f_uncached = adapter(x_aug)
            f_cached = adapter.sam_proj(self.cache[(sid, d4)])
        max_diff = float((f_uncached - f_cached).abs().max().item())
        assert max_diff < 1e-5, f"SAM cache mismatch: max_diff={max_diff}"

    def install_hook(self):
        """Temporarily replaces sam_encoder forward during training with fast lookup."""
        if not self.enabled:
            return None
        adapter = self.model.adapter
        orig_forward = adapter.forward
        current_key = {"key": None}

        def fast_forward(x: torch.Tensor):
            key = current_key["key"]
            if key is None:
                return orig_forward(x)
            x_pol = adapter.polarity_norm(x)
            x_comb = torch.cat([x, x_pol], dim=1)
            f_spc = adapter.spc(x_comb)
            f_loc1 = adapter.local_res1(f_spc)
            f_loc2 = adapter.local_res2(f_loc1)
            f_foundation = adapter.sam_proj(self.cache[key])
            return f_spc, f_loc1, f_loc2, f_foundation

        adapter.forward = fast_forward
        return orig_forward, current_key

    def restore_hook(self, hook_state):
        if hook_state is not None:
            orig_forward, _ = hook_state
            self.model.adapter.forward = orig_forward


def build_architecture(arch_key: str, device: torch.device) -> Tuple[nn.Module, str]:
    """Builds exact model matching repository scripts."""
    if arch_key == "hrsei_gnn":
        raw = build_model("hrsei_gnn", in_channels=9, hidden_dim=32, num_gnn_layers=3)
        return raw.to(device), "baseline"
    elif arch_key == "venagnosis_pfgnn":
        raw = build_model("venagnosis_pfgnn", in_channels=9, base_channels=48, num_gnn_layers=3, parcel_grid_size=31)
        return raw.to(device), "baseline"
    elif arch_key == "gsri_net":
        raw = build_model("gsri_net", in_channels=9, base_channels=48, num_heads=4, k_neighbors=4)
        return raw.to(device), "baseline"
    elif arch_key == "cgmn_net":
        raw = build_model("cgmn_net", in_channels=9, branch_dim=32, grid_size=31)
        return raw.to(device), "baseline"
    elif arch_key == "big_sam_v2_scratch":
        m = build_model(
            "big_sam_v2",
            in_channels=9,
            num_classes=1,
            base_channels=48,
            parcel_grid_size=31,
            num_gnn_layers=3,
            num_heads=4,
            k_semantic=4,
            k_rotation=4,
            use_sam_prior=False,
            pretrained=False,
        )
        return m.to(device), "bigsam"
    elif arch_key == "big_sam_v2_pretrained":
        assert os.path.exists(SAM_CHECKPOINT_PATH), f"SAM checkpoint missing at {SAM_CHECKPOINT_PATH}"
        m = build_model(
            "big_sam_v2",
            in_channels=9,
            num_classes=1,
            base_channels=48,
            parcel_grid_size=31,
            num_gnn_layers=3,
            num_heads=4,
            k_semantic=4,
            k_rotation=4,
            use_sam_prior=True,
            pretrained=True,
            pretrained_sam_path=SAM_CHECKPOINT_PATH,
        )
        assert m.adapter.has_sam_encoder, "Failed to load SAM ViT-B encoder!"
        return m.to(device), "bigsam"
    else:
        raise ValueError(f"Unknown arch_key: {arch_key}")


def extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, dict):
        return out["seg_logits"]
    if hasattr(out, "seg_logits"):
        return out.seg_logits
    return out


@torch.no_grad()
def predict_pairs(
    model: nn.Module,
    pairs: List[Tuple[str, str]],
    scene_cache: Dict,
    device: torch.device,
) -> List[Dict[str, Any]]:
    model.eval()
    preds = []
    for s1, s2 in pairs:
        img1, _, _ = scene_cache[s1]
        img2, mask2, _ = scene_cache[s2]
        x1 = torch.from_numpy(img1).unsqueeze(0).to(device)
        x2 = torch.from_numpy(img2).unsqueeze(0).to(device)
        out = model(x1, x2)
        probs = torch.sigmoid(extract_logits(out))[0, 0].cpu().numpy()
        gt = mask2[0]
        preds.append({"id": f"{s1}->{s2}", "probs": probs, "gt": gt})
    return preds


@torch.no_grad()
def predict_scenes(
    model: nn.Module,
    scene_ids: List[str],
    scene_cache: Dict,
    device: torch.device,
) -> List[Dict[str, Any]]:
    model.eval()
    preds = []
    for sid in scene_ids:
        img, mask, _ = scene_cache[sid]
        x = torch.from_numpy(img).unsqueeze(0).to(device)
        out = model(x)
        probs = torch.sigmoid(extract_logits(out))[0, 0].cpu().numpy()
        gt = mask[0]
        preds.append({"id": sid, "probs": probs, "gt": gt})
    return preds


def evaluate_predictions(
    preds: List[Dict[str, Any]],
    threshold: Optional[float] = None,
    opt_metric: str = "dice",
) -> Dict[str, Any]:
    all_p = np.concatenate([x["probs"].flatten() for x in preds])
    all_g = np.concatenate([x["gt"].flatten() for x in preds])
    bin_g = (all_g >= 0.5).astype(np.int32)

    if threshold is None:
        best_th = 0.5
        best_val = -1.0
        for th in np.linspace(0.15, 0.85, 35):
            m = compute_binary_metrics(all_p, all_g, threshold=float(th))
            if m[opt_metric] > best_val:
                best_val = m[opt_metric]
                best_th = float(th)
        th_used = best_th
    else:
        th_used = float(threshold)

    metrics = compute_binary_metrics(all_p, all_g, threshold=th_used)
    metrics["f1"] = metrics["dice"]
    bious = [compute_boundary_iou(x["probs"], x["gt"], threshold=th_used) for x in preds]
    metrics["boundary_iou"] = float(np.mean(bious))
    metrics["threshold"] = round(th_used, 4)

    # Empirical Average Precision (AUC-PR via sklearn)
    metrics["auc_pr"] = float(average_precision_score(bin_g, all_p)) if bin_g.sum() > 0 else 0.0

    # Per-item metrics
    per_item = {}
    for x in preds:
        pm = compute_binary_metrics(x["probs"], x["gt"], threshold=th_used)
        pm["f1"] = pm["dice"]
        pm["boundary_iou"] = float(compute_boundary_iou(x["probs"], x["gt"], threshold=th_used))
        gt_ha = float((x["gt"] >= 0.5).sum() * PX_TO_HA)
        pr_ha = float((x["probs"] >= th_used).sum() * PX_TO_HA)
        pm["gt_ha"] = round(gt_ha, 2)
        pm["pred_ha"] = round(pr_ha, 2)
        pm["area_err_ha"] = round(pr_ha - gt_ha, 2)
        pm["area_err_pct"] = round((pr_ha - gt_ha) / (gt_ha + 1e-9) * 100.0, 2)
        per_item[x["id"]] = pm

    # Quadrant area summary (total summed across evaluated items)
    quad_summary = {}
    for q_name, rs, cs in QUADRANTS:
        gt_px = sum(int((x["gt"][rs, cs] >= 0.5).sum()) for x in preds)
        pr_px = sum(int((x["probs"][rs, cs] >= th_used).sum()) for x in preds)
        gt_ha = gt_px * PX_TO_HA
        pr_ha = pr_px * PX_TO_HA
        quad_summary[q_name] = {
            "gt_ha": round(gt_ha, 2),
            "pred_ha": round(pr_ha, 2),
            "abs_err_ha": round(abs(pr_ha - gt_ha), 2),
            "signed_err_ha": round(pr_ha - gt_ha, 2),
            "rel_err_pct": round((pr_ha - gt_ha) / (gt_ha + 1e-9) * 100.0, 2) if gt_ha > 0 else None,
        }

    # Global area error across evaluated items
    tot_gt_ha = sum(q["gt_ha"] for q in quad_summary.values())
    tot_pr_ha = sum(q["pred_ha"] for q in quad_summary.values())
    metrics["total_gt_ha"] = round(tot_gt_ha, 2)
    metrics["total_pred_ha"] = round(tot_pr_ha, 2)
    metrics["total_area_err_pct"] = round((tot_pr_ha - tot_gt_ha) / (tot_gt_ha + 1e-9) * 100.0, 2)
    metrics["per_item"] = per_item
    metrics["quadrants"] = quad_summary
    return metrics


def train_one_bitemporal(
    arch_key: str,
    seed: int,
    data: Dict[str, Any],
    device: torch.device,
    save_ckpt_dir: str,
) -> Dict[str, Any]:
    seed_everything(seed)
    base_model, kind = build_architecture(arch_key, device)
    if kind == "baseline":
        wrap_mode = "native_5d" if arch_key == "cgmn_net" else "difference"
        model = BiTemporalWrapper(base_model, mode=wrap_mode, in_channels=9).to(device)
        focal = BinaryFocalLoss(gamma=2.0, alpha=0.25)
        dice = BinaryDiceLoss()
    else:
        model = base_model

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Bit-exact SAM cache for training speed
    scene_cache = data["scene_cache"]
    train_pairs = data["train_bi_pairs"]
    train_sids = sorted(list({s for pair in train_pairs for s in pair}))

    sam_cacher = None
    hook_state = None
    if arch_key == "big_sam_v2_pretrained":
        sam_cacher = SamFeatureCacher(model, scene_cache, train_sids, device)
        sam_cacher.verify_bit_exact(scene_cache, train_sids[0], d4=3)
        hook_state = sam_cacher.install_hook()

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

            optimizer.zero_grad()
            if kind == "bigsam":
                if hook_state is not None:
                    # BiGSAMNetV2 runs adapter on x1 then x2 sequentially
                    orig_fwd, current_key = hook_state
                    orig_extract = model._extract_and_reason_single

                    # Temporarily handle cached keys for x1 and x2 cleanly
                    current_key["key"] = (s1, d4)
                    nodes1, _, _, _, _ = orig_extract(x1)
                    current_key["key"] = (s2, d4)
                    nodes2, f_loc1_2, f_loc2_2, grid_hw, _ = orig_extract(x2)
                    delta_nodes = model.bitemporal_block(nodes2=nodes2, nodes1=nodes1)
                    seg_logits, edge_logits, hrsei_index, aux_seg_logits = model.decoder(
                        f_loc1=f_loc1_2,
                        f_loc2=f_loc2_2,
                        delta_nodes=delta_nodes,
                        grid_hw=grid_hw,
                        orig_hw=(x1.shape[2], x1.shape[3]),
                    )
                    loss, _ = model.loss_fn(
                        seg_logits=seg_logits,
                        edge_logits=edge_logits,
                        hrsei_index=hrsei_index,
                        aux_seg_logits=aux_seg_logits,
                        targets=m2,
                        ref_image=x2,
                    )
                    current_key["key"] = None
                else:
                    out = model(x1, x2, targets=m2)
                    loss = out.loss
            else:
                out = model(x1, x2)
                logits = extract_logits(out)
                loss = focal(logits, m2) + dice(logits, m2)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        # Checkpoint selection STRICTLY on 2011 Validation (every 5 epochs + final, or every epoch)
        # Note: use fixed tau=0.50 during epoch monitoring, or fast sweep on 2011 Val only
        if ep % 5 == 0 or ep == EPOCHS:
            if hook_state is not None:
                hook_state[1]["key"] = None
            val_preds = predict_pairs(model, data["val_bi_pairs"], scene_cache, device)
            val_m = evaluate_predictions(val_preds, threshold=None, opt_metric="dice")
            if val_m["f1"] > best_val_f1:
                best_val_f1 = val_m["f1"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = round(time.time() - t0, 2)
    if hook_state is not None:
        sam_cacher.restore_hook(hook_state)

    # 1. Zero-tuning final-epoch evaluation at fixed tau = 0.50
    final_test_preds = predict_pairs(model, data["test_bi_pairs"], scene_cache, device)
    final_full_preds = predict_pairs(model, data["all_eval_bi_pairs"], scene_cache, device)
    fixed05_test = evaluate_predictions(final_test_preds, threshold=0.50)
    fixed05_full = evaluate_predictions(final_full_preds, threshold=0.50)

    # 2. Primary Leak-Free Evaluation: Load best 2011-val checkpoint, tune tau* ONLY on 2011 Val, evaluate blindly on 2014 Test
    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    val_preds = predict_pairs(model, data["val_bi_pairs"], scene_cache, device)
    val_metrics = evaluate_predictions(val_preds, threshold=None, opt_metric="dice")
    tau_star = val_metrics["threshold"]

    test_preds = predict_pairs(model, data["test_bi_pairs"], scene_cache, device)
    test_metrics = evaluate_predictions(test_preds, threshold=tau_star)
    full_metrics_at_tau = evaluate_predictions(val_preds + test_preds, threshold=tau_star)

    if seed == 42:
        os.makedirs(save_ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(save_ckpt_dir, f"bitemp_{arch_key}_seed42.pth")
        torch.save(best_state, ckpt_path)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_tau_star": tau_star,
        "train_time_sec": train_time,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "val_2011": val_metrics,
        "test_2014": test_metrics,
        "full_2011_2014_at_tau": full_metrics_at_tau,
        "fixed05_epoch50_test_2014": fixed05_test,
        "fixed05_epoch50_full_2011_2014": fixed05_full,
        "_test_preds": test_preds if seed == 42 else None,
    }


def train_one_singledate(
    arch_key: str,
    seed: int,
    data: Dict[str, Any],
    device: torch.device,
    save_ckpt_dir: str,
) -> Dict[str, Any]:
    seed_everything(seed)
    model, kind = build_architecture(arch_key, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if kind == "baseline":
        lr = 1.5e-3
        ven_loss_fn = build_loss("venagnosis_loss", alpha=0.80, gamma=2.0).to(device)
        cgmn_loss_fn = build_loss("cgmn_composite_loss", pos_weight=6.0).to(device)
        dice_fn = BinaryDiceLoss(from_logits=True).to(device)
    else:
        lr = 8e-4 if arch_key == "big_sam_v2_pretrained" else 1.5e-3

    scene_cache = data["scene_cache"]
    train_sids = data["train_sg_ids"]

    sam_cacher = None
    hook_state = None
    if arch_key == "big_sam_v2_pretrained":
        sam_cacher = SamFeatureCacher(model, scene_cache, train_sids, device)
        sam_cacher.verify_bit_exact(scene_cache, train_sids[0], d4=3)
        hook_state = sam_cacher.install_hook()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_val_iou = -1.0
    best_state = None
    best_epoch = 0

    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(train_sids)))
        random.shuffle(order)

        for idx in order:
            sid = train_sids[idx]
            img, mask, _ = scene_cache[sid]
            d4 = random.randint(0, 7)

            x = torch.from_numpy(apply_d4_numpy(img, d4)).unsqueeze(0).to(device)
            m = torch.from_numpy(apply_d4_numpy(mask, d4)).unsqueeze(0).to(device)

            optimizer.zero_grad()
            if kind == "bigsam":
                if hook_state is not None:
                    hook_state[1]["key"] = (sid, d4)
                out = model(x, targets=m)
                loss = out.loss
                if hook_state is not None:
                    hook_state[1]["key"] = None
            else:
                out = model(x)
                loss = compute_baseline_singledate_loss(
                    arch_key, out, m, x, ven_loss_fn, cgmn_loss_fn, dice_fn
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        scheduler.step()

        if ep % 5 == 0 or ep == EPOCHS:
            if hook_state is not None:
                hook_state[1]["key"] = None
            val_preds = predict_scenes(model, data["val_sg_ids"], scene_cache, device)
            val_m = evaluate_predictions(val_preds, threshold=None, opt_metric="iou")
            if val_m["iou"] > best_val_iou:
                best_val_iou = val_m["iou"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = round(time.time() - t0, 2)
    if hook_state is not None:
        sam_cacher.restore_hook(hook_state)

    final_test_preds = predict_scenes(model, data["test_sg_ids"], scene_cache, device)
    final_full_preds = predict_scenes(model, data["all_eval_sg_ids"], scene_cache, device)
    fixed05_test = evaluate_predictions(final_test_preds, threshold=0.50)
    fixed05_full = evaluate_predictions(final_full_preds, threshold=0.50)

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    val_preds = predict_scenes(model, data["val_sg_ids"], scene_cache, device)
    val_metrics = evaluate_predictions(val_preds, threshold=None, opt_metric="iou")
    tau_star = val_metrics["threshold"]

    test_preds = predict_scenes(model, data["test_sg_ids"], scene_cache, device)
    test_metrics = evaluate_predictions(test_preds, threshold=tau_star)
    full_metrics_at_tau = evaluate_predictions(val_preds + test_preds, threshold=tau_star)

    if seed == 42:
        os.makedirs(save_ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(save_ckpt_dir, f"single_{arch_key}_seed42.pth")
        torch.save(best_state, ckpt_path)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_tau_star": tau_star,
        "train_time_sec": train_time,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "val_2011": val_metrics,
        "test_2014": test_metrics,
        "full_2011_2014_at_tau": full_metrics_at_tau,
        "fixed05_epoch50_test_2014": fixed05_test,
        "fixed05_epoch50_full_2011_2014": fixed05_full,
        "_test_preds": test_preds if seed == 42 else None,
    }


def summarize_across_seeds(runs: List[Dict[str, Any]], split_key: str) -> Dict[str, Any]:
    metrics_list = ["iou", "f1", "precision", "recall", "boundary_iou", "auc_pr", "accuracy"]
    summary = {}
    n = len(runs)
    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1)))
    for m in metrics_list:
        vals = np.array([r[split_key][m] for r in runs], dtype=np.float64)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        half_ci = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
        summary[m] = {
            "mean": round(mean, 4),
            "sd": round(sd, 4),
            "ci95_low": round(mean - half_ci, 4),
            "ci95_high": round(mean + half_ci, 4),
            "values": [round(float(v), 4) for v in vals],
        }

    # Summarize per-item metrics across seeds
    item_ids = list(runs[0][split_key]["per_item"].keys())
    per_item_summary = {}
    for iid in item_ids:
        per_item_summary[iid] = {}
        for m in ["iou", "f1", "precision", "recall", "boundary_iou", "gt_ha", "pred_ha", "area_err_pct"]:
            vals = np.array([r[split_key]["per_item"][iid][m] for r in runs], dtype=np.float64)
            per_item_summary[iid][m] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)), 4) if n > 1 else 0.0,
            }

    # Summarize quadrant areas across seeds
    quad_names = list(runs[0][split_key]["quadrants"].keys())
    quad_summary = {}
    for qn in quad_names:
        gt_ha = runs[0][split_key]["quadrants"][qn]["gt_ha"]
        pr_vals = np.array([r[split_key]["quadrants"][qn]["pred_ha"] for r in runs], dtype=np.float64)
        pr_mean = float(np.mean(pr_vals))
        pr_sd = float(np.std(pr_vals, ddof=1)) if n > 1 else 0.0
        quad_summary[qn] = {
            "gt_ha": gt_ha,
            "pred_ha_mean": round(pr_mean, 2),
            "pred_ha_sd": round(pr_sd, 2),
            "signed_err_ha": round(pr_mean - gt_ha, 2),
            "rel_err_pct": round((pr_mean - gt_ha) / (gt_ha + 1e-9) * 100.0, 2) if gt_ha > 0 else None,
        }

    tot_gt = runs[0][split_key]["total_gt_ha"]
    tot_pr_vals = np.array([r[split_key]["total_pred_ha"] for r in runs], dtype=np.float64)
    tot_pr_mean = float(np.mean(tot_pr_vals))
    tot_pr_sd = float(np.std(tot_pr_vals, ddof=1)) if n > 1 else 0.0

    summary["total_gt_ha"] = tot_gt
    summary["total_pred_ha_mean"] = round(tot_pr_mean, 2)
    summary["total_pred_ha_sd"] = round(tot_pr_sd, 2)
    summary["total_area_err_pct_mean"] = round((tot_pr_mean - tot_gt) / (tot_gt + 1e-9) * 100.0, 2)
    summary["per_item"] = per_item_summary
    summary["quadrants"] = quad_summary
    return summary


def compute_paired_stats(
    runs_a: List[Dict[str, Any]],
    runs_b: List[Dict[str, Any]],
    split_key: str,
    preds_a_seed42: List[Dict[str, Any]],
    preds_b_seed42: List[Dict[str, Any]],
    tau_a_42: float,
    tau_b_42: float,
) -> Dict[str, Any]:
    out = {}
    for m in ["iou", "f1", "boundary_iou"]:
        va = np.array([r[split_key][m] for r in runs_a], dtype=np.float64)
        vb = np.array([r[split_key][m] for r in runs_b], dtype=np.float64)
        diff = va - vb
        t_stat, p_t = stats.ttest_rel(va, vb)
        try:
            w_stat, p_w = stats.wilcoxon(diff)
        except Exception:
            w_stat, p_w = 0.0, 1.0
        out[m] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "sd_diff": round(float(np.std(diff, ddof=1)), 4),
            "paired_t_stat": round(float(t_stat), 4),
            "paired_t_p": float(p_t),
            "wilcoxon_p": float(p_w),
        }

    # McNemar's test on seed-42 pixel correctness
    gt_all = np.concatenate([(x["gt"] >= 0.5).flatten() for x in preds_a_seed42])
    pa_all = np.concatenate([(x["probs"] >= tau_a_42).flatten() for x in preds_a_seed42])
    pb_all = np.concatenate([(x["probs"] >= tau_b_42).flatten() for x in preds_b_seed42])
    ca = pa_all == gt_all
    cb = pb_all == gt_all
    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    if n01 + n10 > 0:
        chi2 = ((abs(n10 - n01) - 1.0) ** 2) / (n10 + n01)
        p_mcnemar = float(stats.chi2.sf(chi2, df=1))
    else:
        chi2, p_mcnemar = 0.0, 1.0
    out["mcnemar_seed42"] = {"n10_a_only": n10, "n01_b_only": n01, "chi2": round(float(chi2), 2), "p_value": p_mcnemar}
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Revision Multi-Seed Benchmark on device: {device}")
    print(f"SAM checkpoint: {SAM_CHECKPOINT_PATH} (exists={os.path.exists(SAM_CHECKPOINT_PATH)})")
    print(f"Seeds: {SEEDS} | Epochs: {EPOCHS}")

    data = load_data_splits()
    print(f"Train BI pairs: {len(data['train_bi_pairs'])}, Val 2011 BI pairs: {len(data['val_bi_pairs'])}, Test 2014 BI pairs: {len(data['test_bi_pairs'])}")
    print(f"Train SG scenes: {len(data['train_sg_ids'])}, Val 2011 SG scenes: {len(data['val_sg_ids'])}, Test 2014 SG scenes: {len(data['test_sg_ids'])}")

    archs = [
        "hrsei_gnn",
        "gsri_net",
        "cgmn_net",
        "venagnosis_pfgnn",
        "big_sam_v2_scratch",
        "big_sam_v2_pretrained",
    ]
    ckpt_dir = os.path.join("results", "models", "revision")
    results: Dict[str, Any] = {
        "metadata": {
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "pixel_area_ha": PX_TO_HA,
            "boundary_iou_dilation_ratio": 0.02,
            "boundary_iou_buffer_px": 4,
            "boundary_iou_buffer_m": 120,
            "train_bi_pairs": [f"{a}->{b}" for a, b in data["train_bi_pairs"]],
            "val_bi_pairs": [f"{a}->{b}" for a, b in data["val_bi_pairs"]],
            "test_bi_pairs": [f"{a}->{b}" for a, b in data["test_bi_pairs"]],
            "train_sg_ids": data["train_sg_ids"],
            "val_sg_ids": data["val_sg_ids"],
            "test_sg_ids": data["test_sg_ids"],
        },
        "bitemporal": {},
        "singledate": {},
        "statistical_comparisons": {},
    }

    seed42_bi_preds = {}
    seed42_sg_preds = {}

    # 1. Bi-Temporal Mode
    print("\n================ BI-TEMPORAL BENCHMARK (5 SEEDS) ================")
    for arch in archs:
        runs = []
        t_arch = time.time()
        for sd in SEEDS:
            r = train_one_bitemporal(arch, sd, data, device, ckpt_dir)
            if sd == 42:
                seed42_bi_preds[arch] = (r.pop("_test_preds"), r["val_tau_star"])
            else:
                r.pop("_test_preds", None)
            runs.append(r)

        summary_test = summarize_across_seeds(runs, "test_2014")
        summary_val = summarize_across_seeds(runs, "val_2011")
        summary_full_tau = summarize_across_seeds(runs, "full_2011_2014_at_tau")
        summary_fixed05_test = summarize_across_seeds(runs, "fixed05_epoch50_test_2014")
        summary_fixed05_full = summarize_across_seeds(runs, "fixed05_epoch50_full_2011_2014")

        results["bitemporal"][arch] = {
            "total_params": runs[0]["total_params"],
            "trainable_params": runs[0]["trainable_params"],
            "mean_train_time_sec": round(float(np.mean([r["train_time_sec"] for r in runs])), 2),
            "tau_star_mean": round(float(np.mean([r["val_tau_star"] for r in runs])), 4),
            "tau_star_sd": round(float(np.std([r["val_tau_star"] for r in runs], ddof=1)), 4),
            "test_2014": summary_test,
            "val_2011": summary_val,
            "full_2011_2014_at_tau": summary_full_tau,
            "fixed05_epoch50_test_2014": summary_fixed05_test,
            "fixed05_epoch50_full_2011_2014": summary_fixed05_full,
            "per_seed": runs,
        }
        print(
            f"[BI | {arch:22s}] Test2014 IoU={summary_test['iou']['mean']:.4f}+-{summary_test['iou']['sd']:.4f} | "
            f"F1={summary_test['f1']['mean']:.4f}+-{summary_test['f1']['sd']:.4f} | "
            f"BIoU={summary_test['boundary_iou']['mean']:.4f}+-{summary_test['boundary_iou']['sd']:.4f} | "
            f"Fixed0.5-Test IoU={summary_fixed05_test['iou']['mean']:.4f} ({time.time()-t_arch:.1f}s)"
        )

    # 2. Single-Date Mode
    print("\n================ SINGLE-DATE BENCHMARK (5 SEEDS) ================")
    for arch in archs:
        runs = []
        t_arch = time.time()
        for sd in SEEDS:
            r = train_one_singledate(arch, sd, data, device, ckpt_dir)
            if sd == 42:
                seed42_sg_preds[arch] = (r.pop("_test_preds"), r["val_tau_star"])
            else:
                r.pop("_test_preds", None)
            runs.append(r)

        summary_test = summarize_across_seeds(runs, "test_2014")
        summary_val = summarize_across_seeds(runs, "val_2011")
        summary_full_tau = summarize_across_seeds(runs, "full_2011_2014_at_tau")
        summary_fixed05_test = summarize_across_seeds(runs, "fixed05_epoch50_test_2014")
        summary_fixed05_full = summarize_across_seeds(runs, "fixed05_epoch50_full_2011_2014")

        results["singledate"][arch] = {
            "total_params": runs[0]["total_params"],
            "trainable_params": runs[0]["trainable_params"],
            "mean_train_time_sec": round(float(np.mean([r["train_time_sec"] for r in runs])), 2),
            "tau_star_mean": round(float(np.mean([r["val_tau_star"] for r in runs])), 4),
            "tau_star_sd": round(float(np.std([r["val_tau_star"] for r in runs], ddof=1)), 4),
            "test_2014": summary_test,
            "val_2011": summary_val,
            "full_2011_2014_at_tau": summary_full_tau,
            "fixed05_epoch50_test_2014": summary_fixed05_test,
            "fixed05_epoch50_full_2011_2014": summary_fixed05_full,
            "per_seed": runs,
        }
        print(
            f"[SG | {arch:22s}] Test2014 IoU={summary_test['iou']['mean']:.4f}+-{summary_test['iou']['sd']:.4f} | "
            f"F1={summary_test['f1']['mean']:.4f}+-{summary_test['f1']['sd']:.4f} | "
            f"BIoU={summary_test['boundary_iou']['mean']:.4f}+-{summary_test['boundary_iou']['sd']:.4f} | "
            f"Fixed0.5-Test IoU={summary_fixed05_test['iou']['mean']:.4f} ({time.time()-t_arch:.1f}s)"
        )

    # 3. Statistical Comparisons
    for mode, store, p42 in [
        ("bitemporal", results["bitemporal"], seed42_bi_preds),
        ("singledate", results["singledate"], seed42_sg_preds),
    ]:
        results["statistical_comparisons"][mode] = {}
        for ref_arch in ["venagnosis_pfgnn", "hrsei_gnn", "cgmn_net", "gsri_net", "big_sam_v2_scratch"]:
            results["statistical_comparisons"][mode][f"pretrained_vs_{ref_arch}"] = compute_paired_stats(
                store["big_sam_v2_pretrained"]["per_seed"],
                store[ref_arch]["per_seed"],
                "test_2014",
                p42["big_sam_v2_pretrained"][0],
                p42[ref_arch][0],
                p42["big_sam_v2_pretrained"][1],
                p42[ref_arch][1],
            )

    out_path = os.path.join("results", "tables", "revision_multiseed_benchmark.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete multi-seed benchmark results to {out_path}")


if __name__ == "__main__":
    main()
