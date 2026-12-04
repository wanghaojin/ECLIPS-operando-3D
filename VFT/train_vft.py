# train_vft.py: train the VFT on the EA labels of the explicit simulation (ea.py)
from __future__ import annotations
import argparse
import os
os.environ["MPLBACKEND"] = "Agg"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

from data_and_ops import VFExposedAngleDataset, list_pairs_by_basename
from vft_model import VFTransformer
from utils import set_seed


# =========================================================
# Settings (the data and output folders are given on the command line)
# =========================================================
CFG = {
    # -------- paths --------
    "depth_dir": None,        # --depth_dir: height maps (512,512) in metres
    "ea_dir": None,           # --ea_dir: EA labels (512,512,100,100) 0/1
    "out_dir": None,          # --out_dir: checkpoints and plots
    "log_dir": None,          # --log_dir: TensorBoard log folder

    # -------- emission-direction grid --------
    "phi_num": 100,

    # -------- VF config --------
    "vf_size": 65,
    "pad": 32,
    "center_loss_size": 50,              # central 50×50 region of the EA output (full loss weight)

    # -------- depth->normal --------
    "pixel_size": None,                  # --pixel_size: metres per pixel of the height maps

    # -------- model --------
    "model": "transformer",
    "d_model": 128,                      # Transformer feature dimension
    "n_heads": 4,                        # number of Transformer attention heads
    "n_layers": 2,                       # number of Transformer encoder layers

    # -------- train --------
    "seed": 42,
    "device": "cuda",                    # falls back to the CPU if CUDA is not available
    "batch_size": 128,
    "num_workers": 6,
    "lr": 1e-4,                          # AdamW learning rate (weight decay 1e-4, cosine annealing)
    "epochs": 200,

    # -------- dataset --------
    "train_ratio": 0.8,                  # 80% training, 20% test (random, by pixel)

    # -------- visualization --------
    "vis_interval": 1,                   # plot every N epochs
    "vis_num_samples": 4,                # samples per plot

    # -------- loss --------
    # BCEWithLogitsLoss on the EA: central 50×50 region of the direction grid weighted 1.0,
    # outer region weighted outer_loss_weight
    "outer_loss_weight": 0.5,
}

# CFG entries that are stored in the checkpoints (the folders are local to the training machine)
CKPT_CFG_EXCLUDE = ("depth_dir", "ea_dir", "out_dir", "log_dir", "device", "num_workers")


def split_train_test(dataset, train_ratio: float, seed: int = 42):
    """
    Random train/test split.
    """
    np.random.seed(seed)
    n = len(dataset)
    indices = np.random.permutation(n)
    split = int(n * train_ratio)
    train_indices = indices[:split]
    test_indices = indices[split:]
    return Subset(dataset, train_indices), Subset(dataset, test_indices)


def parse_args():
    ap = argparse.ArgumentParser(description="Train the VFT on the EA labels of the explicit simulation.")
    ap.add_argument("--depth_dir", required=True, help="height maps {name}.npy in metres")
    ap.add_argument("--ea_dir", required=True, help="EA labels {name}.npy (H, W, P, P) of ea.py, same names")
    ap.add_argument("--pixel_size", type=float, required=True, help="metres per pixel of the height maps")
    ap.add_argument("--out_dir", required=True, help="output folder for checkpoints and plots")
    ap.add_argument("--log_dir", required=True, help="TensorBoard log folder")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"], help=f"training epochs (default {CFG['epochs']})")
    a = ap.parse_args()
    CFG.update(depth_dir=a.depth_dir, ea_dir=a.ea_dir, out_dir=a.out_dir,
               log_dir=a.log_dir, epochs=a.epochs, pixel_size=a.pixel_size)


def main():
    parse_args()
    os.makedirs(CFG["out_dir"], exist_ok=True)
    set_seed(CFG["seed"])

    device = torch.device(CFG["device"] if (CFG["device"] == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[Device] {device}")

    # ---- TensorBoard ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{CFG['model']}_{timestamp}"
    writer = SummaryWriter(os.path.join(CFG["log_dir"], run_name))
    print(f"[TensorBoard] Logging to {CFG['log_dir']}/{run_name}")

    # folder for the plots
    vis_dir = os.path.join(CFG["out_dir"], "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    # ---- resolve pairs ----
    depth_paths, ea_paths = list_pairs_by_basename(
        depth_dir=CFG["depth_dir"],
        ea_dir=CFG["ea_dir"],
    )
    print(f"[Data] depth files: {len(depth_paths)}")

    # ---- dataset ----
    full_dataset = VFExposedAngleDataset(
        depth_paths=depth_paths,
        ea_paths=ea_paths,
        pixel_size=CFG["pixel_size"],
        phi_num=CFG["phi_num"],
        vf_size=CFG["vf_size"],
        pad=CFG["pad"],
        device_for_normal_cache=str(device),
        use_memmap_label=True,
    )
    print(f"[Data] Total samples: {len(full_dataset)} (every pixel of every map)")

    # ---- train/test split ----
    train_dataset, test_dataset = split_train_test(
        full_dataset, CFG["train_ratio"], CFG["seed"]
    )
    print(f"[Data] Train: {len(train_dataset)}, Test: {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=CFG["batch_size"],
        shuffle=True,
        num_workers=CFG["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    # ---- model ----
    model = VFTransformer(
        phi_num=CFG["phi_num"],
        in_ch=3,
        d_model=CFG["d_model"],
        n_heads=CFG["n_heads"],
        n_layers=CFG["n_layers"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Trainable parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-4)

    # learning-rate schedule
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"], eta_min=1e-6)

    # loss weight map: central 50×50 = 1.0, outer region = outer_loss_weight
    P = CFG["phi_num"]
    c_size = CFG["center_loss_size"]
    c_start = (P - c_size) // 2
    c_end = c_start + c_size

    loss_weight = torch.ones(P, P, device=device) * CFG["outer_loss_weight"]
    loss_weight[c_start:c_end, c_start:c_end] = 1.0
    print(f"[Loss Weight] Center {c_size}x{c_size} = 1.0, Outer = {CFG['outer_loss_weight']}")

    best_train_loss = float('inf')
    global_step = 0

    print("\n" + "="*60)
    print("Starting Training...")
    print("="*60 + "\n")

    for epoch in range(1, CFG["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        epoch_bce = 0.0
        n_batches = 0

        for batch in train_loader:
            vf = batch["vf"].to(device, non_blocking=True)              # B×3×65×65
            ea_gt = batch["ea"].to(device, non_blocking=True)           # B×P×P

            logits = model(vf)                                          # B×P×P

            # weighted BCE loss: central region high, outer region low
            bce_per_elem = nn.functional.binary_cross_entropy_with_logits(
                logits, ea_gt, reduction='none'
            )  # B×P×P
            weighted_bce = bce_per_elem * loss_weight.unsqueeze(0)  # B×P×P
            loss_bce = weighted_bce.mean()
            loss = loss_bce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # gradient clipping
            opt.step()

            epoch_loss += float(loss.item())
            epoch_bce += float(loss_bce.item())
            n_batches += 1
            global_step += 1

            # TensorBoard: every 10 steps
            if global_step % 10 == 0:
                writer.add_scalar("Loss/train_step", loss.item(), global_step)

        # ---- end of epoch ----
        avg_loss = epoch_loss / n_batches
        avg_bce = epoch_bce / n_batches
        current_lr = opt.param_groups[0]['lr']

        # TensorBoard: every epoch
        writer.add_scalar("Loss/train_epoch", avg_loss, epoch)
        writer.add_scalar("Loss/bce_epoch", avg_bce, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        print(f"[Epoch {epoch:03d}/{CFG['epochs']}] Loss={avg_loss:.6f}  BCE={avg_bce:.6f}  LR={current_lr:.2e}")

        # update the learning rate
        scheduler.step()

        # ---- plots every vis_interval epochs ----
        if epoch % CFG["vis_interval"] == 0:
            model.eval()
            with torch.no_grad():
                # samples occluded in the central region (not all 1)
                P = CFG["phi_num"]
                c_size = CFG["center_loss_size"]
                c_start = (P - c_size) // 2
                c_end = c_start + c_size

                # find occluded samples
                occluded_indices = []
                search_count = min(1000, len(train_dataset))  # search at most 1000 samples
                search_indices = np.random.permutation(len(train_dataset))[:search_count]

                for idx in search_indices:
                    sample = train_dataset[idx]
                    ea_gt_s = sample["ea"].numpy()
                    center_region = ea_gt_s[c_start:c_end, c_start:c_end]
                    occlusion_ratio = 1.0 - center_region.mean()
                    if occlusion_ratio > 0.01:  # at least 1% occluded
                        occluded_indices.append((idx, occlusion_ratio))

                # sort by occluded fraction, keep the most representative ones
                occluded_indices.sort(key=lambda x: x[1], reverse=True)
                vis_indices = [idx for idx, _ in occluded_indices[:CFG["vis_num_samples"]]]

                if len(vis_indices) == 0:
                    # none occluded: random samples
                    vis_indices = np.random.choice(len(train_dataset), min(CFG["vis_num_samples"], len(train_dataset)), replace=False).tolist()
                    print("  [Vis] No occluded samples found, using random samples")
                else:
                    print(f"  [Vis] Found {len(occluded_indices)} occluded samples, visualizing top {len(vis_indices)}")

                for i, idx in enumerate(vis_indices):
                    sample = train_dataset[idx]
                    vf_s = sample["vf"].unsqueeze(0).to(device)
                    ea_gt_s = sample["ea"].numpy()

                    logits_s = model(vf_s)
                    ea_pred_s = torch.sigmoid(logits_s).squeeze(0).cpu().numpy()

                    # MAE in the central region
                    center_gt = ea_gt_s[c_start:c_end, c_start:c_end]
                    center_pred = ea_pred_s[c_start:c_end, c_start:c_end]
                    center_mae = np.abs(center_pred - center_gt).mean()

                    # comparison figure
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

                    im0 = axes[0].imshow(ea_gt_s, cmap='viridis', vmin=0, vmax=1)
                    axes[0].set_title(f'GT (idx={idx})')
                    # outline the central region
                    rect0 = mpatches.Rectangle((c_start-0.5, c_start-0.5), c_size, c_size,
                                              linewidth=2, edgecolor='red', facecolor='none', linestyle='--')
                    axes[0].add_patch(rect0)
                    plt.colorbar(im0, ax=axes[0], fraction=0.046)

                    im1 = axes[1].imshow(ea_pred_s, cmap='viridis', vmin=0, vmax=1)
                    axes[1].set_title(f'Pred (idx={idx})')
                    rect1 = mpatches.Rectangle((c_start-0.5, c_start-0.5), c_size, c_size,
                                              linewidth=2, edgecolor='red', facecolor='none', linestyle='--')
                    axes[1].add_patch(rect1)
                    plt.colorbar(im1, ax=axes[1], fraction=0.046)

                    diff = np.abs(ea_pred_s - ea_gt_s)
                    im2 = axes[2].imshow(diff, cmap='hot', vmin=0, vmax=1)
                    axes[2].set_title(f'|Diff| (center MAE={center_mae:.4f})')
                    rect2 = mpatches.Rectangle((c_start-0.5, c_start-0.5), c_size, c_size,
                                              linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--')
                    axes[2].add_patch(rect2)
                    plt.colorbar(im2, ax=axes[2], fraction=0.046)

                    plt.suptitle(f'Epoch {epoch} | Center MAE={center_mae:.4f}', fontsize=12)
                    plt.tight_layout()

                    # write to TensorBoard
                    writer.add_figure(f"EA_comparison/sample_{i}", fig, epoch)
                    plt.close(fig)

            model.train()

        # ---- test-set evaluation ----
        test_loss = avg_loss
        if len(test_dataset) > 0:
            model.eval()
            test_loader = DataLoader(
                test_dataset,
                batch_size=CFG["batch_size"],
                shuffle=False,
                num_workers=CFG["num_workers"],
                pin_memory=True,
            )
            test_epoch_loss = 0.0
            test_n_batches = 0
            with torch.no_grad():
                for batch in test_loader:
                    vf = batch["vf"].to(device, non_blocking=True)
                    ea_gt = batch["ea"].to(device, non_blocking=True)
                    logits = model(vf)
                    bce_per_elem = nn.functional.binary_cross_entropy_with_logits(
                        logits, ea_gt, reduction='none'
                    )
                    weighted_bce = bce_per_elem * loss_weight.unsqueeze(0)
                    test_epoch_loss += weighted_bce.mean().item()
                    test_n_batches += 1

            test_loss = test_epoch_loss / test_n_batches
            writer.add_scalar("Loss/test_epoch", test_loss, epoch)
            print(f"  [Test] Loss={test_loss:.6f}")
            model.train()

        # ---- save the best model (by test loss) ----
        if test_loss < best_train_loss:
            best_train_loss = test_loss
            best_path = os.path.join(CFG["out_dir"], "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "test_loss": test_loss,
                "CFG": {k: v for k, v in CFG.items() if k not in CKPT_CFG_EXCLUDE},
            }, best_path)
            print(f"  -> New best! Saved to {best_path}")

        # ---- periodic checkpoints ----
        if epoch % 20 == 0:
            ckpt_path = os.path.join(CFG["out_dir"], f"epoch_{epoch:03d}.pth")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "CFG": {k: v for k, v in CFG.items() if k not in CKPT_CFG_EXCLUDE},
            }, ckpt_path)
            print(f"  -> Checkpoint: {ckpt_path}")

    writer.close()
    print("\n" + "="*60)
    print(f"Training done. Best test loss: {best_train_loss:.6f}")
    print("="*60)


if __name__ == "__main__":
    main()
