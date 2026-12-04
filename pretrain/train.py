"""
Pretraining of the reconstruction network UNet_4 (SI Note S2): four BSE channels -> surface normals of the
registered AFM height maps. Loss: L1 + (1 - cos) between predicted and AFM normals; Adam; the checkpoint with the
lowest held-out loss is kept (<save_dir>/<time>_checkpoint/best_model.pth).
"""

import os
import sys
import torch
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import numpy as np
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models import UNet_4
from src.data import get_data_loaders
from src.config.config import load_config, create_parser
from src.utils.logger import setup_logger, log_model_info, log_config, create_timestamped_dir
from src.utils.tools import cosine_normal_loss

def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(model, train_loader, optimizer, device, epoch, writer, config):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    running_base = 0.0
    running_cos = 0.0
    num_batches = len(train_loader)

    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.num_epochs}')

    for batch_idx, (inputs, normal_label) in enumerate(pbar):
        inputs = inputs.to(device)        # [B, 4, H, W]
        normal_label = normal_label.to(device)  # [B, 3, H, W]

        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)          # [B, 3, H, W]

        base_loss = F.l1_loss(outputs, normal_label, reduction="mean")
        cos_loss = cosine_normal_loss(outputs, normal_label)
        loss = base_loss + cos_loss

        # Backward pass
        loss.backward()
        optimizer.step()

        # Update statistics
        b = inputs.size(0)
        running_loss += loss.item() * b
        running_base += base_loss.item() * b
        running_cos += cos_loss.item() * b
        current_loss = loss.item()

        # Update progress bar
        pbar.set_postfix({'loss': f'{current_loss:.6f}'})

        # Log to tensorboard
        if (batch_idx + 1) % config.log_interval == 0:
            global_step = epoch * num_batches + batch_idx
            writer.add_scalar('Train/SumLoss', loss.item(), global_step)
            writer.add_scalar('Train/BaseLoss', base_loss.item(), global_step)
            writer.add_scalar('Train/CosLoss', cos_loss.item(), global_step)
            writer.add_scalar('Train/LearningRate', optimizer.param_groups[0]['lr'], global_step)

    n = max(len(train_loader.dataset), 1)
    epoch_base = running_base / n
    epoch_cos = running_cos / n
    epoch_sum = running_loss / n
    return epoch_base, epoch_cos, epoch_sum


def evaluate(model, test_loader, device):
    model.eval()
    total_loss = 0.0
    total_base = 0.0
    total_cos = 0.0
    total_n = 0

    with torch.no_grad():
        for inputs, normal_label in test_loader:
            inputs = inputs.to(device)
            normal_label = normal_label.to(device)

            outputs = model(inputs)

            base_loss = F.l1_loss(outputs, normal_label, reduction="mean")
            cos_loss = cosine_normal_loss(outputs, normal_label)

            loss = base_loss + cos_loss

            b = inputs.size(0)
            total_loss += loss.item() * b
            total_base += base_loss.item() * b
            total_cos += cos_loss.item() * b
            total_n += b

    total_n = max(total_n, 1)
    return total_base / total_n, total_cos / total_n, total_loss / total_n


def main():
    # Parse arguments
    parser = create_parser()
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config, args)
    missing = [f'--{k}' for k in ('image_dir', 'depth_dir', 'save_dir', 'log_dir') if not getattr(config, k, None)]
    if missing:
        parser.error('required: ' + ', '.join(missing))

    # Set random seed
    set_seed(config.seed)

    # Setup device
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    if config.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
        config.device = 'cpu'

    # Create directories
    os.makedirs(config.save_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    # Setup logger (creates timestamped subdirectory)
    logger, actual_log_dir, timestamp = setup_logger(config.log_dir, name='train', create_timestamped_subdir=True)
    logger.info("Starting training...")
    logger.info(f"Log directory: {actual_log_dir}")
    log_config(logger, config)

    # Create timestamped checkpoint directory
    actual_checkpoint_dir, checkpoint_timestamp = create_timestamped_dir(config.save_dir, suffix='_checkpoint')
    logger.info(f"Checkpoint directory: {actual_checkpoint_dir}")

    # TensorBoard (inside the timestamped log directory)
    tb_dir = os.path.join(actual_log_dir, 'tensorboard')
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(tb_dir)
    logger.info(f"TensorBoard logs saved to: {tb_dir}")

    # Load data
    logger.info("Loading dataset...")
    train_loader, test_loader = get_data_loaders(
        image_dir=config.image_dir,
        depth_dir=config.depth_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        train_ratio=config.train_ratio,
        seed=config.seed,
    )
    logger.info(f"Train dataset: {len(train_loader.dataset)} samples")
    logger.info(f"Test dataset: {len(test_loader.dataset)} samples")

    # Create model
    logger.info("Creating model...")
    model = UNet_4(init_weights=True)
    model.to(device)
    log_model_info(logger, model)

    # Setup optimizer
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    logger.info(f"Using optimizer: adam, lr={config.learning_rate}")

    train_losses = []
    test_losses = []
    best_test_loss = float('inf')

    # Training loop
    logger.info("Starting training loop...")
    for epoch in range(config.num_epochs):
        # Train
        train_base, train_cos, train_sum = train_epoch(
            model, train_loader, optimizer, device, epoch, writer, config
        )
        train_losses.append(train_sum)

        # Evaluate on test set
        test_base, test_cos, test_sum = evaluate(model, test_loader, device)
        test_losses.append(test_sum)

        logger.info(
            f"Epoch {epoch+1}/{config.num_epochs} | "
            f"Train: base={train_base:.6f}, cos={train_cos:.6f}, sum={train_sum:.6f} | "
            f"Test:  base={test_base:.6f}, cos={test_cos:.6f}, sum={test_sum:.6f}"
        )

        # Log to tensorboard
        writer.add_scalar('Train/EpochSumLoss', train_sum, epoch)
        writer.add_scalar('Train/EpochBaseLoss', train_base, epoch)
        writer.add_scalar('Train/EpochCosLoss', train_cos, epoch)

        writer.add_scalar('Test/EpochSumLoss', test_sum, epoch)
        writer.add_scalar('Test/EpochBaseLoss', test_base, epoch)
        writer.add_scalar('Test/EpochCosLoss', test_cos, epoch)

        # Keep the model with the lowest held-out loss
        if test_sum < best_test_loss:
            best_test_loss = test_sum
            best_path = os.path.join(actual_checkpoint_dir, 'best_model.pth')
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'loss': test_sum}, best_path)
            logger.info(f"Best model saved: {best_path} (test loss: {test_sum:.6f})")

    # Plot and save loss curve
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, config.num_epochs + 1), train_losses, label='Training Loss', linewidth=2)
    plt.plot(range(1, config.num_epochs + 1), test_losses, label='Test Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Test Loss Curves', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Save loss plot in the timestamped log directory
    loss_plot_path = os.path.join(actual_log_dir, 'training_loss_plot.png')
    plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Loss plot saved: {loss_plot_path}")

    writer.close()

    logger.info("Training completed!")
    logger.info(f"Best test loss: {best_test_loss:.6f}")
    print("\nTraining completed!")
    print(f"Best test loss: {best_test_loss:.6f}")
    print(f"Best model saved to: {os.path.join(actual_checkpoint_dir, 'best_model.pth')}")
    print(f"Logs saved to: {actual_log_dir}")


if __name__ == "__main__":
    main()
