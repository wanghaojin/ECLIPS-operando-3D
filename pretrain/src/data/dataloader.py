import os
import glob
import random
from collections import defaultdict
from torch.utils.data import DataLoader

from .dataset import DepthDataset


def get_data_loaders(image_dir, depth_dir, batch_size=4, num_workers=4, train_ratio=0.9, seed=42):
    """
    Create data loaders for training and testing with a random train/test split of the regions.

    Args:
        image_dir: folder of the BSE images {n}-{a}.npy (a = 0, 90, 180, 270)
        depth_dir: folder of the height maps {n}.npy
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        train_ratio: Ratio of training regions (default: 0.9); the other regions form the test set
        seed: Random seed for reproducible split

    Returns:
        train_loader: DataLoader for training
        test_loader: DataLoader for testing

    Data layout:
        image_dir/  1-0.npy, 1-90.npy, 1-180.npy, 1-270.npy, 2-0.npy, ...   (BSE images)
        depth_dir/  1.npy, 2.npy, ...                                         (height maps, same names)
    """
    image_files = glob.glob(os.path.join(image_dir, '*.npy'))

    # Group images by group number
    group_images = defaultdict(list)
    for img_file in image_files:
        filename = os.path.basename(img_file)
        try:
            group_num, angle = filename.split('.')[0].split('-')
            group_images[group_num].append(img_file)
        except ValueError:
            print(f"Warning: Invalid filename format: {filename}")
            continue

    # Validate and collect valid samples
    valid_image_paths = []
    valid_depth_paths = []
    count = 0

    for group_num, img_list in group_images.items():
        if len(img_list) == 4:
            depth_file = os.path.join(depth_dir, f'{group_num}.npy')
            if os.path.exists(depth_file):
                # Sort images by angle (0, 90, 180, 270)
                img_list.sort(key=lambda x: int(
                    os.path.basename(x).split('-')[1].split('.')[0]))
                valid_image_paths.append(img_list)
                valid_depth_paths.append(depth_file)
                count += 1
            else:
                print(f"Warning: {group_num} depth map not found.")
        else:
            print(f"Warning: {group_num} has {len(img_list)} images (expected 4).")

    print(f"Found {count} valid samples.")

    # Split dataset into train and test
    random.seed(seed)
    indices = list(range(count))
    random.shuffle(indices)

    train_size = int(count * train_ratio)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]

    train_image_paths = [valid_image_paths[i] for i in train_indices]
    train_depth_paths = [valid_depth_paths[i] for i in train_indices]
    test_image_paths = [valid_image_paths[i] for i in test_indices]
    test_depth_paths = [valid_depth_paths[i] for i in test_indices]

    print(f"Train set: {len(train_image_paths)} samples ({len(train_image_paths)/count*100:.1f}%)")
    print(f"Test set: {len(test_image_paths)} samples ({len(test_image_paths)/count*100:.1f}%)")

    # Create datasets
    train_dataset = DepthDataset(train_image_paths, train_depth_paths)
    test_dataset = DepthDataset(test_image_paths, test_depth_paths)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # Speed up data transfer to GPU
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # No need to shuffle test set
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader

