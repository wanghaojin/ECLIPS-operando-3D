import os
import yaml
import argparse
from typing import Optional


class Config:
    """Training configuration (defaults < config.yaml < command line)"""

    def __init__(self):
        # Locations (command line only: --image_dir, --depth_dir, --save_dir, --log_dir)
        self.image_dir = None   # BSE images {n}-{a}.npy
        self.depth_dir = None   # height maps {n}.npy (same n)
        self.save_dir = None    # checkpoints
        self.log_dir = None     # log file and TensorBoard files
        self.train_ratio = 0.9  # random split of the regions; the rest is held out for testing

        # Training settings
        self.batch_size = 12
        self.num_workers = 4
        self.num_epochs = 500
        self.learning_rate = 1e-5

        # Logging settings
        self.log_interval = 10  # Log every N iterations

        # Device settings
        self.device = 'cuda'  # 'cuda' or 'cpu'
        self.seed = 42

    def update_from_dict(self, config_dict):
        """Update configuration from dictionary"""
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: Unknown config key: {key}")

    def update_from_args(self, args):
        """Update configuration from command line arguments"""
        for key, value in vars(args).items():
            if value is not None and hasattr(self, key):
                setattr(self, key, value)

    def save(self, path):
        """Save configuration to YAML file"""
        config_dict = {k: v for k, v in self.__dict__.items()
                      if not k.startswith('_')}
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    def __repr__(self):
        return f"Config({', '.join(f'{k}={v}' for k, v in self.__dict__.items())})"


def load_config(config_path: Optional[str] = None,
                args: Optional[argparse.Namespace] = None) -> Config:
    """
    Load configuration from YAML file and/or command line arguments.

    Priority: command line args > YAML file > default values

    Args:
        config_path: Path to YAML configuration file
        args: Command line arguments (from argparse)

    Returns:
        Config object
    """
    config = Config()

    # Load from YAML file if provided
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
            if yaml_config:
                config.update_from_dict(yaml_config)

    # Override with command line arguments if provided
    if args:
        config.update_from_args(args)

    return config


def create_parser():
    """Create argument parser for command line configuration"""
    parser = argparse.ArgumentParser(description='Pretraining of UNet_4: four BSE channels -> surface normals')

    # Dataset arguments
    parser.add_argument('--image_dir', type=str, default=None,
                       help='Folder of the BSE images {n}-{a}.npy, a = 0, 90, 180, 270 (required)')
    parser.add_argument('--depth_dir', type=str, default=None,
                       help='Folder of the height maps {n}.npy with the same n, heights in pixel units (required)')
    parser.add_argument('--train_ratio', type=float, default=None,
                       help='Ratio of training regions (default: 0.9)')

    # Training arguments
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Number of data loading workers')
    parser.add_argument('--num_epochs', type=int, default=None,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='Learning rate')

    # Output arguments
    parser.add_argument('--save_dir', type=str, default=None,
                       help='Folder for checkpoints (required)')
    parser.add_argument('--log_dir', type=str, default=None,
                       help='Folder for logs and TensorBoard files (required)')

    # Device arguments
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed')

    # Config file
    parser.add_argument('--config', type=str, default=None,
                       help='Path to YAML configuration file')

    return parser
