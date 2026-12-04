import os
import logging
from datetime import datetime


def create_timestamped_dir(base_dir, suffix=''):
    """
    Create a timestamped directory.
    
    Args:
        base_dir: Base directory path
        suffix: Suffix to add to directory name (e.g., '_log', '_output')
        
    Returns:
        timestamped_dir: Path to the created directory
        timestamp: Timestamp string used for directory name
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"{timestamp}{suffix}"
    timestamped_dir = os.path.join(base_dir, dir_name)
    os.makedirs(timestamped_dir, exist_ok=True)
    return timestamped_dir, timestamp


def setup_logger(log_dir, name='train', level=logging.INFO, create_timestamped_subdir=True):
    """
    Setup logger for training/inference.
    
    Args:
        log_dir: Base directory to save log files
        name: Logger name
        level: Logging level
        create_timestamped_subdir: If True, create a timestamped subdirectory
        
    Returns:
        logger: Logger instance
        actual_log_dir: Actual directory where log file is saved
        timestamp: Timestamp string used for directory name
    """
    if create_timestamped_subdir:
        actual_log_dir, timestamp = create_timestamped_dir(log_dir, suffix='_log')
    else:
        actual_log_dir = log_dir
        timestamp = None
        os.makedirs(actual_log_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # File handler
    log_file = os.path.join(actual_log_dir, f'{name}.log')
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger, actual_log_dir, timestamp


def log_model_info(logger, model):
    """Log model information"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info("=" * 50)
    logger.info("Model Information")
    logger.info("=" * 50)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    #logger.info(f"Model architecture:\n{model}")
    logger.info("=" * 50)


def log_config(logger, config):
    """Log configuration"""
    logger.info("=" * 50)
    logger.info("Configuration")
    logger.info("=" * 50)
    for key, value in config.__dict__.items():
        logger.info(f"{key}: {value}")
    logger.info("=" * 50)

