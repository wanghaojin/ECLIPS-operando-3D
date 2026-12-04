import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from torchvision import transforms

try:
    from ..utils.normal_map import compute_normal_map_from_depth
except ImportError:
    # Fallback for direct execution
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    from src.utils.normal_map import compute_normal_map_from_depth


class DepthDataset(Dataset):
    """
    Dataset of four-channel BSE images and the corresponding height maps.

    Each sample consists of:
    - Input: 4-channel image (channels 0, 90, 180, 270), each scaled to [0, 1] by its own minimum and maximum [4, H, W]
    - Target: normal map computed from the height map [3, H, W]
    Every region gives transform_variations random 512 x 512 crops per epoch (the same window for input and target).
    """

    def __init__(self, image_paths, depth_paths, transform_variations=4):
        """
        Args:
            image_paths: List of lists, each inner list contains the 4 image paths of one region (0, 90, 180, 270)
            depth_paths: List of height-map paths
            transform_variations: Number of random crops per region and epoch
        """
        self.image_paths = image_paths
        self.depth_paths = depth_paths
        self.transform_variations = transform_variations

    def __len__(self):
        return len(self.depth_paths) * self.transform_variations

    def __getitem__(self, idx):
        """
        Get a sample from the dataset.

        Args:
            idx: Index of the sample

        Returns:
            input_tensor: [4, 512, 512] - 4-channel BSE images
            normal_t: [3, 512, 512] - Normal map (nx, ny, nz)
        """
        return self.load_sample(idx // self.transform_variations)

    def load_sample(self, original_idx):
        """Random 512 x 512 window of region original_idx (input channels and normal map)."""
        images = []
        crop_size = (512, 512)

        # Load and process 4 angle images
        for idx_img, img_path in enumerate(self.image_paths[original_idx]):
            img = np.load(img_path).astype(np.float32)

            # Normalize SEM image to [0, 1] range
            img_min = img.min()
            img_max = img.max()
            if img_max > img_min:  # Avoid division by zero
                img = (img - img_min) / (img_max - img_min)
            else:
                img = np.zeros_like(img)

            # PIL Image.fromarray can handle float32 arrays in [0,1] range
            # It will create a mode 'F' (32-bit floating point) image
            pil_img = Image.fromarray(img, mode='F')

            # Determine crop parameters (same for all 4 angles)
            if idx_img == 0:
                i, j, h, w = transforms.RandomCrop.get_params(
                    pil_img, output_size=crop_size
                )

            pil_img = transforms.functional.crop(pil_img, i, j, h, w)
            img_tensor = self.pil_image_to_tensor_no_normalization(pil_img)
            images.append(img_tensor)

        # Concatenate 4 angles as 4 channels
        input_tensor = torch.cat(images, dim=0)

        # Load and process depth map
        depth = np.load(self.depth_paths[original_idx]).astype(np.float32)

        depth_pil = Image.fromarray(depth)
        depth_pil = transforms.functional.crop(depth_pil, i, j, h, w)  # Same crop as images

        depth_np = np.array(depth_pil, dtype=np.float32)
        depth_t = torch.from_numpy(depth_np)

        # Compute normal map from depth map
        normal_t = compute_normal_map_from_depth(depth_t)

        return input_tensor, normal_t

    @staticmethod
    def pil_image_to_tensor_no_normalization(img):
        """
        Convert PIL Image to tensor without normalization.

        Args:
            img: PIL Image

        Returns:
            tensor_img: torch.Tensor with shape [C, H, W] or [1, H, W]
        """
        np_img = np.array(img, dtype=np.float32)
        tensor_img = torch.from_numpy(np_img)
        if tensor_img.ndim == 2:
            tensor_img = tensor_img.unsqueeze(0)  # [H, W] -> [1, H, W]
        else:
            tensor_img = tensor_img.permute(2, 0, 1)  # [H, W, C] -> [C, H, W]
        return tensor_img
