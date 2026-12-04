import torch
import torch.nn.functional as F


def compute_normal_map_from_depth(depth_tensor):
    """
    Compute normal map from depth map using Scharr operator.
    
    Args:
        depth_tensor: Depth map tensor with shape [H, W]
        
    Returns:
        normal_map: Normal map tensor with shape [3, H, W] (nx, ny, nz)
                   Normalized to unit length
    """
    # Scharr operator kernels (more accurate than Sobel)
    scharr_kernel_x = torch.tensor(
        [[[[ -3, 0, 3],
           [ -10, 0, 10],
           [ -3, 0, 3]]]], dtype=torch.float32) / 32
    
    scharr_kernel_y = torch.tensor(
        [[[[ -3, -10, -3],
           [  0,  0,  0],
           [  3,  10,  3]]]], dtype=torch.float32) / 32

    # Prepare depth tensor for convolution
    depth_4d = depth_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    depth_4d = F.pad(depth_4d, (1, 1, 1, 1), mode='replicate')
    
    # Compute gradients
    gx = F.conv2d(depth_4d, scharr_kernel_x)
    gy = F.conv2d(depth_4d, scharr_kernel_y)

    gx = gx.squeeze(0).squeeze(0)  # [H, W]
    gy = gy.squeeze(0).squeeze(0)  # [H, W]

    # Construct normal vector: (-gx, -gy, 1)
    ones = torch.ones_like(gx)
    normal_map = torch.stack([-gx, -gy, ones], dim=0)  # [3, H, W]
    
    # Normalize to unit length
    normal_map = F.normalize(normal_map, p=2, dim=0)
    
    return normal_map

