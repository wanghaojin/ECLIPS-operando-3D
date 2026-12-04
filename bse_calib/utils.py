# utils.py - helper functions
"""
Contents:
1. Depth -> Normal Map (Scharr operator)
2. Normal -> Slope (surface gradient / tilt)
3. Normal -> Curvature (surface curvature)
"""

import torch
import torch.nn.functional as F


# =============================================================================
# Depth -> Normal Map (Scharr operator)
# =============================================================================
def compute_normal_from_depth(
    depth: torch.Tensor,
    pixel_size: float = 1.0,
) -> torch.Tensor:
    """
    Compute the normal map from a depth map

    Args:
        depth: (H, W) or (B, 1, H, W) depth map
        pixel_size: physical pixel size, used to scale the gradient

    Returns:
        normal: (3, H, W) or (B, 3, H, W) normal map (nx, ny, nz)
    """
    # Handle input dimensions
    squeeze_batch = False
    if depth.dim() == 2:
        depth = depth.unsqueeze(0).unsqueeze(0)  # (H,W) -> (1,1,H,W)
        squeeze_batch = True
    elif depth.dim() == 3:
        depth = depth.unsqueeze(1)  # (B,H,W) -> (B,1,H,W)
    
    device = depth.device
    dtype = depth.dtype
    
    # Scharr operator
    scharr_x = torch.tensor(
        [[[[-3,  0,  3],
           [-10, 0, 10],
           [-3,  0,  3]]]], dtype=dtype, device=device
    ) / (32.0 * pixel_size)
    
    scharr_y = torch.tensor(
        [[[[-3, -10, -3],
           [ 0,   0,  0],
           [ 3,  10,  3]]]], dtype=dtype, device=device
    ) / (32.0 * pixel_size)
    
    # Pad and compute the gradient
    depth_padded = F.pad(depth, (1, 1, 1, 1), mode='replicate')
    gx = F.conv2d(depth_padded, scharr_x)  # ∂z/∂x
    gy = F.conv2d(depth_padded, scharr_y)  # ∂z/∂y

    # Normal: n = (-∂z/∂x, -∂z/∂y, 1), normalized
    ones = torch.ones_like(gx)
    normal = torch.cat([-gx, -gy, ones], dim=1)  # (B, 3, H, W)
    normal = F.normalize(normal, p=2, dim=1)
    
    if squeeze_batch:
        normal = normal.squeeze(0)  # (1,3,H,W) -> (3,H,W)
    
    return normal


# =============================================================================
# Normal -> Slope (surface tilt)
# =============================================================================
def compute_slope_from_normal(normal: torch.Tensor) -> torch.Tensor:
    """
    Compute the surface tilt from the normal

    slope = sqrt(nx² + ny²)

    Physical meaning: slope = 0 is a horizontal surface; slope close to 1 is nearly vertical

    Args:
        normal: (3, H, W) or (B, 3, H, W) normal map

    Returns:
        slope: (1, H, W) or (B, 1, H, W) tilt
    """
    if normal.dim() == 3:
        nx, ny = normal[0:1], normal[1:2]
    else:
        nx, ny = normal[:, 0:1], normal[:, 1:2]
    
    slope = torch.sqrt(nx**2 + ny**2 + 1e-8)
    return slope


# =============================================================================
# Normal -> Curvature (surface curvature)
# =============================================================================
def compute_curvature_from_normal(normal: torch.Tensor) -> torch.Tensor:
    """
    Compute the surface curvature from the normal (spatial rate of change of the normal)

    curvature ≈ |∂n/∂x| + |∂n/∂y|

    Physical meaning: high curvature marks edges and corners

    Args:
        normal: (3, H, W) or (B, 3, H, W) normal map

    Returns:
        curvature: (1, H, W) or (B, 1, H, W) curvature
    """
    squeeze_batch = False
    if normal.dim() == 3:
        normal = normal.unsqueeze(0)
        squeeze_batch = True
    
    device = normal.device
    dtype = normal.dtype
    
    # Sobel operator for the spatial gradient of the normal
    sobel_x = torch.tensor(
        [[[[-1, 0, 1],
           [-2, 0, 2],
           [-1, 0, 1]]]], dtype=dtype, device=device
    ) / 8.0
    
    sobel_y = torch.tensor(
        [[[[-1, -2, -1],
           [ 0,  0,  0],
           [ 1,  2,  1]]]], dtype=dtype, device=device
    ) / 8.0
    
    # Gradient of each normal component
    curvature_sum = torch.zeros(normal.shape[0], 1, normal.shape[2], normal.shape[3],
                                 dtype=dtype, device=device)
    
    for i in range(3):  # nx, ny, nz
        ni = normal[:, i:i+1]
        ni_padded = F.pad(ni, (1, 1, 1, 1), mode='replicate')
        
        grad_x = F.conv2d(ni_padded, sobel_x)
        grad_y = F.conv2d(ni_padded, sobel_y)
        
        # sqrt(x²+ε) instead of abs() keeps the gradient continuous
        curvature_sum = curvature_sum + torch.sqrt(grad_x ** 2 + 1e-8) + torch.sqrt(grad_y ** 2 + 1e-8)
    
    if squeeze_batch:
        curvature_sum = curvature_sum.squeeze(0)
    
    return curvature_sum
