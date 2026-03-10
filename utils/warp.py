import torch
import torch.nn.functional as F

def warp(img, flow):
    """
    img:  (B, C, H, W)
    flow: (B, 2, H, W)  in range [-1, 1]
    """
    B, C, H, W = img.shape

    # Create base grid
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, H, device=img.device),
        torch.linspace(-1, 1, W, device=img.device),
        indexing="ij"
    )

    grid = torch.stack((grid_x, grid_y), dim=2)  # (H,W,2)
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)

    # Add motion
    flow = flow.permute(0, 2, 3, 1)
    sampling_grid = grid + 1.5*flow

    # Warp
    return F.grid_sample(
        img,
        sampling_grid,
        align_corners=True,
        padding_mode="border"
    )
