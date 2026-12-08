import torch
import torch.nn as nn
import torch.nn.functional as F
from .loss_ssim import ssim


def tv_loss(x):
    """Total variation loss for spatial smoothness."""
    return (x[..., :, 1:] - x[..., :, :-1]).abs().mean() + \
           (x[..., 1:, :] - x[..., :-1, :]).abs().mean()


class L_SSIM(nn.Module):
    def __init__(self):
        super(L_SSIM, self).__init__()
        self.sobelconv = Sobelxy()

    def forward(self, image_A, image_B, image_fused):
        gradient_A = self.sobelconv(image_A)
        gradient_B = self.sobelconv(image_B)
        weight_A = torch.mean(gradient_A) / (torch.mean(gradient_A) + torch.mean(gradient_B))
        weight_B = torch.mean(gradient_B) / (torch.mean(gradient_A) + torch.mean(gradient_B))
        Loss_SSIM = weight_A * ssim(image_A, image_fused) + weight_B * ssim(image_B, image_fused)
        return Loss_SSIM


class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        kernely = [[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.register_buffer('weightx', kernelx)
        self.register_buffer('weighty', kernely)

    def forward(self, x):
        sobelx = F.conv2d(x, self.weightx, padding=1)
        sobely = F.conv2d(x, self.weighty, padding=1)
        return torch.abs(sobelx) + torch.abs(sobely)


def _make_scharr_kernels(device, dtype):
    """Create Scharr gradient kernels for 4-directional edge detection."""
    kx = torch.tensor([[ 3., 0., -3.],
                       [10., 0.,-10.],
                       [ 3., 0., -3.]], device=device, dtype=dtype) / 16.0
    ky = torch.tensor([[ 3.,10.,  3.],
                       [ 0., 0.,  0.],
                       [-3.,-10.,-3.]], device=device, dtype=dtype) / 16.0
    return kx, ky


class L_Directional(nn.Module):
    """4-directional Scharr gradient loss (0/45/90/135 degrees).

    Enforces that the fused image retains the strongest structural
    energy from either modality at every orientation.
    """
    def __init__(self, eps=1e-6, use_mean=True):
        super().__init__()
        self.eps = eps
        self.use_mean = use_mean

    def forward(self, ir, vis, fused):
        if ir.shape[1] != 1:
            ir_g = ir.mean(dim=1, keepdim=True)
            vis_g = vis.mean(dim=1, keepdim=True)
            fu_g = fused.mean(dim=1, keepdim=True)
        else:
            ir_g, vis_g, fu_g = ir, vis, fused

        kx, ky = _make_scharr_kernels(ir_g.device, ir_g.dtype)
        kx = kx.unsqueeze(0).unsqueeze(0)
        ky = ky.unsqueeze(0).unsqueeze(0)

        ir_dx = F.conv2d(ir_g, kx, padding=1)
        ir_dy = F.conv2d(ir_g, ky, padding=1)
        vis_dx = F.conv2d(vis_g, kx, padding=1)
        vis_dy = F.conv2d(vis_g, ky, padding=1)
        fu_dx = F.conv2d(fu_g, kx, padding=1)
        fu_dy = F.conv2d(fu_g, ky, padding=1)

        inv_s2 = 0.70710678  # 1/sqrt(2)

        def dir_energy(dx, dy):
            e0   = torch.abs(dx)                              # 0 deg
            e90  = torch.abs(dy)                              # 90 deg
            e45  = torch.abs((dx + dy) * inv_s2)              # 45 deg
            e135 = torch.abs((-dx + dy) * inv_s2)             # 135 deg
            return e0, e45, e90, e135

        ir_e = dir_energy(ir_dx, ir_dy)
        vis_e = dir_energy(vis_dx, vis_dy)
        fu_e = dir_energy(fu_dx, fu_dy)

        loss = 0.0
        for i in range(4):
            target = torch.maximum(ir_e[i], vis_e[i])
            loss_i = torch.abs(fu_e[i] - target)
            loss = loss + (loss_i.mean() if self.use_mean else loss_i.sum())

        return loss / 4.0


class L_Intensity(nn.Module):
    def __init__(self):
        super(L_Intensity, self).__init__()

    def forward(self, image_A, image_B, image_fused):
        intensity_joint = torch.max(image_A, image_B)
        Loss_intensity = F.l1_loss(image_fused, intensity_joint)
        return Loss_intensity


class fusion_loss_vif(nn.Module):
    def __init__(self):
        super(fusion_loss_vif, self).__init__()
        self.L_Grad = L_Directional()
        self.L_Inten = L_Intensity()
        self.L_SSIM = L_SSIM()

    def forward(self, image_A, image_B, image_fused):
        loss_l1 = self.L_Inten(image_A, image_B, image_fused)
        loss_gradient = self.L_Grad(image_A, image_B, image_fused)
        loss_SSIM = 1 - self.L_SSIM(image_A, image_B, image_fused)
        return loss_gradient, loss_l1, loss_SSIM
