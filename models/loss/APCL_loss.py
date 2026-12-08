import torch
import torch.nn as nn
import torch.nn.functional as F


class APCLLoss(nn.Module):
    """
    Atmospheric Physics Consistency Loss.

    This simplified variant only keeps transmission-scene consistency (TSC).
    The scene proxy comes from the downsampled input images: for each gradient
    direction we keep the stronger response between IR and VIS, then align the
    predicted transmission gradient with that proxy.
    """

    def __init__(self, w_tsc=1.0, eps=1e-6):
        super().__init__()
        self.w_tsc = w_tsc
        self.eps = eps

    def _gradient_pair(self, x):
        gx = x[..., :, 1:] - x[..., :, :-1]
        gy = x[..., 1:, :] - x[..., :-1, :]
        return gx[..., :-1, :], gy[..., :, :-1]

    def _tsc_loss(self, t_ir, img_ir, img_vis):
        target_size = t_ir.shape[2:]
        img_ir = F.interpolate(img_ir.detach(), size=target_size, mode="bilinear", align_corners=False)
        img_vis = F.interpolate(img_vis.detach(), size=target_size, mode="bilinear", align_corners=False)

        t_gx, t_gy = self._gradient_pair(t_ir)
        ir_gx, ir_gy = self._gradient_pair(img_ir)
        vis_gx, vis_gy = self._gradient_pair(img_vis)

        scene_gx = torch.where(ir_gx.abs() >= vis_gx.abs(), ir_gx, vis_gx)
        scene_gy = torch.where(ir_gy.abs() >= vis_gy.abs(), ir_gy, vis_gy)

        g_t = torch.cat([t_gx, t_gy], dim=1)
        g_s = torch.cat([scene_gx, scene_gy], dim=1)

        dot = (g_t * g_s).sum(dim=1, keepdim=True)
        norm_t = g_t.norm(dim=1, keepdim=True) + self.eps
        norm_s = g_s.norm(dim=1, keepdim=True) + self.eps
        cos_sim = dot / (norm_t * norm_s)

        weight = g_s.norm(dim=1, keepdim=True).detach()
        weight = weight / (weight.mean() + self.eps)
        return 1.0 - (weight * cos_sim).sum() / (weight.sum() + self.eps)

    def forward(self, pack, img_ir, img_vis, levels=(2, 3)):
        device = img_ir.device
        atm_dict = pack.get("atm", {})
        if not isinstance(atm_dict, dict):
            return torch.tensor(0.0, device=device), {"tsc": 0.0}

        L_tsc = torch.tensor(0.0, device=device)
        for lvl in levels:
            atm_pack = atm_dict.get(lvl)
            if atm_pack is None:
                continue
            L_tsc = L_tsc + self._tsc_loss(atm_pack["aux"]["t_ir"], img_ir, img_vis)

        L_total = self.w_tsc * L_tsc
        return L_total, {"tsc": L_tsc.item()}
