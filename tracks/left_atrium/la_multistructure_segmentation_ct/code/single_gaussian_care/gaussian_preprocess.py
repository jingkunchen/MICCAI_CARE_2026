import json
import torch
import numpy as np
import nibabel as nib
import torch.nn as nn
from typing import Optional, List

#单高斯窗模块
class GaussianWindow(nn.Module):
    def __init__(self, init_mu: float = 0.0, init_sigma: float = 1.0):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(float(init_mu)))
        self.log_sigma = nn.Parameter(torch.tensor(np.log(max(init_sigma, 1e-3))))

    @property
    def sigma(self):
        return torch.exp(self.log_sigma) + 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回高斯响应权重：(B,1,D,H,W) 或 (B,D,H,W) -> 同形状权重图，值域(0,1]"""
        sigma = self.sigma
        return torch.exp(-((x - self.mu) ** 2) / (2 * sigma ** 2))

#多窗投影层（4类独立窗）
class MultiGaussianProjection(nn.Module):
    def __init__(self, num_classes: int = 4,
                 init_mus: Optional[List[float]] = None,
                 init_sigmas: Optional[List[float]] = None):
        super().__init__()
        assert len(init_mus) == num_classes == len(init_sigmas)
        self.windows = nn.ModuleList([
            GaussianWindow(init_mus[i], init_sigmas[i])
            for i in range(num_classes)
        ])
        self.num_classes = num_classes
    def get_weights(self, x: torch.Tensor) -> torch.Tensor:
        """获取所有窗的权重图(未乘以CT):(B, C, D, H, W)，值域(0,1]"""
        if x.dim() == 4:
            x = x.unsqueeze(0)          # (1,D,H,W) -> (1,1,D,H,W)
        elif x.dim() == 3:
            x = x.unsqueeze(0).unsqueeze(0)
        weight_list = []
        for window in self.windows:
            w = window(x)               # (B,1,D,H,W)
            weight_list.append(w.squeeze(1))  # (B,D,H,W)
        return torch.stack(weight_list, dim=1)   # (B,C,D,H,W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        训练时直接返回权重图（便于 DataParallel 并行，且直接用于 Dice Loss）
        输出: (B, C, D, H, W)
        """
        return self.get_weights(x)

    def weighted_ct(self, x: torch.Tensor) -> torch.Tensor:
        """推理时使用：生成加权CT图像 = 权重图 × 原始CT，输出 (B, C, D, H, W)"""
        weights = self.get_weights(x)       # (B, C, D, H, W)
        # 确保原始x形状为 (B,1,D,H,W) 用于广播相乘
        if x.dim() == 3:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.dim() == 4:
            x = x.unsqueeze(0)
        return weights * x

    def get_params(self):
        mus = [w.mu.item() for w in self.windows]
        sigmas = [w.sigma.item() for w in self.windows]
        return mus, sigmas

def load_params_and_create_model(params_path: str, device='cpu'):
    """从 JSON 加载参数并构建模型"""
    with open(params_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    mus = data['mu']
    sigmas = data['sigma']
    num_classes = data['num_classes']

    model = MultiGaussianProjection(
        num_classes=num_classes,
        init_mus=mus,
        init_sigmas=sigmas
    )
    model.to(device)
    model.eval()
    return model


def generate_weighted_cts(ct_path: str, model: MultiGaussianProjection,
                          out_dir:str='./', device='cpu', idx_file:int = 1, channel_used:int = 1):
    """
    读取一个 CT 文件，生成加权图像并保存为 .nii.gz
    """
    nii = nib.load(ct_path)
    ct_data = nii.get_fdata(dtype=np.float32)  # (W,H,D)

    # 转为 tensor
    ct_tensor = torch.from_numpy(ct_data).float().to(device)  # (W,H,D)

    with torch.no_grad():
        # 加权图像：(num_classes, D, H, W)
        weighted = model.weighted_ct(ct_tensor).squeeze(0).cpu().numpy()

    # 保存每个类别的加权图
    for c in range(weighted.shape[0]):
        out_nii = nib.Nifti1Image(weighted[c], affine=nii.affine, header=nii.header)
        new_name = f"{out_dir}/{'CT_LA_'}{idx_file:03d}{'_'}{(c+channel_used):04d}{'.nii.gz'}"
        nib.save(out_nii, new_name)
