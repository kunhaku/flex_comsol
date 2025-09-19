# sim/forces.py
from __future__ import annotations
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch

# ========== 選點與建力向量 ==========

def select_load_nodes(
    nodes: np.ndarray, *, x_max: float = 1e-3, y_min: float = 0.015, y_max: float = 0.085
) -> List[int]:
    """照你現在的矩形條件挑 load nodes。"""
    return [i for i, pos in enumerate(nodes) if pos[0] < x_max and y_min < pos[1] < y_max]

def build_load_vectors(
    load_nodes: List[int], magnitude: float, direction: np.ndarray
) -> Dict[int, np.ndarray]:
    """每個 load node 給相同大小/方向的力向量。"""
    return {i: magnitude * direction for i in load_nodes}

def make_external_force_np(
    nodes: np.ndarray, load_nodes: List[int], load_vectors: Dict[int, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """沿用你的工具 assign_and_visualize_forces → 回 external_force_np, force_mask_np。"""
    from output.force_assign import assign_and_visualize_forces
    external_force_np, force_mask_np = assign_and_visualize_forces(nodes, load_nodes, load_vectors)
    return external_force_np, force_mask_np

# ========== Tensor 初始化（可訓練 / 固定） ==========

def init_force_tensors(
    external_force_np: np.ndarray,
    load_nodes: List[int],
    device: torch.device,
    train_external_force: bool,
) -> Tuple[torch.Tensor, Optional[torch.nn.Parameter]]:
    """
    若訓練外力：回傳 (external_force_zeros_like, trainable_force Parameter)
    否則：回傳 (external_force_tensor, None)
    """
    if train_external_force:
        trainable_force = torch.nn.Parameter(
            torch.tensor([external_force_np[i] for i in load_nodes], dtype=torch.float32, device=device)
        )
        external_force = torch.zeros_like(torch.tensor(external_force_np, dtype=torch.float32, device=device))
    else:
        trainable_force = None
        external_force = torch.tensor(external_force_np, dtype=torch.float32, device=device)
    return external_force, trainable_force

def prepare_initial_load_forces(
    external_force_np: np.ndarray, load_nodes: List[int], device: torch.device
) -> torch.Tensor:
    """給 loss 正則用的初值向量（只取 load_nodes）。"""
    if not load_nodes:
        return torch.empty((0, 2), dtype=torch.float32, device=device)
    # Use NumPy array indexing for better performance
    return torch.as_tensor(external_force_np[load_nodes], dtype=torch.float32, device=device)

# ========== Force 損失（正則與分佈獎勵） ==========

def compute_force_losses(
    trainable_force: Optional[torch.Tensor],
    initial_load_forces: Optional[torch.Tensor],
    lambda_force: float,
    *,
    sigma: float = 0.05,
    lambda_nonzero: float = 0.1,
    lambda_variance: float = 0.1,
    enabled: bool = True,
):
    """
    回傳 dict：
      force:             L2 正則 (||F - F0||)
      zero_penalty:      抑制趨近 0 的懲罰（鼓勵非零）
      variance_reward:   分佈擴散獎勵（tanh 形式）
      lambda_nonzero / lambda_variance: 權重（方便外層直接相乘）
    """
    if not enabled or trainable_force is None:
        dev = (initial_load_forces.device if isinstance(initial_load_forces, torch.Tensor)
               else (trainable_force.device if isinstance(trainable_force, torch.Tensor) else "cpu"))
        zero = torch.tensor(0.0, device=dev)
        return dict(force=zero, zero_penalty=zero, variance_reward=zero,
                    lambda_nonzero=0.0, lambda_variance=0.0)

    loss_force = lambda_force * torch.norm(trainable_force - initial_load_forces)
    loss_zero_penalty = torch.mean(torch.exp(-trainable_force**2 / sigma))
    mean_force = torch.mean(trainable_force, dim=0)
    variance = torch.mean((trainable_force - mean_force) ** 2)
    loss_variance_reward = -torch.tanh(variance * 10)
    return dict(
        force=loss_force,
        zero_penalty=loss_zero_penalty,
        variance_reward=loss_variance_reward,
        lambda_nonzero=lambda_nonzero,
        lambda_variance=lambda_variance,
    )

# ========== 訓練後寫回 / 視覺化 ==========

def finalize_trainable_force(
    external_force: torch.Tensor,
    trainable_force: torch.Tensor,
    load_nodes: List[int],
    device: torch.device,
    *,
    force_min: float,
    force_max: float,
    zero_y: bool = True,
):
    """Clamp / 清零 y 分量 / 寫回 external_force 的對應索引。"""
    with torch.no_grad():
        trainable_force.clamp_(force_min, force_max)
        if zero_y:
            trainable_force[:, 1] = 0.0
        idx_tensor = torch.tensor(load_nodes, dtype=torch.int64, device=device)
        external_force.index_copy_(0, idx_tensor, trainable_force.detach())

def visualize_final_forces(
    nodes: np.ndarray,
    load_nodes: List[int],
    external_force_tensor: torch.Tensor,
    trained: bool,
):
    """搭配你的 assign_and_visualize_forces 畫最終外力分佈。"""
    from crt.force_assign import assign_and_visualize_forces
    if trained:
        final_load_vectors = {i: external_force_tensor[i].detach().cpu().numpy() for i in load_nodes}
    else:
        # 若沒訓練，external_force_tensor 可直接視為 numpy 來源
        final_load_vectors = {i: external_force_tensor[i] for i in load_nodes}
    assign_and_visualize_forces(nodes, load_nodes, final_load_vectors)
