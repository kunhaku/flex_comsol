# sim/losses.py
from __future__ import annotations
from typing import Optional, Callable, Dict
import torch
import torch.nn.functional as F

# 我們重用你在 sim/forces.py 裡的外力正則，避免重複邏輯
try:
    from .force import compute_force_losses
except Exception:
    # 若你尚未抽出 forces.py，也可暫時在此處放一個 no-op 版本
    def compute_force_losses(*args, **kwargs):
        device = kwargs.get("device", "cpu")
        z = torch.tensor(0.0, device=device if isinstance(device, torch.device) else "cpu")
        return dict(force=z, zero_penalty=z, variance_reward=z, lambda_nonzero=0.0, lambda_variance=0.0)

def _zero(device) -> torch.Tensor:
    return torch.tensor(0.0, device=device)

def loss_deform(positions: torch.Tensor,
                target_positions: torch.Tensor,
                deform_mask: torch.Tensor) -> torch.Tensor:
    if deform_mask is None or deform_mask.sum() == 0:
        return _zero(positions.device)
    return F.mse_loss(positions[deform_mask], target_positions[deform_mask])

def loss_smooth(positions: torch.Tensor,
                spring_pairs: torch.Tensor,
                rest_lengths_init: torch.Tensor) -> torch.Tensor:
    vec = positions[spring_pairs[:, 1]] - positions[spring_pairs[:, 0]]
    return ((vec.norm(dim=1) - rest_lengths_init.to(positions.device)) ** 2).mean()

def loss_aux(positions: torch.Tensor,
             aux_mask: Optional[torch.Tensor],
             aux_target: Optional[torch.Tensor]) -> torch.Tensor:
    if aux_mask is None or aux_target is None or (isinstance(aux_mask, torch.Tensor) and aux_mask.sum() == 0):
        return _zero(positions.device)
    return F.mse_loss(positions[aux_mask], aux_target)

def loss_focus(positions: torch.Tensor,
               focus_index: Optional[int],
               focus_target: Optional[torch.Tensor]) -> torch.Tensor:
    if focus_index is None or focus_target is None:
        return _zero(positions.device)
    return F.mse_loss(positions[focus_index], focus_target.to(positions.device))

def loss_bend(positions: torch.Tensor,
              triangles,
              bending_energy_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None) -> torch.Tensor:
    if bending_energy_fn is None or triangles is None:
        return _zero(positions.device)
    # triangles 可為 np.ndarray 或 torch.Tensor，交給使用端的 fn 處理
    return bending_energy_fn(positions, triangles)

def assemble_losses(
    positions: torch.Tensor,
    *,
    target_positions: torch.Tensor,
    deform_mask: torch.Tensor,
    spring_pairs: torch.Tensor,
    rest_lengths_init: torch.Tensor,
    # 可選的項目
    aux_mask: Optional[torch.Tensor] = None,
    aux_target: Optional[torch.Tensor] = None,
    use_aux_loss: bool = False,
    focus_index: Optional[int] = None,
    focus_target: Optional[torch.Tensor] = None,
    use_focus_loss: bool = False,
    triangles=None,
    use_bending_energy: bool = False,
    bending_energy_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    # 權重
    lambda_smooth: float = 0.0,
    lambda_aux: float = 0.0,
    lambda_focus: float = 0.0,
    # 外力（若要訓練外力才需要）
    trainable_force: Optional[torch.Tensor] = None,
    initial_load_forces: Optional[torch.Tensor] = None,
    lambda_force: float = 0.0,
    sigma: float = 0.05,
    lambda_nonzero: float = 0.0,
    lambda_variance: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """
    回傳一個 dict，包含 raw losses 與加權加總（不含 energy_phys）。
    keys:
      deform, smooth, aux, focus, bend, force, zero_penalty_w, variance_reward_w, total_extra
    """
    device = positions.device

    # 幾何/對齊相關
    L_deform = loss_deform(positions, target_positions, deform_mask)
    L_smooth = loss_smooth(positions, spring_pairs, rest_lengths_init)
    L_aux   = loss_aux(positions, aux_mask, aux_target) if use_aux_loss else _zero(device)
    L_focus = loss_focus(positions, focus_index, focus_target) if use_focus_loss else _zero(device)
    L_bend  = loss_bend(positions, triangles, bending_energy_fn) if use_bending_energy else _zero(device)

    # 外力正則與分佈項
    fl = compute_force_losses(
        trainable_force,
        initial_load_forces,
        lambda_force,
        sigma=sigma,
        lambda_nonzero=lambda_nonzero,
        lambda_variance=lambda_variance,
        enabled=(trainable_force is not None),
    )
    L_force = fl["force"]
    L_zero_w = fl["lambda_nonzero"] * fl["zero_penalty"]
    L_var_w  = fl["lambda_variance"] * fl["variance_reward"]

    total_extra = (
        L_deform
        + lambda_smooth * L_smooth
        + (lambda_aux * L_aux if use_aux_loss else _zero(device))
        + (lambda_focus * L_focus if use_focus_loss else _zero(device))
        + (L_bend if use_bending_energy else _zero(device))
        + L_force
        + L_zero_w
        + L_var_w
    )

    return dict(
        deform=L_deform,
        smooth=L_smooth,
        aux=L_aux,
        focus=L_focus,
        bend=L_bend,
        force=L_force,
        zero_penalty_w=L_zero_w,
        variance_reward_w=L_var_w,
        total_extra=total_extra,
    )
