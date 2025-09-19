# sim/optim.py
from __future__ import annotations
from typing import Callable, Dict, Optional, Sequence, Any
import torch
from .losses import assemble_losses
from .force import finalize_trainable_force

@torch.no_grad()
def _mask_float(mask: torch.Tensor) -> torch.Tensor:
    return mask.unsqueeze(1).to(dtype=torch.float32)

def train_lbfgs(
    *,
    # 必傳：優化目標與參數
    params_to_optimize: Sequence[torch.nn.Parameter],
    param_positions: torch.nn.Parameter,   # 你的節點位置參數
    fixed_mask: torch.Tensor,
    x0: torch.Tensor,
    energy_phys_fn: Callable[[torch.Tensor], torch.Tensor],  # e.g. lambda pos: WarpEnergyFunction.apply(...)
    # 幾何/對應/平滑所需
    target_positions: torch.Tensor,
    deform_mask: torch.Tensor,
    spring_pairs: torch.Tensor,
    rest_lengths_init: torch.Tensor,
    # 可選：輔助/焦點/彎曲
    aux_mask: Optional[torch.Tensor] = None,
    aux_target_tensor: Optional[torch.Tensor] = None,
    use_aux_loss: bool = False,
    focus_index: Optional[int] = None,
    focus_target: Optional[torch.Tensor] = None,
    use_focus_loss: bool = False,
    triangles: Optional[Any] = None,
    use_bending_energy: bool = False,
    bending_energy_fn: Optional[Callable] = None,
    # 可選：訓練外力
    train_external_force: bool = False,
    trainable_force: Optional[torch.nn.Parameter] = None,
    initial_load_forces: Optional[torch.Tensor] = None,
    external_force: Optional[torch.Tensor] = None,
    load_nodes: Optional[Sequence[int]] = None,
    force_min: float = -0.1, force_max: float = 0.1,
    # 權重
    lambda_smooth: float = 0.0, lambda_aux: float = 0.0, lambda_focus: float = 0.0,
    lambda_force: float = 0.0, sigma: float = 0.05, lambda_nonzero: float = 0.0, lambda_variance: float = 0.0,
    # Optimizer 超參數
    lr: float = 1.0, max_iter: int = 500, tolerance_grad: float = 1e-7,
    line_search_fn: str = "strong_wolfe",
    # Debug
    debug_log: bool = True, debug_every: int = 5,
    # 供 debug 印出能量分解（可選）
    spring_k: Optional[torch.Tensor] = None,
    k2: Optional[torch.Tensor] = None,
    rest_lengths: Optional[torch.Tensor] = None,
    use_nonlinear_spring: int = 0,
    k_clamp: Optional[tuple] = None,       # (k_min, k_max)
    k2_clamp: Optional[tuple] = None,      # (k2_min, k2_max)
    k_grad_scale: float = 1.0,             # 梯度縮放係數，用於放大/縮小 spring_k 和 k2 的梯度
) -> Dict[str, Any]:
    """
    回傳：
      {
        "positions_final": torch.Tensor (N,2),
        "loss_hist": dict(list),
        "external_force": torch.Tensor 或 None,
      }
    """
    device = param_positions.device
    fixed_mask_float = _mask_float(fixed_mask)

    optimizer = torch.optim.LBFGS(
        list(params_to_optimize), lr=lr, max_iter=max_iter,
        tolerance_grad=tolerance_grad, line_search_fn=line_search_fn
    )

    # 記錄 Loss 的歷史（鍵名與你原檔一致）
    loss_hist = {
        'total': [], 'deform': [], 'smooth': [], 'aux': [],
        'focus': [], 'bend': [], 'force': [], 'zero_penalty': [], 'variance_reward': []
    }

    # 內部 closure：計算 energy + losses + backward
    def closure():
        optimizer.zero_grad()

        # 固定點維持 x0，其他來自 param_positions
        positions_combined = param_positions * (1 - fixed_mask_float) + x0 * fixed_mask_float

        # 物理能量（Warp + 外力）——使用呼叫者提供的函式
        energy_phys = energy_phys_fn(positions_combined)

        # 組裝其餘 loss
        losses = assemble_losses(
            positions_combined,
            target_positions=target_positions,
            deform_mask=deform_mask,
            spring_pairs=spring_pairs,
            rest_lengths_init=rest_lengths_init,
            aux_mask=aux_mask, aux_target=aux_target_tensor, use_aux_loss=use_aux_loss,
            focus_index=focus_index, focus_target=focus_target, use_focus_loss=use_focus_loss,
            triangles=triangles, use_bending_energy=use_bending_energy, bending_energy_fn=bending_energy_fn,
            lambda_smooth=lambda_smooth, lambda_aux=lambda_aux, lambda_focus=lambda_focus,
            trainable_force=trainable_force if train_external_force else None,
            initial_load_forces=initial_load_forces if train_external_force else None,
            lambda_force=lambda_force, sigma=sigma,
            lambda_nonzero=lambda_nonzero, lambda_variance=lambda_variance,
        )
        loss_total = energy_phys + losses["total_extra"]

        # Debug 印出（選擇性，對齊你原檔的資訊）
        if not hasattr(closure, "iter"):
            closure.iter = 0
        closure.iter += 1
        if debug_log and (closure.iter % debug_every == 0 or closure.iter <= 3):
            try:
                k1_eff = spring_k
                k2_eff = k2
                if k_clamp and k1_eff is not None:
                    k1_eff = torch.clamp(k1_eff, k_clamp[0], k_clamp[1])
                if k2_clamp and k2_eff is not None:
                    k2_eff = torch.clamp(k2_eff, k2_clamp[0], k2_clamp[1])

                # Espring/Eext 與位移統計（跟你原檔一致）
                vec_edges = positions_combined[spring_pairs[:, 1]] - positions_combined[spring_pairs[:, 0]]
                L_now = vec_edges.norm(dim=1)
                dL = L_now - rest_lengths.to(positions_combined.device) if rest_lengths is not None else L_now*0
                Espring = 0.5 * k1_eff * (dL ** 2) if k1_eff is not None else torch.zeros(1, device=device)
                if use_nonlinear_spring == 1 and (k2_eff is not None):
                    Espring = Espring + 0.5 * k2_eff * (dL ** 4)
                Espring_sum = Espring.sum().item()
                # Eext 採 -F·(x-x0)，需要 external_force 與 x0（已在呼叫者那邊算於 energy 內，這裡僅列印）
                Eext_sum = 0.0
                if external_force is not None:
                    Eext_node = -(external_force * (positions_combined - x0)).sum(dim=1)
                    Eext_sum = Eext_node.sum().item()

                disp_max = (positions_combined - x0).norm(dim=1).max().item()
                k_min = spring_k.min().item() if spring_k is not None else 0.0
                k_mean = spring_k.mean().item() if spring_k is not None else 0.0
                k_max = spring_k.max().item() if spring_k is not None else 0.0
                pct_k_min = (spring_k <= (k_clamp[0] + 1e-8)).float().mean().item() * 100.0 if (spring_k is not None and k_clamp) else 0.0
                pct_k_max = (spring_k >= (k_clamp[1] - 1e-8)).float().mean().item() * 100.0 if (spring_k is not None and k_clamp) else 0.0

                print(
                    f"[it {closure.iter:04d}] "
                    f"E_phys={energy_phys.item():.6e}  "
                    f"(E_spring={Espring_sum:.6e}, E_ext={Eext_sum:.6e})  "
                    f"L_deform={losses['deform'].item():.3e}  "
                    f"L_smooth={losses['smooth'].item():.3e}  "
                    f"L_bend={losses['bend'].item():.3e}  "
                    f"disp_max={disp_max:.3e}  "
                    f"k[min,mean,max]=[{k_min:.3f},{k_mean:.3f},{k_max:.3f}]  "
                    f"k@bounds[min%={pct_k_min:.1f}, max%={pct_k_max:.1f}]"
                )
            except Exception:
                pass

        # 紀錄
        loss_hist['total'].append(loss_total.item())
        loss_hist['deform'].append(losses['deform'].item())
        loss_hist['smooth'].append(losses['smooth'].item())
        loss_hist['aux'].append(losses['aux'].item() if use_aux_loss else 0.0)
        loss_hist['focus'].append(losses['focus'].item() if use_focus_loss else 0.0)
        loss_hist['bend'].append(losses['bend'].item() if use_bending_energy else 0.0)
        loss_hist['force'].append(losses['force'].item() if train_external_force else 0.0)
        loss_hist['zero_penalty'].append(losses['zero_penalty_w'].item() if train_external_force else 0.0)
        loss_hist['variance_reward'].append(losses['variance_reward_w'].item() if train_external_force else 0.0)

        loss_total.backward()

        # 放大/縮小 spring_k 與 k2 的梯度（僅當它們在 params_to_optimize 時會生效）
        if (spring_k is not None) and (spring_k.grad is not None) and (k_grad_scale != 1.0):
            spring_k.grad.mul_(k_grad_scale)
        if (k2 is not None) and (k2.grad is not None) and (k_grad_scale != 1.0):
            k2.grad.mul_(k_grad_scale)

        return loss_total

    # 執行 LBFGS
    optimizer.step(closure)

    # 若訓練外力，做最後 clamp 與寫回 external_force（把 y 分量清 0 與範圍限制）
    if train_external_force and (trainable_force is not None) and (external_force is not None) and (load_nodes is not None):
        finalize_trainable_force(
            external_force, trainable_force, list(load_nodes), param_positions.device,
            force_min=force_min, force_max=force_max, zero_y=True
        )

    # 最終位置（保持固定節點回到 x0）
    with torch.no_grad():
        positions_final = (param_positions * (1 - fixed_mask_float) + x0 * fixed_mask_float).detach()

    return dict(
        positions_final=positions_final,
        loss_hist=loss_hist,
        external_force=external_force
    )
