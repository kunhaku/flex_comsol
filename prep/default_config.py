# sim/config.py
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict, Any
import yaml
import os
import time


@dataclass
class Config:
    # ===== Optimizer / Solver =====
    lr: float = 0.01
    num_steps: int = 500
    tolerance_grad: float = 1e-20
    line_search_fn: str = "strong_wolfe"

    # ===== Loss Weights =====
    # (main.py / train_lbfgs 會讀取這些，補齊預設避免 AttributeError)
    lambda_smooth: float = 0.05
    lambda_aux: float = 0.20
    lambda_focus: float = 100.0
    lambda_force: float = 0.04
    sigma: float = 0.0              # ← 新增：某些閉包/正則化會讀取
    lambda_nonzero: float = 0.10
    lambda_variance: float = 0.10

    # ===== Feature Switches =====
    use_nonlinear_spring: int = 0
    use_bending_energy: int = 0
    use_aux_loss: int = 0
    use_focus_loss: int = 1
    train_external_force: int = 0
    visualize: bool = True

    # ===== Training schedule (alternating) =====
    alt_use: int = 1  # 1=啟用交替訓練，0=關閉（沿用舊版單次 train_lbfgs）
    alt_warmup_x_steps: int = 30  # 先暖身只學 x 的步數（讓受力/幾何就位）
    alt_cycles: int = 3  # 交替回合數（每回合 = k_phase + x_phase）
    alt_k_steps: int = 300  # 每回合學 k 的步數
    alt_x_steps: int = 20  # 每回合學 x 的步數

    # 學 k 的 phase 要不要關閉幾何對齊（建議 1）
    alt_disable_deform_in_k_phase: int = 1

    # 兩個 phase 的學習率（不填就用 lr）
    alt_lr_x: float = 0.0  # 0 表示沿用 lr
    alt_lr_k: float = 0.0  # 0 表示沿用 lr
    k_grad_scale: float = 1e6  # 梯度縮放係數，用於放大/縮小 spring_k 和 k2 的梯度

    # ===== External Force (bounds / defaults) =====
    #（main.py 主要使用 force_min/force_max，其餘作為保留參數）
    force_min: float = -0.1
    force_max: float = 0.1
    load_x_max: float = 1e-3
    load_y_min: float = 0.015
    load_y_max: float = 0.085
    load_force_magnitude: float = 0.01
    load_force_direction: List[float] = field(default_factory=lambda: [1.0, 0.0])

    # ===== Mesh (used by build_mesh) =====
    mesh_type: str = "polygon"              # "polygon" | "delaunay"
    polygon_hex_spacing: float = 0.012
    delaunay_hex_spacing: float = 0.007
    triangle_boundary_layers: float = 0.04  # 你的專案中有時當厚度、有時當層數；保留 float
    inset_distance: float = 0.005
    edge_divisions: List[int] = field(default_factory=list)  # 由 YAML 對齊時會覆蓋

    # ===== Constitutive parameters & clamps =====
    init_spring_k: float = 20.0
    init_k2: float = 0.1
    min_spring_k: float = 5.0
    max_spring_k: float = 50.0
    min_k2: float = 0.1
    max_k2: float = 2.0
    l0_clamp_min: float = 0.5
    l0_clamp_max: float = 2.0

    # ===== Debug / Logging =====
    debug_log: bool = True
    debug_every: int = 5
    seed: Optional[int] = None

    # ===== IO =====
    out_root: str = "runs"
    run_name: Optional[str] = None

    # ===== Helpers =====
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_yaml(path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        # 允許 YAML 未列出所有鍵，使用 dataclass 預設
        return Config(**data)

    def dump_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, allow_unicode=True, sort_keys=False)

    def make_run_dir(self) -> str:
        """建立輸出資料夾名稱（時間戳＋可選 run_name）。"""
        ts = time.strftime("%Y%m%d-%H%M%S")
        slug = self.run_name or "steady"
        outdir = os.path.join(self.out_root, f"{ts}-{slug}")
        os.makedirs(outdir, exist_ok=True)
        return outdir
