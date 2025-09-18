# apps/static_steady/geo_match_multi_target/plot_results.py
import os, json, numpy as np
import matplotlib.pyplot as plt

from sim.viz import plot_loss_curves, show_spring_stiffness_safe, show_deformation_with_forces

def _load(path):
    # 支援 .npy 或 .json/.txt（save_artifacts 實際輸出名請依你的專案調整）
    if path is None: return None
    if path.endswith(".npy"):
        return np.load(path)
    if path.endswith(".json"):
        with open(path, "r") as f: return json.load(f)
    if os.path.exists(path):
        try: return np.load(path, allow_pickle=True)
        except: pass
    return None

def main(outdir):
    # 讀 summary.json
    summary_path = os.path.join(outdir, "summary.json")
    with open(summary_path, "r") as f:
        summary = json.load(f)

    # 1) 全部 case 的 loss 曲線
    for case in summary["case_results"]:
        paths = case.get("paths", {})
        loss_hist_path = paths.get("loss_history")
        hist = _load(loss_hist_path)
        if hist is not None:
            # 接受 list / np.ndarray / dict[str->array]
            if isinstance(hist, (list, tuple, np.ndarray)):
                hist = {"total": np.asarray(hist, dtype=float)}
            plot_loss_curves(hist, title=f"Training Loss (case {case['case_idx']})")

    # 2) 畫彈簧剛度分佈（共用一份，取第一個 case 的 nodes/triangles 與 shared_params.spring_k）
    shared = summary["shared_params"]
    spring_k = np.array(shared["spring_k"])
    # spring_pairs 建議在 artifacts 也存一份；若沒有，可從 triangles 推回（與 main_before_share_k 的做法一致）
    # 這裡示範從第一個 case 載入 nodes/triangles/positions_final
    first = summary["case_results"][0]["paths"]
    nodes = _load(first["nodes"])
    triangles = _load(first["triangles"])
    pos_final = _load(first["positions_final"])

    # 需要 spring_pairs：若 save_artifacts 有輸出就讀；否則自己從 triangles 組（略）
    spring_pairs = _load(first.get("spring_pairs"))
    if spring_pairs is None:
        # 從 triangles 建立唯一邊
        edges = {tuple(sorted((int(a), int(b))))
                 for tri in triangles for a, b in zip(tri, np.roll(tri, -1))}
        spring_pairs = np.array(sorted(list(edges)), dtype=np.int64)

    import torch
    show_spring_stiffness_safe(
        positions_final_np=pos_final,
        spring_pairs_torch=torch.as_tensor(spring_pairs, dtype=torch.long),
        spring_k_torch=torch.as_tensor(spring_k, dtype=torch.float32)
    )

    # 3) 逐 case 幾何/外力比較（2 x N 子圖）
    n = len(summary["case_results"])
    fig, axes = plt.subplots(2, n, figsize=(8*n, 12))
    if n == 1: axes = axes.reshape(2,1)

    for col, case in enumerate(summary["case_results"]):
        paths = case["paths"]
        nodes = _load(paths["nodes"])
        triangles = _load(paths["triangles"])
        pos_final = _load(paths["positions_final"])
        target = _load(paths.get("target_positions"))
        deform_mask = _load(paths.get("deform_mask"))
        extF = _load(paths.get("external_force"))
        load_nodes = _load(paths.get("load_nodes"))

        # 上排幾何（原始/變形/target）
        ax_geo = axes[0, col]
        ax_geo.triplot(nodes[:,0], nodes[:,1], triangles, color='gray', alpha=0.3, label='Original')
        ax_geo.triplot(pos_final[:,0], pos_final[:,1], triangles, color='red', alpha=0.5, label='Deformed')
        if target is not None and deform_mask is not None:
            tv = target[deform_mask.astype(bool)]
            ax_geo.scatter(tv[:,0], tv[:,1], c='blue', marker='x', s=50, label='Target')
        ax_geo.axis('equal'); ax_geo.grid(True)
        ax_geo.set_title(f"Case {case['case_idx']}: Geometry")
        ax_geo.legend()

        # 下排外力
        ax_force = axes[1, col]
        ax_force.triplot(pos_final[:,0], pos_final[:,1], triangles, color='lightgray', alpha=0.3)
        if load_nodes is not None and extF is not None:
            vec = extF[load_nodes] if extF.shape[0] == nodes.shape[0] else extF
            if len(vec) == len(load_nodes):
                m = np.max(np.linalg.norm(vec, axis=1))
                s = 0.1/m if m>0 else 1.0
                ax_force.quiver(pos_final[load_nodes,0], pos_final[load_nodes,1],
                                vec[:,0]*s, vec[:,1]*s,
                                scale=1.0, scale_units='xy', angles='xy', width=0.005, color='green')
        ax_force.set_title(f"Case {case['case_idx']}: Forces")

    plt.suptitle("Multi-Force Target Optimization Results", fontsize=16, y=1.02)
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    outdir = "runs/20250917-233927-steady"   # 直接填寫 summary.json 所在的資料夾
    main(outdir)
