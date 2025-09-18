# sim/io.py
from __future__ import annotations
from typing import Dict, Any, Optional
import os
import json
import numpy as np
import torch

def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def save_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def save_tensors_pt(outdir: str, state: Dict[str, torch.Tensor], filename: str = "trained_params.pt") -> str:
    path = os.path.join(outdir, filename)
    cpu_state = {k: v.detach().cpu() for k, v in state.items() if v is not None}
    torch.save(cpu_state, path)
    return path

def save_arrays_np(outdir: str, arrays: Dict[str, Any]) -> Dict[str, str]:
    paths = {}
    for name, arr in arrays.items():
        path = os.path.join(outdir, f"{name}.npy")
        np.save(path, _np(arr))
        paths[name] = path
    return paths

def save_loss_history(outdir: str, loss_hist: Dict[str, Any], filename: str = "loss_hist.json") -> str:
    """Save loss history to JSON, converting numpy arrays to lists if needed."""
    path = os.path.join(outdir, filename)
    
    # Convert numpy arrays to lists for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_for_json(x) for x in obj]
        elif isinstance(obj, (np.ndarray, np.generic)):
            return obj.tolist()
        elif torch.is_tensor(obj):
            return obj.detach().cpu().numpy().tolist()
        return obj
    
    serializable_hist = convert_for_json(loss_hist)
    save_json(path, serializable_hist)
    return path

def save_loss_history_npz(outdir: str, loss_hist: Dict[str, Any], filename: str = "loss_history.npz") -> str:
    """Save loss history as .npz with {name: 1D float array}."""
    path = os.path.join(outdir, filename)
    arrays = {}
    for k, v in (loss_hist or {}).items():
        a = _np(v)
        a = np.asarray(a, dtype=float).ravel()
        arrays[k] = a
    # 至少保證有 total 這條（防止空 dict）
    if "total" not in arrays and len(arrays) == 1:
        arrays = {"total": next(iter(arrays.values()))}
    np.savez(path, **arrays)
    return path

def save_arrays_npz(outdir: str, arrays: Dict[str, Any], filename: str = "results.npz") -> str:
    """Save multiple arrays into a single .npz file."""
    path = os.path.join(outdir, filename)
    np.savez(path, **{k: _np(v) for k, v in arrays.items()})
    return path

def save_artifacts(
    outdir: str,
    *,
    positions_final,         # (N,2)
    nodes, triangles,        # mesh
    target_positions,        # (N,2)
    deform_mask, fixed_mask, # (N,)
    external_force,          # (N,2)
    trained_params: Dict[str, torch.Tensor],
    loss_hist: Dict[str, Any],
) -> Dict[str, str]:
    """一次把常見成果都存好；回傳檔案路徑字典。"""
    paths = {}
    # 1) 參數與 loss
    paths["trained_params_pt"] = save_tensors_pt(outdir, trained_params, filename="trained_params.pt")
    
    # 統一：機器用 .npz + 人類可讀 .json
    paths["loss_history"] = save_loss_history_npz(outdir, loss_hist, filename="loss_history.npz")
    paths["loss_hist_json"] = save_loss_history(outdir, loss_hist, filename="loss_history.json")
    
    # 2) 幾何與結果
    paths.update(save_arrays_np(outdir, {
        "positions_final": positions_final,
        "nodes": nodes,
        "triangles": triangles,
        "target_positions": target_positions,
        "deform_mask": deform_mask,
        "fixed_mask": fixed_mask,
        "external_force": external_force,
    }))
    
    # 3) 可選：集中打包所有結果到單一 .npz
    paths["results_npz"] = save_arrays_npz(outdir, {
        "positions_final": positions_final,
        "nodes": nodes,
        "triangles": triangles,
        "target_positions": target_positions,
        "deform_mask": deform_mask,
        "fixed_mask": fixed_mask,
        "external_force": external_force,
    }, filename="results.npz")
    
    return paths

def load_trained_params(path: str) -> Dict[str, torch.Tensor]:
    """讀回 .pt 檔（全部轉成 CPU tensor）。"""
    state = torch.load(path, map_location="cpu")
    for k, v in list(state.items()):
        if not isinstance(v, torch.Tensor):
            state[k] = torch.as_tensor(v)
    return state
