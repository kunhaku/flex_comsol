
for case_idx, case in enumerate(force_cases):
    print(f"\n=== Processing Force Case {case_idx + 1}/{len(force_cases)} ===")

    # Apply forces from YAML
    load_nodes, load_vectors_dict, any_trainable = _force_from_target_yaml(
        nodes, case.force_config, edge_to_mesh_chain
    )

    # Convert load_vectors_dict to a numpy array
    load_vectors_array = np.zeros((len(load_nodes), 2), dtype=np.float32)
    if load_vectors_dict:
        for i, node_idx in enumerate(load_nodes):
            if node_idx in load_vectors_dict:
                load_vectors_array[i] = load_vectors_dict[node_idx]

    # Store results in the case
    case.load_nodes = np.array(load_nodes, dtype=np.int32) if load_nodes is not None else np.zeros(0, dtype=np.int32)
    case.load_vectors = load_vectors_array

    print(f"\n=== Force Application (Case {case_idx + 1}) ===")
    print(f"Number of load nodes: {len(case.load_nodes) if case.load_nodes is not None else 0}")
    if case.load_nodes is not None and len(case.load_nodes) > 0:
        print(f"Load node indices: {case.load_nodes.tolist()}")
        print(f"Load vectors: {case.load_vectors.tolist()}")
    else:
        print("WARNING: No load nodes found for this case! Check if the edge exists in the mesh.")

    # 讓每個案例都立即畫出 force-target 的可視化
    try:
        assign_and_visualize_forces(
            nodes,
            load_nodes,
            load_vectors_dict,
            show_plot=True
        )
    except Exception as e:
        print(f"Warning: Could not visualize force for case {i}: {str(e)}")
# === 在处理完 force_cases（已得到 case.load_nodes / case.load_vectors_dict）之后，先为每个案例准备目标与外力 ===
prepared_cases = []
for case_idx, case in enumerate(force_cases):
    # 目标位形（该案例自己的 target_vertices）
    target_positions_case_np, deform_mask_np_case = _build_deform_targets_from_chain(
        nodes=nodes,
        target_vertices=case.target_vertices,
        deform_edge_map=deform_edge_map,
    )
    # deform_mask：如几何一致可公用，如果每案 deform 规则一样，可直接沿用 deform_mask_np
    deform_mask_np_case = deform_mask_np_case  # 或者使用 deform_mask_np

    # 外力场（使用该案例的 load_nodes / load_vectors_dict）
    ext_np_case, _ = assign_and_visualize_forces(
        nodes, list(case.load_nodes), {int(n): case.load_vectors[i] for i, n in enumerate(case.load_nodes)},
        show_plot=False
    )

    prepared_cases.append({
        "case_idx": case_idx,
        "load_nodes": list(case.load_nodes),
        "external_force_np": ext_np_case,
        "target_positions_np": target_positions_case_np,
        "deform_mask_np": deform_mask_np_case,
        # 可选 focus
        "focus_index": None,
        "focus_target_np": None,
    })