import yaml
from typing import Union, Tuple, List, Dict, Any
from pathlib import Path
from dataclasses import dataclass

@dataclass
class ForceCase:
    force_config: Dict[str, Any]
def _load_configs(config_path: Union[str, Path]) -> Tuple[Path, List[ForceCase]]:
    """
    Given a directory (containing geometry.yaml and targets/*.yaml) or a YAML file,
    return (geometry_yaml_path, list_of_force_cases).

    If config_path is a directory, it will look for:
    1. A _config.yaml file that specifies which targets to use
    2. If no _config.yaml, uses all YAML files in the targets directory
    """
    p = Path(config_path)

    if p.is_dir():
        config_dir = p
        geometry_yaml = config_dir / "geometry.yaml"
        targets_dir = config_dir / "targets"

        # Check if there's a _config.yaml that specifies which targets to use
        config_file = config_dir / "_config.yaml"
        if config_file.exists():
            with open(config_file, "r") as f:
                config = yaml.safe_load(f) or {}
                target_names = config.get("targets", ["default"])
                if isinstance(target_names, str):
                    target_names = [target_names]
        else:
            # If no _config.yaml, use all YAML files in targets directory
            target_names = [f.stem for f in targets_dir.glob("*.yaml") if f.name != "_config.yaml"]
            if not target_names:
                target_names = ["default"]

        # Load all specified target configs
        force_cases = []
        for target_name in target_names:
            # Convert target_name to string to handle both int and str inputs
            target_name = str(target_name)
            # If target_name is a full path, use it directly
            if Path(target_name).is_absolute() and Path(target_name).exists():
                target_yaml = Path(target_name)
            # If it's a relative path in the targets directory
            elif (targets_dir / f"{target_name}.yaml").exists():
                target_yaml = targets_dir / f"{target_name}.yaml"
            elif (targets_dir / target_name).exists():
                target_yaml = targets_dir / target_name
            else:
                print(f"Warning: Target YAML not found: {target_name}")
                continue

            print(f"\n=== Loading target YAML: {target_yaml} ===")
            with open(target_yaml, "r") as f:
                cfg = yaml.safe_load(f) or {}

                # Create a ForceCase for each force configuration
                force_configs = cfg.get('forces', [])
                if not isinstance(force_configs, list):
                    force_configs = [force_configs] if force_configs else []

                if not force_configs:
                    print("  - No force configurations found, creating default case")
                    force_cases.append(ForceCase(force_config={}))
                else:
                    for i, force_cfg in enumerate(force_configs):
                        print(
                            f"  - Creating ForceCase {i + 1} with {len(force_cfg) if force_cfg else 0} force parameters")
                        # Create a copy of the config for this force case
                        case_cfg = cfg.copy()
                        case_cfg['forces'] = [force_cfg] if force_cfg else []
                        force_cases.append(ForceCase(force_config=case_cfg))

        if not force_cases:
            print("Warning: No valid force configurations found, using empty case")
            force_cases = [ForceCase(force_config={})]

    else:
        # If it's a file, use its parent directory for geometry.yaml
        config_dir = p.parent
        geometry_yaml = config_dir / "geometry.yaml"

        # Load the single target config
        print(f"\n=== Loading target YAML: {p} ===")
        with open(p, "r") as f:
            cfg = yaml.safe_load(f) or {}
            force_configs = cfg.get('forces', [])
            if not isinstance(force_configs, list):
                force_configs = [force_configs] if force_configs else []

            if not force_configs:
                print("No force configurations found, creating default case")
                force_cases = [ForceCase(force_config={})]
            else:
                force_cases = []
                for i, force_cfg in enumerate(force_configs):
                    print(f"Creating ForceCase {i + 1} with {len(force_cfg) if force_cfg else 0} force parameters")
                    # Create a copy of the config for this force case
                    case_cfg = cfg.copy()
                    case_cfg['forces'] = [force_cfg] if force_cfg else []
                    force_cases.append(ForceCase(force_config=case_cfg))

    print(f"\n=== Loaded {len(force_cases)} force case(s) ===")
    for i, case in enumerate(force_cases):
        force_cfg = case.force_config.get('forces', [{}])[0] if case.force_config.get('forces') else {}
        direction = force_cfg.get('direction', 'None')
        magnitude = force_cfg.get('magnitude', 'None')
        print(f"  Case {i + 1}: direction={direction}, magnitude={magnitude}")

    return geometry_yaml, force_cases