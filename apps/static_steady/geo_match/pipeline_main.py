# apps/static_steady/geo_match/main.py
from __future__ import annotations
import argparse
from apps.static_steady.geo_match.pipeline import run  # Changed to absolute import

from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent  # apps/static_steady/geo_match
    ap.add_argument("--geometry",
                    default=str(here / "geometry.yaml"),
                    metavar="PATH",
                    help="Path to geometry.yaml")
    ap.add_argument("--targets_dir",
                    default=str(here / "targets"),
                    metavar="DIR",
                    help="Directory with target YAMLs")
    ap.add_argument("--config",
                    default=str(here / "config.yaml"),
                    metavar="PATH",
                    help="Path to config.yaml")
    return ap.parse_args()


def main():
    args = parse_args()
    result = run(args)
    print("[DONE] final_loss =", result["final_loss"])

if __name__ == "__main__":
    main()
