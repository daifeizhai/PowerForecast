"""Stream all Seren monitor families into richer reusable forecasting inputs."""
import argparse
from src.utils import load_config
from src.forecasting.rich_data import prepare_rich

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/power_engineering.yaml")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args(); prepare_rich(load_config(a.config), workers=a.workers)
