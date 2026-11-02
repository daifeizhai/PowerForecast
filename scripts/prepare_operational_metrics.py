"""Incremental one-pass cache for the remaining AcmeTrace monitor fields."""
import argparse
from src.forecasting.extra_metrics import prepare_extra_metrics_arrow

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="E:/Data/AcmeTrace")
    parser.add_argument("--output", default="data/processed/operational_extra")
    args = parser.parse_args()
    print(prepare_extra_metrics_arrow(args.raw_root, args.output), flush=True)

if __name__ == "__main__": main()
