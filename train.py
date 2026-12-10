"""Command-line entry point for CLoD-SR training."""

import argparse
from pathlib import Path

from clod.config import build_runtime_config, load_yaml
from utils.general_utils import safe_state


def parse_args():
    parser = argparse.ArgumentParser(description="Train CLoD-SR")
    parser.add_argument("--config", default="configs/clod_x4.yaml")
    parser.add_argument("--source", required=True, help="Scene directory")
    parser.add_argument("--pseudo", required=True, help="Offline pseudo-SR directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--resume", default=None, help="Training checkpoint")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a YAML field, e.g. hierarchy.sampling_exponent=1")
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument("--routing-gate-probability", type=float, metavar="P",
                         help="Route using the previous anchor's gate probability")
    routing.add_argument("--routing-fixed-threshold", type=float, metavar="GAMMA",
                         help="Route using a fixed frequency-level threshold")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    raw_config = load_yaml(str(config_path), args.set)
    if args.routing_gate_probability is not None:
        raw_config["hierarchy"]["routing"] = {
            "gate_probability": args.routing_gate_probability
        }
    elif args.routing_fixed_threshold is not None:
        raw_config["hierarchy"]["routing"] = {
            "fixed_threshold": args.routing_fixed_threshold
        }
    config = build_runtime_config(raw_config, args)
    safe_state(config.runtime.quiet)
    from clod.trainer import train
    train(config)


if __name__ == "__main__":
    main()
