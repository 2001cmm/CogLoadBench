"""Build EEGNet and run synthetic input without accessing a dataset."""

import argparse

from cogloadbench.api import create_model, load_config
import torch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.example.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    torch.manual_seed(int(config.training["seed"]))
    model = create_model("EEGNet", (14, 256), 2, config=config).eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 14, 256))
    print(f"EEGNet logits: {tuple(logits.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
