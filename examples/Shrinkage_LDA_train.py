"""Legacy training entry for LSQR-LDA; retains the Shrinkage-LDA model ID."""
from train_model import main

if __name__ == "__main__":
    raise SystemExit(main(default_model='Shrinkage-LDA'))
