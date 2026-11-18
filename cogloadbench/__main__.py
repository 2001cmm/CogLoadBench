"""Allow ``python -m cogloadbench`` as well as ``python -m cogloadbench.run``."""

import sys

from .run import main

if __name__ == "__main__":
    sys.exit(main())
