"""Module entry point: enables `python -m korusuke`."""

import sys

from korusuke.app import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
