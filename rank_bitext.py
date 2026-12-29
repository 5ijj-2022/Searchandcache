"""Offline scoring only. Never initializes GPTCache or the API client."""

import sys

from bitext_cache import main

if __name__ == "__main__":
    main(["--rank-only", *sys.argv[1:]])
