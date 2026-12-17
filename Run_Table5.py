"""Table 5 | Frequency-layer comparison: Low, 1HF, 2HF and 3HF.
Use --include-backbones for the complete architectural comparison.
默认运行四组频层对照，完整主干表需显式启用。
"""

if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    import argparse

    from Train_main import main

    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--include-backbones", action="store_true")
    flags, remaining = options.parse_known_args()
    main(remaining, preset="backbones" if flags.include_backbones else "main", description=__doc__)
