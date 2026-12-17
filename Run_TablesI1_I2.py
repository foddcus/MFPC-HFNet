"""Tables I1–I2 | Matched 1HF controls A–E with fold-specific H3 screening diagnostics.
五组投影与通道分配对照，共用同折先验并统计离线耗时。
"""

if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    from Train_main import main

    main(preset="pca", masking=False, description=__doc__)
