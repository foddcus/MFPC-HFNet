"""Table H1 | Evaluate the unmasked 3HF model and its single-channel and joint SWIR masks.
固定各折模型参数，只对测试输入进行逐通道与联合置零。
"""

if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    from Train_main import main

    main(preset="main", masking=True, description=__doc__)
