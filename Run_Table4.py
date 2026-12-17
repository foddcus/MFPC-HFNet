"""Table 4 | Seven sensor combinations on the fixed eight folds.
八折输入源消融；完整运行可直接生成图 11。
"""

if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    from Train_main import main

    main(preset="inputs", masking=False, description=__doc__)
