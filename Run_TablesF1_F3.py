"""Tables F1–F3 | Hold out one complete field in each round.
按田块留出，比较附录 F 的模型配置。
"""

if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    from Train_main import main

    main(preset="lofo", masking=False, description=__doc__)
