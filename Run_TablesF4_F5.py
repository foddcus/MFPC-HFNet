"""Tables F4–F5 | Three input sets on identical held-out fields and paired field bootstrap.
仅图像、图像加 SWIR、三源模型共享对应地块与测试土样。
"""

if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    from Train_main import main

    main(preset="lofo-inputs", masking=False, description=__doc__)
