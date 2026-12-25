# -*- coding: utf-8 -*-
"""修 sd-scripts 断点续训（--resume + --skip_until_initial_step）跨过整轮时的步数。

原版 train_network.py 跳过前面整轮时把 initial_step 一轮一轮减掉，再拿剩下的数当 global_step，前面整轮的步数就丢了：
每轮 3 步、从第 6 步续训，引擎以为自己在第 0 步。后面每轮保存的训练状态里 current_step 跟着错，第二次中断再续会从错误的轮数接，
把已经练好的那几轮存档覆盖掉；按步出测试图的间隔和文件名、日志曲线的横轴也都从头数。
用了梯度累积时还有一处：起始轮数按「小批数 ÷ 每轮步数」算，会多跳过几轮，少练一截。

只在内存里改源码，不动引擎目录里的文件（更新引擎不受影响，Windows / Linux 一样）。两边共用这个文件：
  - 训练器（app/tasks.py）开训前用 can_fix() 看这个引擎能不能改，能改就设 LORA_RESUME_STEP_FIX=1，并且不再另外补步数差；
  - 训练进程（sitecustomize.py）看到这个环境变量，在导入 train_network 时用 fix_source() 改源码。
认不出原文（引擎换了版本、已经改过）时什么都不做，训练器照旧自己补步数差。"""

_PAIRS = (
    # 起始轮数和这一轮里要跳过的小批数：按优化步数算，不受梯度累积和「最后不满一次累积」的影响
    ("""                initial_step *= args.gradient_accumulation_steps

                # set epoch to start to make initial_step less than len(train_dataloader)
                epoch_to_start = initial_step // math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
""",
     """                resumed_step = initial_step
                steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
                epoch_to_start = resumed_step // steps_per_epoch
                initial_step = (
                    epoch_to_start * len(train_dataloader) + resumed_step % steps_per_epoch * args.gradient_accumulation_steps
                )
"""),
    ("""                initial_step -= len(train_dataloader)
            global_step = initial_step
""",
     """                initial_step -= len(train_dataloader)
            global_step = resumed_step
"""),
    ("range(args.max_train_steps - initial_step), smoothing=0", "range(args.max_train_steps - global_step), smoothing=0"),
)


def fix_source(src):
    """返回改好的源码；三处原文有一处对不上（或者已经改过）就返回 None，不做只改一半的事。"""
    src = src.replace("\r\n", "\n")
    if any(src.count(old) != 1 for old, _ in _PAIRS):
        return None
    for old, new in _PAIRS:
        src = src.replace(old, new)
    return src


def can_fix(path):
    try:
        with open(path, encoding="utf-8") as f:
            return fix_source(f.read()) is not None
    except (OSError, UnicodeDecodeError):
        return False
