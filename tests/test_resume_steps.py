# -*- coding: utf-8 -*-
"""断点续训的步数：引擎跨过整轮续训时步数不能从头数，梯度累积时不能多跳轮；认不出引擎原文时退回老办法。"""
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

import models  # noqa: E402
import paths  # noqa: E402
import tasks  # noqa: E402
from vendor import sd_resume_fix  # noqa: E402

# sd-scripts 04ca541 train_network.py 里和续训步数有关的几段（缩进保持原样）
ENGINE = '''
def run(args, train_dataloader, initial_step, tqdm):
    if True:
        epoch_to_start = 0
        if initial_step > 0:
            if args.skip_until_initial_step:
                initial_step *= args.gradient_accumulation_steps

                # set epoch to start to make initial_step less than len(train_dataloader)
                epoch_to_start = initial_step // math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
            else:
                # if not, only epoch no is skipped for informative purpose
                epoch_to_start = initial_step // math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
                initial_step = 0  # do not skip

        global_step = 0
        if initial_step > 0:  # only if skip_until_initial_step is specified
            for skip_epoch in range(epoch_to_start):  # skip epochs
                initial_step -= len(train_dataloader)
            global_step = initial_step
        progress_bar = tqdm(
            range(args.max_train_steps - initial_step), smoothing=0, disable=False, desc="steps"
        )
    return epoch_to_start, initial_step, global_step, progress_bar
'''


def run(src, batches, ga, step, total, skip=True):
    ns = {"math": math}
    exec(src, ns)
    args = mock.Mock(skip_until_initial_step=skip, gradient_accumulation_steps=ga, max_train_steps=total)
    return ns["run"](args, range(batches), step, lambda r, **kw: len(r))


class Engine(unittest.TestCase):
    def test_original_is_wrong(self):   # 引擎哪天自己修好了，这里会提醒：补丁可以去掉了
        self.assertEqual(run(ENGINE, 3, 1, 6, 12), (2, 0, 0, 12))

    def test_fixed(self):
        src = sd_resume_fix.fix_source(ENGINE)
        for batches, ga in ((3, 1), (10, 1), (10, 2), (5, 2), (7, 4), (2, 4)):
            spe = math.ceil(batches / ga)
            total = spe * 4
            for step in range(1, total):
                with self.subTest(batches=batches, ga=ga, step=step):
                    e, skip, g, left = run(src, batches, ga, step, total)
                    self.assertEqual((e, g, left), (step // spe, step, total - step))
                    self.assertEqual(skip, step % spe * ga)
                    self.assertLess(skip, batches)

    def test_no_skip_unchanged(self):   # 从某一轮的 LoRA 接着练：不跳步，和原版一样
        src = sd_resume_fix.fix_source(ENGINE)
        self.assertEqual(run(src, 3, 1, 6, 12, skip=False), run(ENGINE, 3, 1, 6, 12, skip=False))
        self.assertEqual(run(src, 3, 1, 0, 12), run(ENGINE, 3, 1, 0, 12))

    def test_unknown_source_skipped(self):
        self.assertIsNone(sd_resume_fix.fix_source(sd_resume_fix.fix_source(ENGINE)))   # 已经改过
        self.assertIsNone(sd_resume_fix.fix_source(ENGINE.replace("global_step = initial_step", "global_step = 1")))
        self.assertIsNotNone(sd_resume_fix.fix_source(ENGINE.replace("\n", "\r\n")))
        self.assertFalse(sd_resume_fix.can_fix(os.path.join(paths.DATA, "没有这个文件.py")))

    def test_pinned_engine(self):
        p = os.path.join(paths.SD_SCRIPTS, "train_network.py")
        if not os.path.isfile(p):
            self.skipTest("没装 sd-scripts")
        self.assertTrue(sd_resume_fix.can_fix(p))


class ResumeInfo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def info(self, step, **params):
        d = os.path.join(self.tmp, "x-000003-state")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "train_state.json"), "w", encoding="utf-8") as f:
            json.dump({"current_epoch": 3, "current_step": step}, f)
        return tasks.resume_info({"id": "没有这个任务", "status": "failed", "output_dir": self.tmp, "steps_total": 15,
                                  "epochs_total": 5, "params": dict({"output_name": "x"}, **params)})

    def test_good_state(self):
        r = self.info(9)
        self.assertEqual(r["base"], 9)
        self.assertNotIn("--initial_step", models.get("anima").resume_args(r))

    def test_old_wrong_state(self):   # 旧版续训后存的状态，步数是从头数的
        a = models.get("anima").resume_args(self.info(3))
        self.assertEqual(a[a.index("--initial_step") + 1], "9")

    def test_steps_mode_trusts_state(self):   # 按总步数训练时每轮步数算不准，以训练状态里的为准
        r = self.info(11, steps_mode="steps")       # 15 步 ÷ 5 轮算出来是 9，其实练到了第 11 步
        self.assertEqual(r["base"], 11)
        self.assertNotIn("--initial_step", models.get("anima").resume_args(r))
        self.assertEqual(self.info(3, steps_mode="steps")["base"], 9)       # 旧版存错的步数不信
        self.assertEqual(self.info(14, steps_mode="steps")["base"], 9)


if __name__ == "__main__":
    unittest.main()
