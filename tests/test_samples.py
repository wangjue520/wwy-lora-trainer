# -*- coding: utf-8 -*-
"""训练中测试图：间隔比训练还长时改成最后出一组；练完没有图时说得出原因。"""
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

import models  # noqa: E402
import paths  # noqa: E402
import tasks  # noqa: E402
import post_preview  # noqa: E402
import lora_tags  # noqa: E402
import safetensors_meta  # noqa: E402


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)


class OutputTags(Tmp):
    def test_only_selected_words_are_exported_and_tensor_bytes_stay_the_same(self):
        path = os.path.join(self.tmp, "model.safetensors")
        raw = json.dumps({
            "__metadata__": {"ss_tag_frequency": json.dumps({"set": {"qi": 20, "white_hair": 20, "sweater": 1}}),
                             "ss_network_dim": "32"},
            "test": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
        }).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw + b"data")
        mtime = os.stat(path).st_mtime_ns
        info = {"main": "Qi", "prompt": "Qi, white hair"}
        self.assertTrue(lora_tags.apply_to_file(path, info))
        self.assertFalse(lora_tags.apply_to_file(path, info))
        header, error = safetensors_meta.read_header(path)
        self.assertIsNone(error)
        metadata = header["__metadata__"]
        self.assertEqual(metadata["modelspec.description"], "Qi, white hair")
        self.assertEqual(metadata["modelspec.trigger_phrase"], "Qi")
        self.assertEqual(json.loads(metadata["ss_tag_frequency"]), {"set": {"Qi": 20, "white hair": 20}})
        self.assertEqual(json.loads(metadata["wwy_tag_groups"])[0]["tags"], ["white hair"])
        self.assertEqual(metadata["ss_network_dim"], "32")
        self.assertEqual(os.stat(path).st_mtime_ns, mtime)
        with open(path, "rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            f.seek(8 + size)
            self.assertEqual(f.read(), b"data")


class Interval(Tmp):
    def args(self, sample=None, **params):
        ds = os.path.join(self.tmp, "ds")
        os.makedirs(ds, exist_ok=True)
        for i in range(10):
            open(os.path.join(ds, f"{i}.png"), "wb").close()
        p = dict({"dataset_dir": ds, "repeats": 10, "batch_size": 1, "grad_accum": 1}, **params)   # 每轮 100 步
        return models.get("anima").sample_interval_args({"params": p, "sample": sample or {}})

    def test_follow_save(self):
        self.assertEqual(self.args(steps_mode="epochs", epochs=10, save_every_n_epochs=1), ["--sample_every_n_epochs", "1"])
        self.assertEqual(self.args(steps_mode="epochs", epochs=2, save_every_n_epochs=5), ["--sample_every_n_epochs", "2"])
        self.assertEqual(self.args(steps_mode="epochs", epochs=4, save_every_n_epochs=0), ["--sample_every_n_epochs", "4"])

    def test_follow_save_by_steps(self):
        self.assertEqual(self.args(steps_mode="steps", max_train_steps=1000, save_every_n_epochs=2), ["--sample_every_n_epochs", "2"])
        self.assertEqual(self.args(steps_mode="steps", max_train_steps=150, save_every_n_epochs=2), ["--sample_every_n_steps", "150"])

    def test_custom(self):
        c = {"follow_save": False}
        self.assertEqual(self.args(dict(c, every_n_steps=200), steps_mode="epochs", epochs=10), ["--sample_every_n_steps", "200"])
        self.assertEqual(self.args(dict(c, every_n_steps=2000), steps_mode="epochs", epochs=10), ["--sample_every_n_epochs", "10"])
        self.assertEqual(self.args(dict(c, every_n_steps=200), steps_mode="steps", max_train_steps=80), ["--sample_every_n_steps", "80"])
        self.assertEqual(self.args(dict(c, every_n_steps=0, every_n_epochs=0), steps_mode="epochs", epochs=10), [])

    def test_unknown_dataset_keeps_setting(self):
        self.assertEqual(self.args(steps_mode="steps", max_train_steps=150, save_every_n_epochs=2, dataset_dir=""),
                         ["--sample_every_n_epochs", "2"])


class Why(Tmp):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(paths, "TASKS", os.path.join(self.tmp, "tasks"))
        p.start()
        self.addCleanup(p.stop)
        self.out = os.path.join(self.tmp, "out")
        os.makedirs(self.out)
        self.t = {"id": "t1", "status": "done", "model_type": "anima", "output_dir": self.out, "created": time.time(),
                  "finished": time.time(), "params": {"output_name": "luoxi lora_anima_v1"},
                  "sample": {"enabled": True, "prompts": [{"prompt": "1girl"}]}, "epochs_total": 3, "steps_total": 300}
        os.makedirs(tasks.task_dir(self.t), exist_ok=True)
        self.put("commands.txt", "--sample_prompts x --sample_every_n_epochs 1")

    def put(self, name, text):
        with open(os.path.join(tasks.task_dir(self.t), name), "w", encoding="utf-8") as f:
            f.write(text)

    def why(self):
        return tasks.why_no_samples(self.t)

    def test_name_with_space_is_listed(self):
        os.makedirs(os.path.join(self.out, "sample"))
        fn = f"luoxi lora_anima_v1_e000001_00_{time.strftime('%Y%m%d%H%M%S')}_42.png"
        open(os.path.join(self.out, "sample", fn), "wb").close()
        self.assertEqual([x["name"] for x in tasks.list_samples(self.t)], [fn])

    def test_listed_when_trainer_timezone_differs_from_engine(self):
        """训练器开着时系统时区变了：文件名里的时间和训练器算的差 7 小时，图照样要列出来；真正的旧图不列"""
        d = os.path.join(self.out, "sample")
        os.makedirs(d)
        now = time.time()
        name = "luoxi lora_anima_v1_e%06d_00_%s_42.png"
        off = name % (1, time.strftime("%Y%m%d%H%M%S", time.localtime(now + 7 * 3600)))
        old = name % (2, time.strftime("%Y%m%d%H%M%S", time.localtime(now - 86400)))
        copied = name % (3, time.strftime("%Y%m%d%H%M%S", time.localtime(now)))
        for fn, mt in ((off, now), (old, now - 86400), (copied, now + 86400)):
            open(os.path.join(d, fn), "wb").close()
            os.utime(os.path.join(d, fn), (mt, mt))
        self.assertEqual({x["name"] for x in tasks.list_samples(self.t)}, {off, copied})

    def test_other_lora_and_restored_old_pictures_are_not_mine(self):
        """清空测试图按这个列表删：名字更长的别的 LoRA、刚从备份还原回来的旧图都不能算进来"""
        d = os.path.join(self.out, "sample")
        os.makedirs(d)
        now = time.time()
        stamp = lambda t: time.strftime("%Y%m%d%H%M%S", time.localtime(t))
        name = self.t["params"]["output_name"]
        mine = f"{name}_e000001_00_{stamp(now)}_42.png"
        for fn in (mine, f"{name}_v2_e000001_00_{stamp(now)}_42.png", f"{name}_e000001_00_{stamp(now - 30 * 86400)}_42.png"):
            open(os.path.join(d, fn), "wb").close()
        self.assertEqual([x["name"] for x in tasks.list_samples(self.t)], [mine])

    def test_reasons(self):
        self.assertIn("没有出图记录", self.why())
        self.put("commands.txt", "--sample_prompts x --sample_every_n_epochs 5")
        self.assertIn("一共只练了 3 轮", self.why())
        self.put("commands.txt", "--sample_prompts x --sample_every_n_steps 500")
        self.assertIn("一共只练了 300 步", self.why())
        self.put("commands.txt", "--sample_prompts x")
        self.assertIn("没有设置出图间隔", self.why())
        self.put("commands.txt", "train.py")
        self.assertIn("没有出测试图的参数", self.why())
        self.put("train.log", "INFO  Generating sample    x.py:1\n   images at step 1\n")
        self.assertIn("已经没有图了", self.why())
        os.makedirs(os.path.join(self.out, "sample"))
        old = os.path.join(self.out, "sample", "luoxi lora_anima_v1_e000001_00_20200101000000_42.png")
        open(old, "wb").close()
        os.utime(old, (1577836800, 1577836800))
        self.assertIn("1 张同名测试图", self.why())
        self.put("train.log", "[lora] 新测试提示词编码失败，这几张测试图会跳过：boom\n")
        self.assertIn("boom", self.why())
        shutil.rmtree(self.out)
        self.assertIn("保存位置不在了", self.why())
        self.t["sample"]["prompts"] = [{"prompt": " "}]
        self.assertIn("是空的", self.why())
        self.t["status"] = "running"
        self.assertEqual(self.why(), "")


class LiveComparison(Tmp):
    def test_enable_and_clear_second_row_after_training_starts(self):
        t = {"id": "t", "model_type": "krea2", "status": "running", "comparison_live": True,
             "sample": {"enabled": True, "prompts": [{"prompt": "original"}]}}
        prompts = [{"prompt": "first"}, {"prompt": "different", "sample_dit": "turbo.safetensors"}]
        config = {"dit": "turbo.safetensors"}
        with mock.patch.object(tasks, "_find", return_value=t), mock.patch.object(tasks, "_save"), \
             mock.patch.object(tasks, "task_dir", return_value=self.tmp), \
             mock.patch.object(post_preview, "make_config", side_effect=[config, {}]):
            with open(os.path.join(self.tmp, "commands.txt"), "w", encoding="utf-8") as f:
                f.write("train --sample_prompts sample_prompts.json")
            post_preview.save_config(self.tmp, {})
            tasks.update_sample("t", prompts)
            with open(post_preview.config_path(self.tmp), encoding="utf-8") as f:
                self.assertEqual(json.load(f), config)
            with open(os.path.join(self.tmp, "sample_prompts.json"), encoding="utf-8") as f:
                self.assertEqual([row["prompt"] for row in json.load(f)], ["first", "different"])
            tasks.update_sample("t", prompts[:1])
            with open(post_preview.config_path(self.tmp), encoding="utf-8") as f:
                self.assertEqual(json.load(f), {})

    def test_ordinary_preview_prepares_live_comparison(self):
        task = {"model_type": "krea2", "sample": {"enabled": True}}
        self.assertTrue(post_preview.live_ready(task, [{"prompt": "first"}]))
        self.assertFalse(post_preview.live_ready(task, [{"prompt": " "}]))
        task["sample"]["use_turbo"] = True
        self.assertFalse(post_preview.live_ready(task, [{"prompt": "first"}]))


class TurboRow(Tmp):
    """测试出图每条提示词可以另选底模：第 1 条固定训练底模，第 2 条起 model == "turbo" 的走 Turbo。"""

    def run_rows(self, prompts, use_turbo=False, swap=0, quant="fp8", turbo="turbo.safetensors"):
        d = os.path.join(self.tmp, "task")
        os.makedirs(d, exist_ok=True)
        t = {"params": {"steps_mode": "epochs", "epochs": 2, "save_every_n_epochs": 1},
             "sample": {"enabled": True, "prompts": prompts, "use_turbo": use_turbo}}
        notes = []
        a = models.get("krea2")._sample_args(t, d, {"te": "te", "turbo": turbo}, swap, quant, notes)
        with open(os.path.join(d, "sample_prompts.json"), encoding="utf-8") as f:
            js = json.load(f)
        return ("--turbo_dit" in a), [x["turbo"] for x in js], notes

    def prompts(self):
        return [{"prompt": "p1", "steps": 28, "cfg": 4},
                {"prompt": "p2", "steps": 8, "cfg": 1, "model": "turbo"}]

    def test_row2_turbo(self):
        self.assertEqual(self.run_rows(self.prompts()), (True, [False, True], []))

    def test_row1_fixed_to_train_model(self):
        ps = [dict(self.prompts()[0], model="turbo"), self.prompts()[1]]
        self.assertEqual(self.run_rows(ps), (True, [False, True], []))

    def test_global_turbo_marks_all_rows(self):
        self.assertEqual(self.run_rows(self.prompts(), use_turbo=True), (True, [True, True], []))

    def test_plain_raw_rows(self):
        ps = [self.prompts()[0], dict(self.prompts()[1], model="")]
        self.assertEqual(self.run_rows(ps), (False, [False, False], []))

    def test_blocked_configs_fall_back_to_train_model(self):
        for kw in ({"swap": 12}, {"quant": "convrot"}, {"turbo": ""}):
            on, flags, notes = self.run_rows(self.prompts(), **kw)
            self.assertFalse(on, kw)
            self.assertTrue(notes and "第 2 条" in notes[0], kw)


if __name__ == "__main__":
    unittest.main()
