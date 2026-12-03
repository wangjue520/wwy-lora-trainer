# -*- coding: utf-8 -*-
"""自然语言反推加载模型：环境变量、按 config.json 选类、8bit 刷屏、先清缓存再定一次跑几张。

用假的 torch / transformers，不需要训练环境。运行：python -m unittest discover -s tests"""
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app")
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "workers"))

import netpick  # noqa: E402
import settings  # noqa: E402
import tag_worker as tw  # noqa: E402

NAMES = ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "LlavaForConditionalGeneration")


class HubKernelsEnv(unittest.TestCase):
    def env(self, routes):
        with mock.patch.dict(os.environ, {"USE_HUB_KERNELS": "YES"}), \
                mock.patch.object(settings, "load", return_value=dict(settings.DEFAULTS)), \
                mock.patch.object(netpick, "best_hf", return_value=routes):
            return settings.child_env(net=True)

    def test_always_off_for_caption_process(self):
        """用户自己设成打开、没有能用的下载线路，也一样关掉"""
        self.assertEqual(self.env(None)["USE_HUB_KERNELS"], "0")
        self.assertEqual(self.env([["https://hf-mirror.com", ""]])["USE_HUB_KERNELS"], "0")

    def test_every_process_that_loads_vlm_uses_it(self):
        """反推、翻译、改写描述、触发词整理都加载同一个 VLM，启动时都要走 child_env(net=True)"""
        pat = re.compile(r'"(?:tag|translate|rewrite)_worker\.py"\), cf\], cwd=paths\.APP,\s*env=settings\.child_env\((.*?)\)')
        for name, n in (("tagging.py", 1), ("translate.py", 1), ("server.py", 1), ("trigger_ai.py", 1)):
            with open(os.path.join(APP, name), encoding="utf-8") as f:
                self.assertEqual(pat.findall(f.read()), ["net=True"] * n, name)


class VlmLoad(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def config(self, text):
        with open(os.path.join(self.tmp, "config.json"), "w", encoding="utf-8") as f:
            f.write(text)
        return self.tmp

    def load(self, tf, torch, key="toriigate"):
        with mock.patch.dict(sys.modules, {"torch": torch, "transformers": tf}), \
                mock.patch.object(tw, "fetch", return_value=self.tmp), \
                mock.patch.object(tw, "emit"), mock.patch.object(tw, "log"):
            return tw.VLM({"model": key, "quant": "bf16"}, os.path.join(self.tmp, "models"))

    def test_pick_by_model_type(self):
        tf = types.SimpleNamespace(**{n: n for n in NAMES})
        for mt, want in (("llava", NAMES[2]), ("qwen3_5", NAMES[0]), ("qwen3_vl", NAMES[0]), ("", NAMES[0]), (None, NAMES[0])):
            self.assertEqual(tw.model_class(tf, self.config(json.dumps({"model_type": mt}))), want, mt)

    def test_broken_config_says_so(self):
        tf = types.SimpleNamespace(**{n: n for n in NAMES})
        for bad in ("{", ""):
            with self.assertRaisesRegex(RuntimeError, "config.json"):
                tw.model_class(tf, self.config(bad))
        with self.assertRaisesRegex(RuntimeError, "config.json"):
            tw.model_class(tf, os.path.join(self.tmp, "none"))

    def test_failure_raises_original_error_once(self):
        """真正的报错原样抛出，不换别的类硬试（会占满显存）"""
        for mt, used in (("qwen3_5", NAMES[0]), ("llava", NAMES[2])):
            tf = mock.MagicMock()
            for n in NAMES:
                getattr(tf, n).from_pretrained.side_effect = ValueError("真正的原因")
            self.config(json.dumps({"model_type": mt}))
            with self.assertRaisesRegex(ValueError, "^真正的原因$"):
                self.load(tf, mock.MagicMock())
            self.assertEqual([getattr(tf, n).from_pretrained.call_count for n in NAMES], [int(n == used) for n in NAMES])

    def test_frees_cache_before_picking_batch(self):
        order = []
        torch, tf = mock.MagicMock(), mock.MagicMock()
        torch.cuda.empty_cache.side_effect = lambda: order.append("empty")
        model = tf.AutoModelForImageTextToText.from_pretrained.return_value.eval.return_value
        tf.AutoModelForImageTextToText.from_pretrained.return_value.generation_config.eos_token_id = 1
        tok = tf.AutoProcessor.from_pretrained.return_value.tokenizer
        tok.eos_token_id, tok.get_vocab.return_value = 2, {}
        self.config('{"model_type": "qwen3_5"}')
        with mock.patch.object(tw, "pick_batch", side_effect=lambda cfg: order.append("pick") or 3):
            v = self.load(tf, torch)
        self.assertEqual(order, ["empty", "pick"])
        self.assertEqual(v.bs, 3)
        self.assertIs(v.model, model)

    def test_8bit_warning_is_silenced(self):
        lg = logging.getLogger("bitsandbytes.autograd._functions")
        self.assertFalse(lg.isEnabledFor(logging.WARNING))
        self.assertTrue(lg.isEnabledFor(logging.ERROR))


if __name__ == "__main__":
    unittest.main()
