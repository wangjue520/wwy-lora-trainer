# -*- coding: utf-8 -*-
"""触发词 · AI 自动整理：回答解析、只保留训练集里有的标签、拒答 / 出错时的兜底顺序。不连网、不用显卡。"""
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))

import jobs  # noqa: E402
import tagging  # noqa: E402
import trigger_ai  # noqa: E402


class QuietJob(jobs.Job):
    def write(self, line):
        self.lines = getattr(self, "lines", []) + [line]


def make_set(d):
    caps = ["tangtang (arknights), animal ears, black hair, blue eyes, tail, gloves, shorts, smile",
            "tangtang (arknights), animal ears, black hair, blue eyes, tail, gloves, shorts, nude",
            "tangtang (arknights), animal ears, black hair, blue eyes, tail, gloves, dress, standing",
            "tangtang (arknights), animal ears, black hair, tail, gloves, shorts, sitting"]
    for i, c in enumerate(caps):
        with open(os.path.join(d, f"{i}.png"), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
        with open(os.path.join(d, f"{i}.txt"), "w", encoding="utf-8") as f:
            f.write(c)


GOOD = ('好的：{"kind": "character", "main": "tangtang_(arknights)", "features": ["Animal_Ears", "black hair", "wings"], '
        '"outfit": ["gloves", "shorts",], "prune": {"features": true, "outfit": false}, "reason": "固定特征"}')


class TriggerAiTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        make_set(self.d)
        self._orig = (trigger_ai.ask_api, trigger_ai.ask_diag, trigger_ai.ask_local)

    def tearDown(self):
        trigger_ai.ask_api, trigger_ai.ask_diag, trigger_ai.ask_local = self._orig
        shutil.rmtree(self.d, ignore_errors=True)

    def test_parse_and_clean(self):
        rows, n, meta = trigger_ai.stats(self.d)
        r = trigger_ai.clean(trigger_ai.parse_answer(GOOD), rows, n, meta)
        self.assertEqual(r["main"], "tangtang (arknights)")              # 换回训练集里的写法
        self.assertEqual([x["tag"] for x in r["features"]], ["animal ears", "black hair"])   # 训练集里没有的 wings 去掉
        self.assertEqual([x["tag"] for x in r["outfit"]], ["gloves", "shorts"])
        self.assertEqual(r["prune"], {"features": False, "outfit": False})   # 默认全标，AI 建议删标也不采纳

    def test_prompt_has_type_and_cooccurrence(self):
        rows, n, meta = trigger_ai.stats(self.d)
        p, _ = trigger_ai.build_prompt(rows, n, meta, [])
        self.assertIn("gloves |", p)
        self.assertRegex(p, r"shorts \| 3 \(75%\) \| .* \| outfit \| .*with gloves: 100%")   # 短裤都和最常见的手套一起出现

    def test_bad_answer(self):
        with self.assertRaises(trigger_ai.NoAnswer):
            trigger_ai.parse_answer("I think the main trigger is tangtang.")

    def test_masked_prompt_hides_nsfw(self):
        rows, n, meta = trigger_ai.stats(self.d)
        full, _ = trigger_ai.build_prompt(rows, n, meta, [])
        masked, hidden = trigger_ai.build_prompt(rows, n, meta, [], mask=True)
        self.assertIn("nude", full)
        self.assertNotIn("nude", masked)
        self.assertEqual(hidden, 1)

    def test_refusal_retries_masked_then_succeeds(self):
        seen = []

        def api(cfg, prompt):
            seen.append("nude" in prompt)
            if "nude" in prompt:
                raise tagging.Refused("模型拒答：I'm sorry")
            return GOOD
        trigger_ai.ask_api = api
        import aiconf
        orig = aiconf.resolve
        aiconf.resolve = lambda *a: None   # 没填 AI 设置：只有反推页的 API
        try:
            r = trigger_ai.run(QuietJob("t", "t"), self.d, api={"base_url": "http://x", "model": "m", "api_key": "k"}, allow_local=False)
        finally:
            aiconf.resolve = orig
        self.assertEqual(seen, [True, False])        # 先原样问，拒答后遮掉露骨标签再问
        self.assertIn("遮掉", r["engine"])
        self.assertFalse(r.get("rule"))

    def test_settings_api_first(self):
        order = []
        trigger_ai.ask_diag = lambda p: order.append("settings") or GOOD
        trigger_ai.ask_api = lambda cfg, p: order.append("caption") or GOOD
        import aiconf
        orig = aiconf.resolve
        aiconf.resolve = lambda *a: ("openai", "http://x", "qwen-plus", "k")
        try:
            r = trigger_ai.run(QuietJob("t", "t"), self.d, api={"base_url": "http://y", "model": "g", "api_key": "k"}, allow_local=False)
        finally:
            aiconf.resolve = orig
        self.assertEqual(order, ["settings"])          # AI 设置的 API 先问，成功就不用反推页的
        self.assertIn("AI 设置", r["engine"])

    @patch("tagdict.load", return_value=True)
    @patch("tagdict.info", return_value={"tangtang_(arknights)": {"category": 4}})
    def test_all_fail_falls_back_to_rules(self, _info, _load):
        def refuse(*a):
            raise tagging.Refused("模型拒答")
        trigger_ai.ask_api = refuse
        trigger_ai.ask_diag = refuse
        trigger_ai.ask_local = lambda job, p: (_ for _ in ()).throw(trigger_ai.NoAnswer("本地坏了"))
        import aiconf
        orig = aiconf.resolve
        aiconf.resolve = lambda *a: ("openai", "http://x", "m", "k")
        try:
            r = trigger_ai.run(QuietJob("t", "t"), self.d, api={"base_url": "http://x", "model": "m", "api_key": "k"}, allow_local=True)
        finally:
            aiconf.resolve = orig
        self.assertTrue(r["rule"])
        self.assertEqual(r["engine"], "规则整理")
        self.assertEqual(r["main"], "tangtang (arknights)")
        self.assertTrue(any("本地" in x for x in r["notes"]))


if __name__ == "__main__":
    unittest.main()
