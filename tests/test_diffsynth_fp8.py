# -*- coding: utf-8 -*-
"""DiffSynth 的 fp8 补丁：引擎给 parse_model_configs 加参数时不能报错，fp8 要落在对的模型上。

装了 DiffSynth-Studio 引擎时，还会拿引擎的真实代码核对一遍；没装就跳过。
运行：python -m unittest discover -s tests"""
import ast
import json
import os
import sys
import types
import unittest
from unittest import mock

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app")
sys.path.insert(0, APP)
sys.path.insert(0, os.path.join(APP, "workers"))

import diffsynth_train  # noqa: E402
import paths  # noqa: E402

DS = os.path.join(paths.ENGINES, "DiffSynth-Studio")
PATHS = json.dumps([["dit-1.safetensors", "dit-2.safetensors"], ["te-1.safetensors"], "vae.safetensors"])


def old_engine():   # 2026-12-11 以前的参数表
    class Module:
        def parse_vram_config(self, fp8=False, offload=False, device="cpu"):
            return {"fp8": fp8, "offload": offload, "device": device}

        def parse_model_configs(self, model_paths, model_id_with_origin_paths, fp8_models=None, offload_models=None,
                                quant_options=None, device="cpu"):
            off = (offload_models or "").split(",")
            return [dict(path=x, **self.parse_vram_config(fp8=False, offload=x in off, device=device))
                    for x in json.loads(model_paths or "[]")]
    return Module


def new_engine():   # 上游 #1898 之后：多了 extra_model_config_file
    class Module(old_engine()):
        extra = None

        def parse_model_configs(self, model_paths, model_id_with_origin_paths, fp8_models=None, offload_models=None,
                                quant_options=None, device="cpu", extra_model_config_file=None):
            self.extra = extra_model_config_file
            return super().parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models, offload_models,
                                               quant_options, device)
    return Module


class Patch(unittest.TestCase):
    def test_old_engine(self):
        cls = old_engine()
        diffsynth_train.patch_fp8(cls, {0, 1})
        r = cls().parse_model_configs(PATHS, None, fp8_models=None, offload_models=None, quant_options=None, device="cuda")
        self.assertEqual([x["fp8"] for x in r], [True, True, False])
        self.assertEqual({x["device"] for x in r}, {"cuda"})

    def test_new_engine(self):   # 这次的报错：unexpected keyword argument 'extra_model_config_file'
        cls = new_engine()
        diffsynth_train.patch_fp8(cls, {0, 1})
        m = cls()
        r = m.parse_model_configs(PATHS, None, extra_model_config_file="x.json", fp8_models=None, offload_models=None,
                                  quant_options=None, device="cpu")
        self.assertEqual([x["fp8"] for x in r], [True, True, False])
        self.assertEqual(m.extra, "x.json")   # 新参数要原样交给引擎，不能吞掉
        self.assertNotIn("parse_vram_config", vars(m))   # 用完还原

    def test_no_model_paths(self):
        cls = new_engine()
        diffsynth_train.patch_fp8(cls, {0, 1})
        self.assertEqual(cls().parse_model_configs(None, None), [])

    def test_engine_rewritten(self):   # 引擎不再逐个问怎么存：要报看得懂的错，不能悄悄不省显存
        cls = old_engine()
        cls.parse_model_configs = lambda self, model_paths, *a, **k: []
        diffsynth_train.patch_fp8(cls, {0, 1})
        with self.assertRaisesRegex(RuntimeError, "fp8 省显存没有生效"):
            cls().parse_model_configs(PATHS, None)


class InstalledEngine(unittest.TestCase):
    """用装好的引擎里的真实代码核对：train.py 怎么调用，补丁就要接得住。"""

    def test_real_code(self):
        tm = os.path.join(DS, "diffsynth", "diffusion", "training_module.py")
        train = os.path.join(DS, "examples", "qwen_image_21", "model_training", "train.py")
        if not (os.path.isfile(tm) and os.path.isfile(train)):
            self.skipTest("没装 DiffSynth-Studio")
        with open(tm, encoding="utf-8") as f:
            cls = next(n for n in ast.parse(f.read()).body
                       if isinstance(n, ast.ClassDef) and n.name == "DiffusionTrainingModule")
        cls.bases = []   # 不装 torch 也能测：只取这个类，依赖用替身
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef):
                fn.returns = None
                for a in fn.args.args + fn.args.kwonlyargs:
                    a.annotation = None
        torch = types.SimpleNamespace(float8_e4m3fn="fp8", bfloat16="bf16")
        ns = {"torch": torch, "json": json, "os": os, "ModelConfig": lambda **k: k, "QuantizeConfig": mock.Mock()}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), tm, "exec"), ns)
        real = ns["DiffusionTrainingModule"]
        with open(train, encoding="utf-8") as f:
            call = next(n for n in ast.walk(ast.parse(f.read()))
                        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "parse_model_configs")
        args = [PATHS] + [None] * (len(call.args) - 1)
        kw = {k.arg: ("cpu" if k.arg == "device" else None) for k in call.keywords}
        diffsynth_train.patch_fp8(real, {0, 1})
        r = real().parse_model_configs(*args, **kw)
        self.assertEqual([x.get("onload_dtype") for x in r], ["fp8", "fp8", None])
        self.assertEqual(r[0]["path"], ["dit-1.safetensors", "dit-2.safetensors"])


if __name__ == "__main__":
    unittest.main()
