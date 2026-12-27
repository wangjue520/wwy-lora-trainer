# -*- coding: utf-8 -*-
"""送到 WWY 启动器（app/launcher_send.py + app/scanner.py）：
- 分发模式（整合包）相对路径：..\\ComfyUI、..\\共享模型库 按启动器目录换算，不再提示「没找到 WWY 启动器」
- 旧版 V2 配置（顶层 webui_root，没有 instances 列表）
- 启动器配置路径失效 / 为空时，用已扫描到的 ComfyUI / WebUI 安装兜底，且不和启动器实例重复
- 邻近目录 / extra_search_dirs / WWY_LAUNCHER_DIR 发现启动器"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))

import launcher_send as ls  # noqa: E402
import paths  # noqa: E402
import scanner  # noqa: E402
import settings  # noqa: E402


class LauncherSendTargets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.installs_file = os.path.join(self.tmp, "installs.json")
        self.patches = [
            mock.patch.object(scanner, "INSTALLS_FILE", self.installs_file),
            mock.patch.object(paths, "ROOT", os.path.join(self.tmp, "isolated", "trainer")),
            mock.patch.object(settings, "load", return_value={"extra_search_dirs": []}),
            mock.patch.dict(os.environ, {"WWY_LAUNCHER_DIR": ""}, clear=False),
        ]
        os.makedirs(paths.ROOT, exist_ok=True)
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _mk_comfy(self, path):
        os.makedirs(os.path.join(path, "comfy"), exist_ok=True)
        open(os.path.join(path, "main.py"), "w", encoding="utf-8").write("# comfy\n")
        open(os.path.join(path, "folder_paths.py"), "w", encoding="utf-8").write("# paths\n")
        return path

    def _mk_launcher(self, path, cfg, in_data=False):
        os.makedirs(os.path.join(path, "app"), exist_ok=True)
        open(os.path.join(path, "app", "webview_api.py"), "w", encoding="utf-8").write("# api\n")
        cfg_path = os.path.join(path, "launcher_data", "launcher_config.json") if in_data else os.path.join(path, "launcher_config.json")
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)
        return path

    def _write_installs(self, items):
        with open(self.installs_file, "w", encoding="utf-8") as f:
            json.dump({"time": 1, "items": items}, f, ensure_ascii=False)

    def test_dist_mode_relative_paths_resolved_against_launcher_dir(self):
        """整合包（如 E:\\WWYComfyUI\\forge-webui-launcher）：webui_root 存的是 ..\\ComfyUI，从别的目录跑训练器也能找到。"""
        pkg = os.path.join(self.tmp, "WWYComfyUI")
        comfy = self._mk_comfy(os.path.join(pkg, "ComfyUI"))
        lib = os.path.join(pkg, "共享模型库")
        os.makedirs(lib, exist_ok=True)
        launcher = self._mk_launcher(os.path.join(pkg, "forge-webui-launcher"), {
            "dist_mode": True,
            "webui_root": r"..\ComfyUI",
            "model_library_enabled": True,
            "model_library_path": r"..\共享模型库",
            "instances": [{"id": "c1", "name": "ComfyUI", "webui_branch": "comfyui", "webui_root": r"..\ComfyUI"}],
        })
        self._write_installs([
            {"type": "comfyui", "path": comfy},
            {"type": "launcher", "path": launcher},
        ])
        tgs = ls.targets()
        self.assertEqual([t["kind"] for t in tgs], ["library", "comfyui"])
        self.assertEqual(os.path.normpath(tgs[0]["dir"]), os.path.normpath(os.path.join(lib, "loras")))
        self.assertEqual(os.path.normpath(tgs[1]["dir"]), os.path.normpath(os.path.join(comfy, "models", "loras")))

        parsed = scanner._parse_launcher(launcher)
        self.assertEqual({(x["type"], os.path.normpath(x["path"])) for x in parsed}, {
            ("library", os.path.normpath(lib)),
            ("comfyui", os.path.normpath(comfy)),
        })

    def test_target_id_does_not_shift(self):
        """打开发送窗口以后拔了一块盘：后面的目标不能顶上来变成它"""
        a, b = (self._mk_comfy(os.path.join(self.tmp, n, "ComfyUI")) for n in ("a", "b"))
        self._write_installs([{"type": "comfyui", "path": a}, {"type": "comfyui", "path": b}])
        before = {t["dir"]: t["id"] for t in ls.targets()}
        self._write_installs([{"type": "comfyui", "path": b}])
        after = {t["dir"]: t["id"] for t in ls.targets()}
        self.assertEqual((len(before), len(after)), (2, 1))
        self.assertEqual(after.items() - before.items(), set())

    def test_legacy_v2_top_level_webui_root(self):
        pkg = os.path.join(self.tmp, "legacy")
        comfy = self._mk_comfy(os.path.join(pkg, "ComfyUI"))
        launcher = self._mk_launcher(os.path.join(pkg, "forge-webui-launcher"), {
            "webui_branch": "comfyui",
            "webui_root": comfy,
        }, in_data=True)
        self.assertEqual(scanner._sig(launcher, None), "launcher")
        self._write_installs([{"type": "launcher", "path": launcher}])
        tgs = ls.targets()
        self.assertEqual(len(tgs), 1)
        self.assertEqual(tgs[0]["kind"], "comfyui")
        self.assertEqual(os.path.normpath(tgs[0]["dir"]), os.path.normpath(os.path.join(comfy, "models", "loras")))

    def test_fallback_to_scanned_installs_when_launcher_config_stale(self):
        """启动器配置里的路径失效或为空，但自动搜索已经找到了 ComfyUI：仍能作为发送目标，不报「没找到启动器」。"""
        pkg = os.path.join(self.tmp, "moved")
        comfy = self._mk_comfy(os.path.join(pkg, "ComfyUI"))
        launcher = self._mk_launcher(os.path.join(pkg, "wwy-launcher"), {
            "instances": [{"id": "1", "name": "ComfyUI", "webui_branch": "comfyui", "webui_root": ""}],
        })
        self._write_installs([
            {"type": "comfyui", "path": comfy},
            {"type": "launcher", "path": launcher},
        ])
        tgs = ls.targets()
        self.assertEqual(len(tgs), 1)
        self.assertEqual(tgs[0]["kind"], "comfyui")
        self.assertEqual(os.path.normpath(tgs[0]["dir"]), os.path.normpath(os.path.join(comfy, "models", "loras")))

    def test_sibling_and_extra_search_dir_discovery_without_full_scan(self):
        """目录层级太深或尚未全盘扫描时，训练器旁边的启动器 / 添加搜索目录里的启动器也能直接识别。"""
        deep = os.path.join(self.tmp, "a", "b", "c", "d", "e", "WWYComfyUI")
        comfy = self._mk_comfy(os.path.join(deep, "ComfyUI"))
        self._mk_launcher(os.path.join(deep, "wwy-launcher"), {
            "dist_mode": True,
            "instances": [{"id": "1", "name": "整合包 ComfyUI", "webui_branch": "comfyui", "webui_root": r"..\ComfyUI"}],
        })
        trainer_dir = os.path.join(deep, "WWY-LoRA-Trainer")
        os.makedirs(trainer_dir, exist_ok=True)
        with mock.patch.object(paths, "ROOT", trainer_dir):
            tgs = ls.targets()
        self.assertEqual(len(tgs), 1)
        self.assertIn("整合包 ComfyUI", tgs[0]["label"])
        self.assertEqual(os.path.normpath(tgs[0]["dir"]), os.path.normpath(os.path.join(comfy, "models", "loras")))


if __name__ == "__main__":
    unittest.main()
