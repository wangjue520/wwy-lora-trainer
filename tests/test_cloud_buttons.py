"""云端镜像没有桌面、关不了机：网页要知道，按钮才能说明原因。"""
import glob
import os
import re
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
import plat


class CloudButtons(unittest.TestCase):
    def test_desktop(self):
        with mock.patch.object(plat, "IS_WIN", False), mock.patch.object(plat.shutil, "which", lambda n: "/usr/bin/" + n):
            with mock.patch.dict(os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": ""}):
                self.assertFalse(plat.has_desktop())        # 仙宫云：装了 xdg-open，但没有桌面
            with mock.patch.dict(os.environ, {"DISPLAY": ":0"}):
                self.assertTrue(plat.has_desktop())
            with mock.patch.object(plat.os.path, "isdir", lambda p: False):
                self.assertFalse(plat.can_shutdown())
        with mock.patch.object(plat, "IS_WIN", True):
            self.assertTrue(plat.has_desktop() and plat.can_shutdown())

    def test_every_open_goes_through_the_check(self):
        for f in glob.glob(os.path.join(ROOT, "web", "js", "*.js")):
            with open(f, encoding="utf-8") as h:
                s = h.read()
            n = s.count("'fs.open'")
            self.assertEqual(n, 1 if f.endswith("core.js") else 0, os.path.basename(f))
            self.assertIsNone(re.search(r"_dir\\b[^;\\n]{0,40}\\+ '\\\\\\\\", s), os.path.basename(f) + " 写死了反斜杠")


if __name__ == "__main__":
    unittest.main()
