# -*- coding: utf-8 -*-
"""底模自由选择：兼容候选、手选与开训前检查保持一致。"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import diagnose
import server
import safetensors_meta as stm
import model_compat


def _write_model(path, dtype):
    size = 1 if dtype.startswith("F8") else 2
    keys = ["first.weight", "txtfusion.foo.weight", "blocks.0.attn.wq.weight"]
    h = {k: {"dtype": dtype, "shape": [1], "data_offsets": [i * size, (i + 1) * size]}
         for i, k in enumerate(keys)}
    data = json.dumps(h).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes(size * len(keys)))


class FreeModelSelection(unittest.TestCase):
    def test_selection_listing_preflight(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            turbo = root / "krea2_turbo_fp8.safetensors"
            raw = root / "krea2_raw_bf16.safetensors"
            broken = root / "broken.safetensors"
            _write_model(turbo, "F8_E4M3")
            _write_model(raw, "BF16")
            broken.write_bytes(b"bad")
            for slot in ("dit", "turbo"):
                r = server._models_check({"model_type": "krea2", "slot": slot, "path": str(turbo)})
                self.assertTrue(r["ok"])
                self.assertTrue(r["warning"])
                self.assertFalse(server._models_check(
                    {"model_type": "krea2", "slot": slot, "path": str(broken)})["ok"])
            self.assertFalse(server._models_check(
                {"model_type": "zimage", "slot": "dit", "path": str(turbo)})["ok"])
            items = [dict(stm.classify(p), path=str(p), name=p.name, size=p.stat().st_size, source="test")
                     for p in (turbo, raw)]
            with patch.object(server.scanner, "list_models", return_value=items), \
                 patch.object(server.scanner, "sidecar", return_value={}), \
                 patch.object(server.scanner, "model_dirs", return_value=[]):
                result = server._models_list({"model_type": "krea2"})
            self.assertEqual(result["slots"]["dit"][0]["path"], str(raw))
            self.assertTrue(any(x["path"] == str(turbo) and x["experimental"] for x in result["slots"]["turbo"]))
            with patch.object(diagnose.paths, "env_python", return_value="python"), \
                 patch.object(diagnose.gpu, "info", return_value={}), \
                 patch.object(diagnose, "check_dataset", return_value=([], {})), \
                 patch.object(diagnose, "ram_gb", return_value=(64, 48)):
                issues = diagnose.preflight({"model_type": "krea2", "models": {"dit": str(turbo), "turbo": str(turbo)},
                                             "params": {}, "output_dir": td})
            exp = [x for x in issues if x["code"] == "experimental_model"]
            self.assertEqual(len(exp), 1)  # 只出图的 Turbo 槽位无需准备训练权重
            self.assertTrue(all(x["level"] == "warn" for x in exp))
            self.assertEqual(sum(x["code"] == "convert_fp8" for x in issues), 1)
            self.assertFalse(any(x["code"] == "wrong_model" for x in issues))

    def test_bad_scale_does_not_silently_change_the_weights(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "scaled.safetensors"
            header = {
                "layer.weight": {"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [0, 4]},
                "layer.weight_scale": {"dtype": "F32", "shape": [2, 1], "data_offsets": [4, 12]},
            }
            data = json.dumps(header).encode("utf-8")
            path.write_bytes(struct.pack("<Q", len(data)) + data + bytes(12))
            with self.assertRaisesRegex(ValueError, "非标准标量缩放"):
                model_compat.fp8_layout(path)


if __name__ == "__main__":
    unittest.main()
