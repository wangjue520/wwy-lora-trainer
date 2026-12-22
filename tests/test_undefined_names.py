"""所有后端文件里用到的全局名字都得有定义：删 import 时漏看一处，要等用户跑到那一行才会 NameError"""
import builtins
import dis
import os
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWN = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__package__", "__path__", "__loader__",
                              "__builtins__", "__annotations__", "__conditional_annotations__"}


def undefined(src, filename="<src>"):
    """[(行号, 名字)]：函数里读了、但整个模块都没有赋值 / 导入过的全局名字"""
    codes, todo = [], [compile(src, filename, "exec", dont_inherit=True)]
    module = todo[0]
    while todo:
        c = todo.pop()
        codes.append(c)
        todo += [k for k in c.co_consts if isinstance(k, types.CodeType)]
    defined, used, star = set(KNOWN), [], False
    for c in codes:
        line = c.co_firstlineno
        for ins in dis.get_instructions(c):
            pos = getattr(ins, "positions", None)
            start = ins.starts_line   # 3.10 ~ 3.12 是行号，3.13 起是真假值，行号在 positions 里
            line = (pos.lineno if pos else None) or (start if type(start) is int else None) or line
            if ins.opname == "STORE_GLOBAL" or (c is module and ins.opname == "STORE_NAME"):
                defined.add(ins.argval)
            elif ins.opname == "LOAD_GLOBAL" or (c is module and ins.opname == "LOAD_NAME"):
                used.append((line, ins.argval))
            elif ins.opname == "IMPORT_STAR" or "STAR" in str(ins.argrepr) and "IMPORT" in str(ins.argrepr):
                star = True
    return [] if star else sorted({u for u in used if u[1] not in defined})


class UndefinedNames(unittest.TestCase):
    def test_checker_catches_missing_import(self):
        self.assertEqual(undefined("import time\ndef f():\n    time.time()\n    threading.Thread()\n"), [(4, "threading")])
        self.assertEqual(undefined("def f():\n    import threading\n    return [threading for _ in range(3)]\n"), [])

    def test_app(self):
        bad = []
        for d, dirs, files in os.walk(os.path.join(ROOT, "app")):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for fn in files:
                if fn.endswith(".py"):
                    p = os.path.join(d, fn)
                    with open(p, encoding="utf-8-sig") as f:
                        bad += [f"{os.path.relpath(p, ROOT)}:{n} {name}" for n, name in undefined(f.read(), p)]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
