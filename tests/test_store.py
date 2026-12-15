import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from bsm import config
from bsm.store import UserStore, overlay_defaults, sanitize


class StoreTests(unittest.TestCase):
    def test_overlay_settings(self):
        self.assertEqual(sanitize({})["overlay"], overlay_defaults())
        self.assertFalse(sanitize({})["main_topmost"])
        result = sanitize({"main_topmost": True, "overlay": {
            "enabled": True, "exclude_capture": "yes", "x": -1, "y": float("nan"),
            "w": 90, "h": 800, "opacity": 2, "zoom": False, "hotkey": " q "}})
        self.assertTrue(result["main_topmost"])
        self.assertEqual(result["overlay"], {
            "enabled": True, "exclude_capture": False, "x": 0.0, "y": .32,
            "w": 160, "h": 600, "opacity": 1.0, "zoom": .5, "hotkey_footer": False,
            "hide_when_unreadable": True,
            "hotkey": "Ctrl+Alt+Q", "done_hotkey": "Ctrl+Alt+D"})
        self.assertEqual(sanitize({"overlay": {"hotkey": "ß", "opacity": .1, "w": False}})["overlay"],
                         {**overlay_defaults(), "opacity": .3})

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "user.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_save_keeps_previous_good_copy_as_backup(self):
        store = UserStore(self.path)
        store.set_done("fls", "a", True)
        store.save()
        store.set_done("fls", "b", True)
        store.save()
        backup = json.loads(self.path.with_name("user.json.bak").read_text(encoding="utf-8"))
        self.assertEqual(backup["done"]["fls"], ["a"])
        self.assertEqual(UserStore(self.path).done("fls"), {"a", "b"})

    def test_corrupt_file_recovers_from_backup_and_keeps_broken_copy(self):
        store = UserStore(self.path)
        store.set_done("xysg", "chest-1", True)
        store.save()
        store.save()  # 第二次保存时上一份完好的存档成为备份
        self.path.write_text('{"done": {"xysg": ["chest-1"', encoding="utf-8")  # 截断的 JSON
        recovered = UserStore(self.path)
        self.assertEqual(recovered.done("xysg"), {"chest-1"})
        self.assertIn("已从备份恢复", recovered.notice)
        self.assertTrue(any(p.name.startswith("user.json.broken-") for p in self.path.parent.iterdir()))

    def test_corrupt_file_without_backup_starts_fresh_with_notice(self):
        self.path.write_text("not json", encoding="utf-8")
        store = UserStore(self.path)
        self.assertEqual(store.done("fls"), set())
        self.assertIn("没有可用备份", store.notice)

    def test_invalid_fields_are_dropped_individually(self):
        data = sanitize({"done": {"fls": ["a", 3, True, None], "bad": "x"},
                         "markers": {"fls": [{"id": "m", "name": "营地", "x": 1, "y": 2},
                                             {"id": "", "name": "x", "x": 1, "y": 2},
                                             {"id": "n", "name": "y", "x": "1", "y": 2}]},
                         "filters": {"宝箱": False, "坏": "no"}, "theme": "pink",
                         "collapsed": "yes", "lan": {"enabled": True, "port": 80}})
        self.assertEqual(data["done"], {"fls": ["3", "a"]})
        self.assertEqual([m["id"] for m in data["markers"]["fls"]], ["m"])
        self.assertEqual(data["filters"], {"宝箱": False})
        self.assertEqual(data["theme"], "dark")
        self.assertFalse(data["collapsed"])
        self.assertEqual(data["lan"], {"enabled": True, "port": 8765})

    def test_export_then_import_merges_without_removing(self):
        source = UserStore(self.path)
        source.set_done("fls", "a", True)
        source.add_marker("xll", "集合点", 10, 20)
        exported = Path(self.dir.name) / "progress.json"
        self.assertEqual(source.export_to(exported), (1, 1))

        other_path = Path(self.dir.name) / "other" / "user.json"
        other = UserStore(other_path)
        other.set_done("fls", "b", True)
        other.save()
        self.assertEqual(other.import_from(exported), (1, 1))
        self.assertEqual(other.done("fls"), {"a", "b"})
        self.assertEqual([m["name"] for m in other.markers("xll")], ["集合点"])
        self.assertEqual(other.import_from(exported), (0, 0))  # 重复导入不会重复添加
        self.assertTrue(any(p.name.startswith("user.json.before-import-") for p in other_path.parent.iterdir()))

    def test_import_rejects_foreign_file(self):
        foreign = Path(self.dir.name) / "foreign.json"
        foreign.write_text(json.dumps({"kind": "something-else"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            UserStore(self.path).import_from(foreign)


class ConfigRegionTests(unittest.TestCase):
    def test_saved_village_region_survives_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            with mock.patch.object(config, "PATH", path):
                config.save({**config.load(), "region": "xll"})
                self.assertEqual(config.load()["region"], "xll")
                path.write_text(json.dumps({"region": "nowhere"}), encoding="utf-8")
                self.assertEqual(config.load()["region"], "auto")


if __name__ == "__main__":
    unittest.main()
