"""H3_ATTN_BACKEND が未指定のときに sage を使うか SDPA に落とすかの判定(core/profile.py の attn_fallback_reason)。
GPU もモデルも要らない: venv/bin/python -m unittest scripts/test_attn_backend_choice.py"""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("H3_PROFILE", "off")

from core import profile  # noqa: E402


def boom():
    raise AssertionError("試し計算は呼ばれないはず")


class AttnBackendChoice(unittest.TestCase):
    def test_not_installed(self):
        for cap in ((12, 0), (8, 9), (8, 6)):
            self.assertIn("未インストール", profile.attn_fallback_reason(cap, False, probe=boom))

    def test_sm120_unchanged(self):
        # RTX 50 系は今までどおり: 入っていれば、確かめずに sage
        self.assertEqual(profile.attn_fallback_reason((12, 0), True, probe=boom), "")

    def test_sm89_uses_sage_when_probe_passes(self):
        self.assertEqual(profile.attn_fallback_reason((8, 9), True, probe=lambda: ""), "")
        self.assertEqual(profile.attn_fallback_reason([8, 9], True, probe=lambda: ""), "")     # list でも同じ

    def test_sm89_falls_back_when_probe_fails(self):
        why = profile.attn_fallback_reason((8, 9), True, probe=lambda: "RuntimeError: no kernel image")
        self.assertIn("sm_89", why)
        self.assertIn("no kernel image", why)

    def test_unverified_archs_stay_on_sdpa(self):
        for cap in ((8, 6), (8, 0), (7, 5), (9, 0)):
            why = profile.attn_fallback_reason(cap, True, probe=boom)
            self.assertIn("対象外", why, cap)

    def test_probe_survives_a_broken_install(self):
        # sageattention が入っていない / 壊れていても、例外を出さずに理由を返す(起動を止めない)
        saved = sys.modules.get("sageattention")
        sys.modules["sageattention"] = None            # import sageattention -> ImportError
        try:
            self.assertTrue(profile.sage_probe())
        finally:
            if saved is None:
                sys.modules.pop("sageattention", None)
            else:
                sys.modules["sageattention"] = saved


if __name__ == "__main__":
    unittest.main()
