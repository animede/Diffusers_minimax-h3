"""テキストエンコーダの注意の計算を省メモリの経路に通す手当て(core/teattn.py)の検査。CPU だけで動き、重みは読まない。

    python scripts/test_te_attn.py
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # scripts/ から直接実行しても core を引けるように
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402
from transformers.integrations import sdpa_attention  # noqa: E402

from core import teattn  # noqa: E402


class NeededTest(unittest.TestCase):
    def test_auto(self):
        flash = "torch.backends.cuda.is_flash_attention_available"
        with mock.patch(flash, return_value=True):
            self.assertFalse(teattn.needed("auto", "linux"))
            self.assertTrue(teattn.needed("auto", "win32"))
        with mock.patch(flash, return_value=False):
            self.assertTrue(teattn.needed("auto", "linux"))

    def test_forced(self):
        self.assertTrue(teattn.needed("1", "linux"))
        self.assertFalse(teattn.needed("0", "win32"))
        with self.assertRaises(ValueError):
            teattn.needed("yes")


class ExpandTest(unittest.TestCase):
    """transformers の関数が本当に差し替わり、答えが変わらないこと。transformers を上げて効かなくなったら、ここで分かる。"""

    def setUp(self):
        saved = sdpa_attention.use_gqa_in_sdpa
        self.addCleanup(setattr, sdpa_attention, "use_gqa_in_sdpa", saved)
        torch.manual_seed(0)
        self.q = torch.randn(1, 8, 40, 16)
        self.k, self.v = torch.randn(1, 2, 40, 16), torch.randn(1, 2, 40, 16)
        self.module = torch.nn.Module()
        self.module.num_key_value_groups, self.module.is_causal = 4, True

    def attend(self):
        seen = {}
        real = torch.nn.functional.scaled_dot_product_attention

        def spy(q, k, v, **kw):
            seen.update(kw, key_heads=k.shape[1])
            return real(q, k, v, **kw)

        with mock.patch("torch.nn.functional.scaled_dot_product_attention", spy):
            out, _ = sdpa_attention.sdpa_attention_forward(self.module, self.q, self.k, self.v, None)
        return out, seen

    def test_same_answer_without_gqa(self):
        before, seen = self.attend()
        self.assertTrue(seen.get("enable_gqa"))          # transformers のまま: 束ねた頭を渡す
        self.assertTrue(teattn.expand_kv_without_flash("1"))
        self.assertTrue(teattn.expand_kv_without_flash("1"))      # 2 回呼んでもよい
        after, seen = self.attend()
        self.assertFalse(seen.get("enable_gqa"))
        self.assertEqual(seen["key_heads"], 8)
        self.assertTrue(seen["is_causal"])
        self.assertTrue(torch.allclose(before, after, atol=1e-5))

    def test_off(self):
        self.assertFalse(teattn.expand_kv_without_flash("0"))
        self.assertTrue(self.attend()[1].get("enable_gqa"))


if __name__ == "__main__":
    unittest.main()
