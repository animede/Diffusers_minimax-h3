"""TE を読み直すときの tokenizer / processor の使い回し(H3_TOKENIZER_REUSE)の検査。重みは読まず、GPU も回線も使わない。

group 級は場面ごとに TE を外して読み直す。そのたびに tokenizer / processor も読み直していて、Hugging Face へ 34〜35 回の
問い合わせが出ていた(RTX 4060 Laptop で 1 場面あたり約 6 秒)。持っているものを使い回せば、問い合わせは起動して最初の
1 回だけになる。ここでは、読むのが 1 回だけになること、欠けていれば読み直すこと、設定で従来の動きに戻ることを確かめる。

    python scripts/test_te_reload.py
"""
import inspect
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # scripts/ から直接実行しても core を引けるように
os.environ.pop("H3_TOKENIZER_REUSE", None)          # 既定の設定で確かめる
os.environ.setdefault("H3_PROFILE", "off")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from core import runner as r  # noqa: E402

NAMES = ["tokenizer", "processor"]


class FakePipe:
    """`load_components` を数えるだけのパイプ。gives = 読んだときに入る部品(None にすると、読んでも入らない)。"""

    def __init__(self, tokenizer=None, processor=None, gives=("T", "P")):
        self.tokenizer, self.processor, self.gives, self.calls = tokenizer, processor, gives, []

    def load_components(self, names=None, **kwargs):
        self.calls.append((list(names), kwargs))
        self.tokenizer, self.processor = self.gives


def ensure(pipe) -> bool:
    return r.MiniMaxH3Runner._ensure_tokenizer_processor(SimpleNamespace(_pipe=pipe))


class Reuse(unittest.TestCase):
    def test_default_is_reuse(self):
        self.assertTrue(r.H3_TOKENIZER_REUSE)

    def test_reads_once_then_reuses(self):
        pipe = FakePipe()
        self.assertTrue(ensure(pipe))                    # 起動して最初の 1 回は、従来どおり読む
        first = (pipe.tokenizer, pipe.processor)
        for _ in range(3):                               # 場面ごとの読み直し
            self.assertFalse(ensure(pipe))
        self.assertEqual(pipe.calls, [(NAMES, {})])      # 引数は従来の呼び方と同じ(名前だけ)
        self.assertEqual((pipe.tokenizer, pipe.processor), first)

    def test_reads_when_either_is_missing(self):
        for have in ({"tokenizer": "T"}, {"processor": "P"}):
            pipe = FakePipe(**have)
            self.assertTrue(ensure(pipe), have)
            self.assertEqual(pipe.calls, [(NAMES, {})], have)

    def test_a_failed_read_is_tried_again(self):
        # load_components は部品の読み込みの失敗を飲み込む(部品は None のまま)。次の読み直しで、もう一度読む
        pipe = FakePipe(gives=(None, None))
        self.assertTrue(ensure(pipe))
        self.assertTrue(ensure(pipe))
        self.assertEqual(len(pipe.calls), 2)

    def test_a_pipe_without_the_attributes_is_read(self):
        pipe = SimpleNamespace(calls=[])
        pipe.load_components = lambda names=None, **kwargs: pipe.calls.append(list(names))
        self.assertTrue(ensure(pipe))
        self.assertEqual(pipe.calls, [NAMES])

    def test_zero_reads_every_time(self):
        pipe = FakePipe()
        with mock.patch.object(r, "H3_TOKENIZER_REUSE", False):
            for _ in range(3):
                self.assertTrue(ensure(pipe))
        self.assertEqual(pipe.calls, [(NAMES, {})] * 3)


class CallSites(unittest.TestCase):
    """量子化済みキャッシュから TE を読む 2 つの経路が、使い回す側を通ること。"""

    DIRECT = 'load_components(names=["tokenizer", "processor"])'

    def test_cached_loaders_go_through_the_helper(self):
        for func in (r.MiniMaxH3Runner._load_text_encoder_proj, r.MiniMaxH3Runner._load_te_from_prequant):
            code = "\n".join(line for line in inspect.getsource(func).splitlines() if not line.strip().startswith("#"))
            body = code.split('"""', 2)[-1]              # docstring は見ない
            self.assertIn("self._ensure_tokenizer_processor()", body, func.__name__)
            self.assertNotIn(self.DIRECT, body, func.__name__)

    def test_the_helper_is_the_only_direct_call(self):
        lines = [line for line in inspect.getsource(r).splitlines() if self.DIRECT in line and not line.strip().startswith("#")
                 and "`" not in line]
        self.assertEqual(len(lines), 1, lines)

    def test_nothing_takes_them_off_the_pipe(self):
        # 使い回しの前提: エンジンは tokenizer / processor をパイプから外さず、書き込みもしない
        src = inspect.getsource(r)
        for bad in ("_pipe.tokenizer = ", "_pipe.processor = ", "del self._pipe.tokenizer", "del self._pipe.processor",
                    "_pipe_ref.tokenizer = ", "_pipe_ref.processor = "):
            self.assertNotIn(bad, src, bad)


class Settings(unittest.TestCase):
    """設定ごとの読み込み(別プロセス。重みは読まない)。"""

    def run_case(self, code, **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith("H3_")}
        env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", H3_PROFILE="off")
        env.update(settings)
        result = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default(self):
        self.run_case("from core import runner as r\nassert r.H3_TOKENIZER_REUSE is True")

    def test_zero_is_the_previous_behaviour(self):
        self.run_case("from core import runner as r\nassert r.H3_TOKENIZER_REUSE is False", H3_TOKENIZER_REUSE="0")

    def test_other_values_keep_reuse(self):
        for value in ("1", "", "yes"):
            self.run_case("from core import runner as r\nassert r.H3_TOKENIZER_REUSE is True", H3_TOKENIZER_REUSE=value)


if __name__ == "__main__":
    unittest.main()
