"""VAE を捨てるときに、デコーダの流し役も片付けること(`_free_vaes` → `_release_vae_streamer`)の検査。重みは読まず、GPU も使わない。

映像 VAE のデコーダを流す構成(group 級で空き VRAM が少ないとき・file モード)は、ブロックを GPU へ流す役を VAE に付ける。
この役は、作ったときの VAE のブロックにフックを掛けて原本を持つ。スタジオが別のエンジンに VRAM を譲るとき
(`/api/admin/unload` → `unload_all`)に VAE だけ捨てて流し役を残すと、読み直した VAE には流し役が作られず、ブロックに重みが
届かないままデコードに入って、エンジンを起動し直すまで失敗し続ける。ここでは、VAE を捨てるときに流し役が片付くこと、
片付けるのが VAE を外す前であること、片付けに失敗しても古い流し役を残さないことを確かめる。

    python scripts/test_vae_streamer_unload.py
"""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # scripts/ から直接実行しても core を引けるように
os.environ.setdefault("H3_PROFILE", "off")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

from core import blockstream  # noqa: E402
from core import runner as r  # noqa: E402


class FakeStreamer:
    """流し役の代わり。片付けの回数と、そのとき VAE がまだ付いていたかを覚える。"""

    def __init__(self, runner, fail: bool = False):
        self.runner, self.fail = runner, fail
        self.released = 0
        self.vae_at_release = None

    def release(self) -> float:
        self.released += 1
        self.vae_at_release = self.runner._pipe.vae
        if self.fail:
            raise RuntimeError("release failed")
        return 4.5

    def describe(self) -> dict:
        return {"host": "file"}


def make_runner(streamer="fake", transient: bool = False, fail: bool = False):
    """重みを読まずに、VAE を読み込み済みの状態の runner を作る(__init__ は通さない)。"""
    runner = object.__new__(r.MiniMaxH3Runner)
    vae = SimpleNamespace(name="vae")
    runner._pipe = SimpleNamespace(vae=vae, audio_vae=SimpleNamespace(name="audio_vae"))
    runner._vae_loaded = True
    runner._vae_on_gpu = False
    runner._vae_gpu_parts = set()
    runner._vae_pin_map = {}
    runner._decode_vae = None
    runner._decode_audio_vae = None
    if streamer == "fake":
        runner._vae_streamer = FakeStreamer(runner, fail=fail)
        runner._vae_streamer_transient = transient
    return runner, vae


class FreeVaesReleasesTheDecoderStreamer(unittest.TestCase):
    def test_a_kept_streamer_is_released_before_the_vae_is_dropped(self):
        runner, vae = make_runner()
        streamer = runner._vae_streamer
        runner._free_vaes()
        self.assertEqual(streamer.released, 1)
        self.assertIs(streamer.vae_at_release, vae)          # フックを外すのは、VAE がまだ付いている間
        self.assertIsNone(runner._vae_streamer)              # 読み直した VAE では、流し役が作り直される
        self.assertFalse(runner._vae_streamer_transient)
        self.assertIsNone(runner._pipe.vae)
        self.assertIsNone(runner._pipe.audio_vae)
        self.assertFalse(runner._vae_loaded)

    def test_a_transient_streamer_left_by_a_failed_decode_is_released_too(self):
        runner, _ = make_runner(transient=True)
        streamer = runner._vae_streamer
        runner._free_vaes()
        self.assertEqual(streamer.released, 1)
        self.assertIsNone(runner._vae_streamer)
        self.assertFalse(runner._vae_streamer_transient)

    def test_a_failing_release_still_drops_the_streamer_and_the_vae(self):
        runner, _ = make_runner(fail=True)
        streamer = runner._vae_streamer
        with self.assertLogs("minimax_h3.runner", level="ERROR"):
            runner._free_vaes()
        self.assertEqual(streamer.released, 1)
        self.assertIsNone(runner._vae_streamer)
        self.assertIsNone(runner._pipe.vae)
        self.assertFalse(runner._vae_loaded)

    def test_without_a_streamer_nothing_happens(self):
        runner, _ = make_runner(streamer=None)
        runner._release_vae_streamer("test")                 # 属性が無くても落ちない
        runner._free_vaes()
        self.assertIsNone(getattr(runner, "_vae_streamer", None))
        self.assertIsNone(runner._pipe.vae)

    def test_when_the_vae_is_not_loaded_nothing_is_touched(self):
        runner, vae = make_runner()
        runner._vae_loaded = False
        streamer = runner._vae_streamer
        runner._free_vaes()
        self.assertEqual(streamer.released, 0)
        self.assertIs(runner._pipe.vae, vae)

    def test_unload_all_goes_through_free_vaes(self):
        import inspect

        self.assertIn("self._free_vaes()", inspect.getsource(r.MiniMaxH3Runner.unload_all))
        self.assertIn("self._release_vae_streamer(", inspect.getsource(r.MiniMaxH3Runner._free_vaes))


class FakeBlockStreamer:
    """core.blockstream.BlockStreamer の代わり(ピン留めも CUDA も使わない)。どのブロックに付いたかだけ覚える。"""

    made: list = []

    def __init__(self, blocks, device, window=2, root=None, pin=True):
        self.blocks, self.root = blocks, root
        self.released = 0
        FakeBlockStreamer.made.append(self)

    def release(self) -> float:
        self.released += 1
        return 4.5

    def describe(self) -> dict:
        return {"blocks": len(self.blocks)}


def tiny_vae() -> torch.nn.Module:
    """デコーダにブロックの並びを持つ、小さな VAE の代わり。"""
    vae = torch.nn.Module()
    vae.decoder = torch.nn.Module()
    vae.decoder.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
    vae.decoder.proj_out = torch.nn.Linear(2, 2)
    vae.encoder = torch.nn.Linear(2, 2)
    return vae


class AReloadedVaeGetsItsOwnStreamer(unittest.TestCase):
    """file モードではない構成(`_vae_stream_move` が流し役を作って持ち続ける)で、外して読み直す流れを通す。"""

    def setUp(self):
        FakeBlockStreamer.made = []
        self.assertFalse(r.H3_LOWVRAM_GROUP)      # この検査の環境では file モードにならない(= `_vae_stream_move` が作る側)

    def load(self, runner) -> torch.nn.Module:
        vae = tiny_vae()
        runner._pipe.vae, runner._pipe.audio_vae = vae, torch.nn.Linear(2, 2)
        runner._vae_loaded = True
        return vae

    def test_unload_then_reload_streams_the_new_blocks(self):
        runner, _ = make_runner(streamer=None)
        first = self.load(runner)
        with mock.patch.object(blockstream, "BlockStreamer", FakeBlockStreamer):
            runner._vae_stream_move(r.CPU)
            kept = runner._vae_streamer
            self.assertIs(kept.blocks, first.decoder.transformer_blocks)
            runner._vae_stream_move(r.CPU)
            self.assertIs(runner._vae_streamer, kept)        # VAE が同じ間は、作り直さない(従来どおり)

            runner._free_vaes()                               # /api/admin/unload → unload_all の VAE の分
            self.assertEqual(kept.released, 1)
            self.assertIsNone(runner._vae_streamer)

            second = self.load(runner)                        # 次の生成で読み直した VAE
            runner._vae_stream_move(r.CPU)
            fresh = runner._vae_streamer
            self.assertIsNot(fresh, kept)
            self.assertIs(fresh.blocks, second.decoder.transformer_blocks)
            self.assertIs(fresh.root, second.decoder)
            self.assertEqual(len(FakeBlockStreamer.made), 2)
            self.assertEqual(fresh.released, 0)


if __name__ == "__main__":
    unittest.main()
