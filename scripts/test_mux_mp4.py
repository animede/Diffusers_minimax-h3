"""生成した動画の保存(core/runner.py の _mux_mp4)の検査。CPU だけで動き、重みは読まない。

    python scripts/test_mux_mp4.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # scripts/ から直接実行しても core を引けるように
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import av  # noqa: E402
import numpy as np  # noqa: E402

from core import runner  # noqa: E402

RATE = 44100


def picture(n, h, w):
    """なめらかなむらを、横へゆっくり動かす。ざらついた模様や速い動きでは、帯の段差が埋もれて見つからない。"""
    size = (h, w + 2 * n)
    fy, fx = np.fft.fftfreq(size[0])[:, None], np.fft.rfftfreq(size[1])[None]
    a = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(0).normal(size=size)) * np.exp(-2 * (np.pi * 6) ** 2 * (fy ** 2 + fx ** 2)), size)
    a = np.clip(100 + 40 * a / a.std(), 0, 255).astype(np.uint8)
    return np.stack([np.repeat(a[:, 2 * i:2 * i + w, None], 3, 2) for i in range(n)])


def luma(path):
    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="yuv420p")[:f.height] for f in c.decode(video=0)]).astype(np.float32)


def step(g, rows):
    """行の境目の段差(両側の傾きで説明できる分を除く)。"""
    return float(np.mean([np.abs((g[:, r] - g[:, r - 1]) - .5 * ((g[:, r - 1] - g[:, r - 2]) + (g[:, r + 1] - g[:, r]))).mean() for r in rows]))


class MuxTest(unittest.TestCase):
    def save(self, frames, seconds=None, mute=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "a.mp4"
        n = int(RATE * (seconds or len(frames) / 24))
        audio = np.stack([np.sin(np.arange(n) * 2 * np.pi * 440 / RATE)] * 2).astype(np.float32) * .3
        runner._mux_mp4(frames, audio, RATE, 24, path, mute=mute)
        return path

    def test_no_bands(self):
        for h, w in ((448, 768), (768, 768)):
            path = self.save(picture(24, h, w))
            self.assertTrue(b"sliced_threads=0" in path.read_bytes(), "x264 が 1 コマを帯に分けている")      # x264 が書き残す設定
            g = luma(path)
            at, other = step(g, range(64, h - 2, 64)), step(g, range(40, h - 2, 64))
            self.assertLess(at, other * 1.08, f"{w}x{h}: 64 行ごとの段差 {at:.2f}、ほかの行 {other:.2f}")      # 帯に分けると 1.24〜1.28 倍

    def test_frames_and_sound(self):
        for n in (1, 5, 22, 124):      # 静止画の 5 / 22 コマと、5 秒の動画
            path = self.save(picture(n, 256, 256))
            with av.open(str(path)) as c:
                v, a = c.streams.video[0], c.streams.audio[0]
                self.assertEqual((v.width, v.height, float(v.average_rate)), (256, 256, 24.0))
                self.assertEqual(a.rate, RATE)
                pts = [f.pts * v.time_base for f in c.decode(video=0)]
            self.assertEqual(len(pts), n)
            self.assertEqual([round(float(t - pts[0]) * 24) for t in pts], list(range(n)))      # 抜けも入れ替わりも無い

    def test_mute(self):
        with av.open(str(self.save(picture(8, 256, 256), mute=True))) as c:
            self.assertEqual(len(c.streams.audio), 0)


if __name__ == "__main__":
    unittest.main()
