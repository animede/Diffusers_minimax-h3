"""タイルをまとめるデコード(H3_VAE_TILE_BATCH)の検査。重みは読まず、GPU も使わない(小さな乱数の VAE を CPU で通す)。

file モードのデコードは、デコーダのブロックをタイルの数だけ GPU へ送り直す。RAM 16GB の PC では、RAM の空きが少ない回に
毎回ディスクから読み直しになり、デコードが 2 倍かかっていた(2026-12-15、RTX 4060 Laptop 8GB)。タイルを何個かまとめて
1 回で通すと、送り直す回数が減る。ここでは、まとめても出力が同じこと、個数と常駐ブロック数の決め方、設定の扱いを確かめる。"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # scripts/ から直接実行しても core を引けるように
os.environ["H3_VAE_TILE_BATCH"] = "auto"            # 既定の設定で確かめる(外から 0 が入っていると差し替えが入らない)
os.environ.setdefault("H3_PROFILE", "off")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3  # noqa: E402

from core import runner as r  # noqa: E402

PER_BLOCK = 4.5 / 36


def tiny_vae(tile: int = 32, overlap: int = 16) -> AutoencoderKLMiniMaxH3:
    """乱数で初期化した小さな VAE(デコーダ 2 層)。タイルは 32px(潜在 2 マス)、重なりは 16px。"""
    torch.manual_seed(0)
    vae = AutoencoderKLMiniMaxH3(
        latent_channels=4, block_out_channels=(8,) * 6, layers_per_block=1, norm_num_groups=4, decoder_num_layers=2,
        decoder_num_attention_heads=2, decoder_attention_head_dim=16, decoder_num_register_tokens=2,
        latents_mean=(0.0,) * 4, latents_std=(1.0,) * 4).eval()
    vae.tile_sample_min_height = vae.tile_sample_min_width = tile
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = overlap
    return vae


def count_forwards(vae) -> list:
    """デコーダを通した回ごとの、まとめた試料の数を記録するリスト。"""
    sizes = []
    vae.decoder.register_forward_hook(lambda module, args, output: sizes.append(int(args[0].shape[0])))
    return sizes


def sent(tiles: int, plan: tuple) -> int:
    """1 クリップで GPU へ送るブロックの数(通す回数 × 流すブロック数)。"""
    k, b = plan
    return -(-tiles // b) * (36 - k)


class Plan(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual((r.H3_VAE_TILE_BATCH_MAX, r.VAE_TILE_ACT_GIB), (4, 0.2))
        self.assertEqual(r.H3_VAE_TILE_BATCH_RELIEF_GB, 1.5 if sys.platform == "win32" else 0.0)

    def test_measured_cases(self):
        # RTX 4060 Laptop 8GB(Windows の余裕 2.5GiB): 768x448 は 8 タイル。常駐に回せるのは 0.72GiB(従来は 5 ブロック)
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 0.72, PER_BLOCK), (0, 4))         # 56 回 → 14 回(8 回 × 31 → 2 回 × 36 ブロック)
        # 同じ PC の続きの場面(従来は 3 ブロック): 3 個ずつ
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 0.4, PER_BLOCK), (0, 3))
        # 同じ PC の 768x768(16 タイル、従来は 16 ブロック常駐): 4 個ずつにして、常駐は 11
        self.assertEqual(r.plan_vae_tile_batch(16, 36, 2.08, PER_BLOCK), (11, 4))
        # 512x512(9 タイル): 3 個ずつ 3 回の方が、4 個ずつ 3 回より常駐を残せる
        self.assertEqual(r.plan_vae_tile_batch(9, 36, 0.84, PER_BLOCK), (3, 3))
        # 8GB 相当に絞った模擬(従来は 12 ブロック常駐)
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 1.5, PER_BLOCK), (7, 4))
        # 上限を 8 にすると、1 クリップを 1 回で通す(H3_VAE_TILE_BATCH_MAX=8)
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 1.5, PER_BLOCK, max_batch=8), (0, 8))

    def test_windows_relief_keeps_four_at_the_border(self):
        # 2026-12-19、RTX 4060 Laptop(Windows の余裕 2.5GiB)の MV: デコード前の空き 3.8 / 4.0 / 4.2GiB は、常駐に回せる量が
        # 0.15 / 0.3 / 0.5 前後(空き − 活性 0.5 − 出力 0.6〜0.8 − 余裕 2.5)。食い込みなしでは 1・2・3 個ずつに割れていた
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 0.15, PER_BLOCK, batch_relief_gib=0), (1, 1))
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 0.3, PER_BLOCK, batch_relief_gib=0), (0, 2))
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 0.5, PER_BLOCK, batch_relief_gib=0), (0, 3))
        # まとめの判定だけ余裕に 1.5GiB 食い込めば、どれも 4 個ずつ(常駐ブロックは、食い込んだ分では増やさない)
        for gib in (0.15, 0.3, 0.5):
            k, b = r.plan_vae_tile_batch(8, 36, gib, PER_BLOCK, batch_relief_gib=1.5)
            self.assertEqual(b, 4, gib)
            self.assertLessEqual(k * PER_BLOCK, gib + 1e-9, gib)
        # 余裕まで使い切るような空きでは、まとめない
        self.assertEqual(r.plan_vae_tile_batch(8, 36, -2.0, PER_BLOCK, batch_relief_gib=1.5), (0, 1))
        self.assertEqual(r.plan_vae_tile_batch(8, 36, -1.0, PER_BLOCK, batch_relief_gib=1.5), (0, 3))

    def test_relief_never_adds_resident_blocks(self):
        for tiles in (2, 8, 9, 16):
            for tenths in range(-20, 60):
                gib = tenths / 10
                k, b = r.plan_vae_tile_batch(tiles, 36, gib, PER_BLOCK, batch_relief_gib=1.5)
                self.assertLessEqual(k * PER_BLOCK, max(gib, 0) + 1e-9, (tiles, gib))
                if b > 1:                                     # まとめるときだけ、食い込んでよい分の中に収める
                    self.assertLessEqual(k * PER_BLOCK + (b - 1) * r.VAE_TILE_ACT_GIB, gib + 1.5 + 1e-9, (tiles, gib))

    def test_keeps_one_at_a_time_when_the_decoder_fits(self):
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 5.0, PER_BLOCK), (36, 1))        # 置き切れるなら、まとめない
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 4.4, PER_BLOCK), (35, 1))        # ほぼ置き切れるときも
        self.assertEqual(r.plan_vae_tile_batch(1, 36, 0.6, PER_BLOCK), (4, 1))         # タイルが 1 個
        self.assertEqual(r.plan_vae_tile_batch(8, 36, -1.0, PER_BLOCK), (0, 1))        # VRAM に余りが無い

    def test_off_is_the_previous_formula(self):
        for tenths in range(-20, 60):
            gib = tenths / 10
            expected = min(36, max(0, int(gib / PER_BLOCK)))
            for setting in ("0", "1"):
                self.assertEqual(r.plan_vae_tile_batch(8, 36, gib, PER_BLOCK, setting), (expected, 1), (gib, setting))

    def test_auto_stays_inside_the_vram_it_was_given(self):
        for max_batch in (4, 8):
            for tiles in (2, 4, 6, 8, 9, 15, 16):
                for tenths in range(0, 60):
                    gib = tenths / 10
                    k, b = r.plan_vae_tile_batch(tiles, 36, gib, PER_BLOCK, max_batch=max_batch)
                    self.assertLessEqual(k * PER_BLOCK + (b - 1) * r.VAE_TILE_ACT_GIB, gib + 1e-9, (tiles, gib))
                    self.assertLessEqual(b, min(tiles, max_batch), (tiles, gib))
                    # 1 個ずつより多く送ることはない
                    self.assertLessEqual(sent(tiles, (k, b)), sent(tiles, r.plan_vae_tile_batch(tiles, 36, gib, PER_BLOCK, "0")))

    def test_prefers_the_smaller_batch_on_a_tie(self):
        # 6 タイル: 1 個ずつ(6 回 × 12 ブロック)・2 個ずつ(3 回 × 24)・3 個ずつ(2 回 × 36)が同じ量になる条件では、1 個ずつのまま
        k, b = r.plan_vae_tile_batch(6, 36, 3.0, PER_BLOCK, max_batch=3, tile_act_gib=1.5)
        self.assertEqual((k, b), (24, 1))
        self.assertEqual({sent(6, (24, 1)), sent(6, (12, 2)), sent(6, (0, 3))}, {72})

    def test_fixed_count(self):
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 0.72, PER_BLOCK, "4"), (0, 4))
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 1.0, PER_BLOCK, "4"), (3, 4))    # 3 個ぶん 0.6GiB を引いた残りが常駐
        self.assertEqual(r.plan_vae_tile_batch(8, 36, 0.3, PER_BLOCK, "8"), (0, 8))    # 入らなくても個数は守る(常駐を 0 に。上限も見ない)
        self.assertEqual(r.plan_vae_tile_batch(4, 36, 4.7, PER_BLOCK, "8"), (32, 4))   # タイルの数より多くはまとめない(4.7 − 0.6 = 4.1GiB)

    def test_cap(self):
        self.assertEqual(r.plan_vae_tile_batch(16, 36, 2.08, PER_BLOCK, max_batch=8), (5, 8))
        self.assertEqual(r.plan_vae_tile_batch(16, 36, 2.08, PER_BLOCK, max_batch=1), (16, 1))


class DecodeClip(unittest.TestCase):
    def setUp(self):
        self.vae = tiny_vae()
        self.forwards = count_forwards(self.vae)
        self.original = AutoencoderKLMiniMaxH3._decode_clip._h3_tile_batch_original

    def decode(self, z, n=None):
        if n is None:
            self.vae.__dict__.pop("_h3_tile_batch", None)
        else:
            self.vae._h3_tile_batch = n
        self.forwards.clear()
        with torch.no_grad():
            return self.vae._decode_clip(z)

    def test_the_patch_is_in_and_the_source_is_the_verified_version(self):
        self.assertTrue(getattr(AutoencoderKLMiniMaxH3._decode_clip, "_h3_tile_batch_patched", False))
        self.assertEqual(r._function_source_sha(self.original), r._VAE_DECODE_CLIP_SHA)
        self.assertEqual(r._VAE_TILE_BATCH_ACTIVE, "auto")
        self.assertTrue(r._patch_vae_tile_batch_decode())          # 2 度呼んでも重ねない
        self.assertIs(AutoencoderKLMiniMaxH3._decode_clip._h3_tile_batch_original, self.original)

    def test_without_a_count_it_is_the_original(self):
        z = torch.randn(1, 4, 2, 5, 7)
        with torch.no_grad():
            reference = self.original(self.vae, z)
        self.forwards.clear()
        for n in (None, 0, 1):
            out = self.decode(z, n)
            self.assertTrue(torch.equal(out, reference), n)
            self.assertEqual(self.forwards, [1] * 24, n)            # 4 x 6 タイルを 1 個ずつ

    def test_batched_output_matches(self):
        z = torch.randn(1, 4, 2, 5, 7)
        reference = self.decode(z)
        for n, expected in ((2, [2] * 12), (3, [3] * 8), (5, [5, 5, 5, 5, 4]), (8, [8, 8, 8]), (100, [24])):
            out = self.decode(z, n)
            self.assertEqual(self.forwards, expected, n)
            self.assertEqual(out.shape, reference.shape)
            self.assertTrue(torch.allclose(out, reference, atol=1e-5), (n, float((out - reference).abs().max())))

    def test_several_videos_at_once(self):
        z = torch.randn(2, 4, 2, 5, 5)                                # 動画 2 本、4 x 4 タイル
        reference = self.decode(z)
        self.assertEqual(self.forwards, [2] * 16)
        out = self.decode(z, 4)
        self.assertEqual(self.forwards, [8] * 4)                      # 4 タイル × 2 本を 1 回で
        self.assertTrue(torch.allclose(out, reference, atol=1e-5))
        self.assertFalse(torch.allclose(out[0], out[1], atol=1e-3))   # 2 本が入れ替わったり混ざったりしていない

    def test_one_tile_or_no_tiling_goes_to_the_original(self):
        small = torch.randn(1, 4, 2, 2, 2)                            # 32px = タイル 1 個
        reference = self.decode(small)
        self.assertTrue(torch.equal(self.decode(small, 8), reference))
        self.assertEqual(self.forwards, [1])
        z = torch.randn(1, 4, 2, 5, 7)
        self.vae.use_tiling = False
        reference = self.decode(z)
        self.assertTrue(torch.equal(self.decode(z, 8), reference))
        self.assertEqual(self.forwards, [1])

    def test_tiles_per_clip(self):
        vae = tiny_vae(tile=256, overlap=64)                          # 本物と同じ切り方
        for (height, width), tiles in (((448, 768), 8), ((512, 512), 9), ((448, 448), 4), ((768, 768), 16),
                                       ((576, 1024), 15), ((256, 256), 1)):
            self.assertEqual(r.vae_tiles_per_clip(vae, (1, 4, 8, height // 16, width // 16)), tiles, (height, width))
        vae.use_tiling = False
        self.assertEqual(r.vae_tiles_per_clip(vae, (1, 4, 8, 28, 48)), 1)
        self.assertEqual(r.vae_tiles_per_clip(object(), (1, 4, 8, 28, 48)), 1)      # 数えられなければ 1


class Settings(unittest.TestCase):
    """設定ごとの読み込み(別プロセス。重みは読まない)。"""

    def run_case(self, code, expect_ok=True, **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith("H3_")}
        env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", H3_PROFILE="off")
        env.update(settings)
        result = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode == 0, expect_ok, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_zero_leaves_diffusers_untouched(self):
        for value in ("0", "1"):
            self.run_case("""
from core import runner as r
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3 as V
assert not getattr(V._decode_clip, "_h3_tile_batch_patched", False), "差し替えが入っている"
assert r._VAE_TILE_BATCH_ACTIVE == "0" and r._VAE_TILE_BATCH_DEFAULT == 1
assert r._function_source_sha(V._decode_clip) == r._VAE_DECODE_CLIP_SHA
""", H3_VAE_TILE_BATCH=value)

    def test_default_is_auto(self):
        self.run_case("""
from core import runner as r
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3 as V
assert r.H3_VAE_TILE_BATCH == "auto" and r._VAE_TILE_BATCH_ACTIVE == "auto" and r._VAE_TILE_BATCH_DEFAULT == 1
assert r.H3_VAE_TILE_BATCH_MAX == 4
assert getattr(V._decode_clip, "_h3_tile_batch_patched", False)
""")

    def test_fixed_count_applies_to_every_vae(self):
        self.run_case("""
from core import runner as r
assert r._VAE_TILE_BATCH_ACTIVE == "4" and r._VAE_TILE_BATCH_DEFAULT == 4
""", H3_VAE_TILE_BATCH="4")

    def test_bad_value_is_rejected(self):
        out = self.run_case("from core import runner", expect_ok=False, H3_VAE_TILE_BATCH="many")
        self.assertIn("H3_VAE_TILE_BATCH must be 'auto' or a non-negative integer", out)


if __name__ == "__main__":
    unittest.main()
