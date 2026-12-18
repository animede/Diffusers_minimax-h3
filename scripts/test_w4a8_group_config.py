"""Guard-only tests: import configuration but never load model weights."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # scripts/ から直接実行しても core を引けるように


class W4A8GroupGuards(unittest.TestCase):
    def run_case(self, code, **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith("H3_")}
        env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", H3_PROFILE="off")
        env.update(settings)
        result = subprocess.run([sys.executable, "-c", code], env=env,
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_lite_profile_enables_the_w4a8_file_path(self):
        """H3_PROFILE=lite は名前でだけ選べ、W4A8 を file で流す組を入れる(明示した変数は上書きしない)。"""
        self.run_case("""
from core import profile
env = profile.NAMED_TIERS["lite"]()
assert env["H3_PRUNED_QUANT"] == "ck-w4a8" and env["H3_GROUP_STREAM_HOST"] == "file" and env["H3_LEAN_BLOCK"] == "0"
assert "lite" not in {n for n, _, _ in profile.TIERS}       # 総 VRAM からは選ばれない
from core import runner as r
assert r.H3_W4A8_GROUP_EXPERIMENT and r.H3_PRUNED and r.H3_GROUP_STREAM_HOST == "file", "lite の級が runner に入っていない"
assert r.H3_FF_CHUNK == 2048, "明示した H3_FF_CHUNK が上書きされた"
""", H3_PROFILE="lite", H3_FF_CHUNK="2048")

    def test_lite_profile_reuses_the_reference_image_encode(self):
        """2026-12-16: lite は参照画像の VAE エンコードを使い回す(MV は全場面で同じ画像)。明示した 0 は上書きしない。
        ほかの級の既定は変えない。"""
        self.run_case("""
from core import profile
assert profile.NAMED_TIERS["lite"]()["H3_REF_LATENT_CACHE"] == "1"
assert all("H3_REF_LATENT_CACHE" not in env for _, _, env in profile.TIERS)
assert "H3_REF_LATENT_CACHE" not in profile.NAMED_TIERS["w4a8"]()
from core import runner as r
assert r.H3_REF_LATENT_CACHE is True, "lite の級の使い回しが runner に入っていない"
""", H3_PROFILE="lite")
        self.run_case("from core import runner as r; assert r.H3_REF_LATENT_CACHE is False, '明示した 0 が上書きされた'",
                      H3_PROFILE="lite", H3_REF_LATENT_CACHE="0")
        self.run_case("from core import runner as r; assert r.H3_REF_LATENT_CACHE is False")

    def test_lite_profile_speeds_up_denoise(self):
        """2026-12-19: lite は FF 分割 4096 + LoRA の融合(2)が既定。明示した値は上書きしない。ほかの級の既定は変えない。"""
        self.run_case("""
from core import profile
env = profile.NAMED_TIERS["lite"]()
assert env["H3_FF_CHUNK"] == "4096" and env["H3_LORA_FUSE"] == "2"
assert all("H3_LORA_FUSE" not in e for _, _, e in profile.TIERS) and "H3_LORA_FUSE" not in profile.NAMED_TIERS["w4a8"]()
from core import runner as r
assert r.H3_FF_CHUNK == 4096 and r.H3_LORA_FUSE == 2, "lite の級の既定が runner に入っていない"
""", H3_PROFILE="lite")
        self.run_case("from core import runner as r; assert r.H3_LORA_FUSE == 0, '明示した 0 が上書きされた'",
                      H3_PROFILE="lite", H3_LORA_FUSE="0")

    def test_default_keeps_experiment_disabled(self):
        self.run_case("from core import runner as r; assert not r.H3_W4A8_GROUP_EXPERIMENT")

    def test_pruned_group_still_needs_opt_in(self):
        self.run_case("""
try:
    from core import runner
except RuntimeError as exc:
    assert 'H3_LOWVRAM=group' in str(exc), str(exc)
else:
    raise AssertionError('pruned group unexpectedly enabled')
""", H3_PRUNED="1", H3_PRUNED_QUANT="ck-w4a8", H3_TRANSFORMER_QUANT="ck-w4a8",
            H3_LOWVRAM="group")

    def test_reference_route_reaches_the_w4a8_cache_check(self):
        """2026-11-30: ref2va も同じ経路。file モードでは RAM ガードを通らず、transformer_ref の W4A8 キャッシュが
        無ければ(重みを読む前に)FileNotFoundError で止まる。"""
        import tempfile

        with tempfile.TemporaryDirectory() as empty:
            self.run_case("""
from core import runner as r
obj = object.__new__(r.MiniMaxH3Runner)
obj._transformer_ref_loaded = False
try:
    obj._ensure_transformer_ref_group()
except FileNotFoundError as exc:
    assert 'transformer_ref' in str(exc) and 'W4A8' in str(exc), str(exc)
else:
    raise AssertionError('reference route did not reach the cache check')
""", H3_PRUNED="1", H3_PRUNED_QUANT="ck-w4a8", H3_TRANSFORMER_QUANT="ck-w4a8",
                H3_LOWVRAM="group", H3_W4A8_GROUP_EXPERIMENT="1", H3_GROUP_STREAM="own",
                H3_GROUP_STREAM_HOST="file", H3_GROUP_STREAM_UNITS="block", H3_LEAN_BLOCK="0",
                H3_TRANSFORMER_PREQUANT_DIR=empty)


class W4A8FileStreamingPieces(unittest.TestCase):
    """file モードの部品(キャッシュの safetensors 変換、LoRA で巻かれたバッファの名前解決)。モデルは読まない。"""

    def test_cache_round_trips_through_safetensors(self):
        import tempfile

        import torch
        from safetensors import safe_open

        from core import pruned

        base = torch.arange(32, dtype=torch.float32)
        sd = {
            "transformer_blocks.0.attn.to_q.qdata": torch.randint(-128, 127, (8, 16), dtype=torch.int8),
            "transformer_blocks.0.attn.to_q.s_rel": torch.randn(8, 2).to(torch.float8_e4m3fn),
            "transformer_blocks.0.attn.to_q.s_channel": torch.randn(8),
            "transformer_blocks.0.attn.to_q.codebook": torch.randn(16),
            "transformer_blocks.0.norm1.weight": torch.randn(16).to(torch.bfloat16),
            "transformer_blocks.0.adaln_proj.folded_bias": base[:16],      # ストレージを共有する view
            "time_embedder.table": base[16:],
            "noncontig": torch.randn(4, 6).t(),
        }
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "x.safetensors"
            n = pruned.convert_state_dict_to_safetensors(sd, dst, metadata={"format": "pt"})
            self.assertEqual(n, len(sd))
            self.assertFalse(dst.with_name(dst.name + ".tmp").exists())
            with safe_open(str(dst), framework="pt", device="cpu") as f:
                self.assertEqual(f.metadata(), {"format": "pt"})
                for k, v in sd.items():
                    got = f.get_tensor(k)
                    self.assertEqual(got.dtype, v.dtype, k)
                    self.assertTrue(torch.equal(got.view(torch.uint8), v.contiguous().view(torch.uint8)), k)
        with self.assertRaises(TypeError):
            pruned.convert_state_dict_to_safetensors({"a": 1}, Path("/nonexistent/x.safetensors"))

    def test_kijai_refiner_dequantize_undoes_convrot(self):
        """ref2va 版 refiner の int8 + ConvRot 回転済みの重みを、逆量子化 + Hadamard で元の空間に戻せる。"""
        import importlib.util

        import torch

        from core import pruned
        try:
            snapshot = pruned.pruned_snapshot_dir("multimodalart/MiniMax-H3-Pruned", weights=False)
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"pruned の remote code が無い: {exc}")
        mod = pruned.load_pruned_module(snapshot)
        spec = importlib.util.spec_from_file_location("convert_kijai_w4a8", Path(__file__).with_name("convert_kijai_w4a8.py"))
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        torch.manual_seed(0)
        w = torch.randn(64, 512, dtype=torch.float32)                      # [out, in], in は group 256 の倍数
        rotated = mod._rotate(w, 256)                                      # Kijai と同じ: W <- W @ blockdiag(H)
        scale = rotated.abs().amax(dim=1, keepdim=True) / 127
        q = torch.round(rotated / scale).clamp(-127, 127).to(torch.int8)
        back = conv.dequantize_rotated_int8(q, scale, 256, mod._hadamard).to(torch.float32)
        corr = torch.corrcoef(torch.stack([w.flatten(), back.flatten()]))[0, 1]
        self.assertGreater(float(corr), 0.999)
        self.assertLess(float((w - back).abs().max()), 0.1)
        # 回転を戻さないと元の空間ではない(以前の失敗の再現: 相関がほぼ 0)
        naive = (q.to(torch.float32) * scale)
        self.assertLess(abs(float(torch.corrcoef(torch.stack([w.flatten(), naive.flatten()]))[0, 1])), 0.2)

    def test_streaming_safetensors_writer_matches_safe_open(self):
        import importlib.util
        import tempfile

        import torch
        from safetensors import safe_open

        spec = importlib.util.spec_from_file_location("convert_kijai_w4a8", Path(__file__).with_name("convert_kijai_w4a8.py"))
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        tensors = {"a.qdata": torch.randint(-128, 127, (6, 8), dtype=torch.int8), "a.s_rel": torch.randn(6, 1).to(torch.float8_e4m3fn),
                   "b.weight": torch.randn(3, 5).to(torch.bfloat16), "c": torch.arange(7, dtype=torch.float32)}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.safetensors"
            conv.write_safetensors_streaming([(k, (lambda v=v: v)) for k, v in tensors.items()], out, {"format": "pt"})
            with safe_open(str(out), framework="pt", device="cpu") as f:
                self.assertEqual(f.metadata(), {"format": "pt"})
                self.assertEqual(set(f.keys()), set(tensors))
                for k, v in tensors.items():
                    self.assertTrue(torch.equal(f.get_tensor(k).view(torch.uint8), v.view(torch.uint8)), k)

    def test_comfy_vae_key_mapping(self):
        """ComfyUI 形式の映像 VAE の鍵 → diffusers の鍵。融合 QKV はヘッドごとの交互配置、FFN の w1 は半分入れ替え。"""
        import importlib.util

        import torch

        spec = importlib.util.spec_from_file_location("convert_comfy_vae_fp16", Path(__file__).with_name("convert_comfy_vae_fp16.py"))
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        self.assertEqual(conv.map_key("decoder.x_embedder.weight"), "decoder.proj_in.weight")
        self.assertEqual(conv.map_key("encoder.down.1.block.0.nin_shortcut.weight"), "encoder.down_blocks.1.resnets.0.conv_shortcut.weight")
        self.assertEqual(conv.map_key("encoder.down.2.downsample.conv.bias"), "encoder.down_blocks.2.downsamplers.0.conv.bias")
        self.assertEqual(conv.map_key("decoder.transformer_blocks.3.attn.to_out.weight"), "decoder.transformer_blocks.3.attn.to_out.0.weight")
        self.assertEqual(conv.map_key("decoder.transformer_blocks.3.ff.w1.bias"), "decoder.transformer_blocks.3.ff.net.0.proj.bias")
        self.assertEqual(conv.map_key("decoder.transformer_blocks.3.ff.w2.weight"), "decoder.transformer_blocks.3.ff.net.2.weight")
        self.assertEqual(conv.map_key("decoder.transformer_blocks.3.norm1.weight"), "decoder.transformer_blocks.3.norm1.weight")
        self.assertIsNone(conv.map_key("decoder.mask_token"))
        self.assertIsNone(conv.map_key("latents_mean"))
        heads, hd, din = 4, 8, 16
        q, k, v = torch.randn(3, heads * hd, din)
        fused = torch.stack([q.view(heads, hd, din), k.view(heads, hd, din), v.view(heads, hd, din)], dim=1).reshape(3 * heads * hd, din)
        sq, sk, sv = conv.split_qkv(fused, heads, hd)
        self.assertTrue(torch.equal(sq, q) and torch.equal(sk, k) and torch.equal(sv, v))
        b = torch.arange(6.0)
        self.assertEqual(conv.swap_halves(b).tolist(), [3.0, 4.0, 5.0, 0.0, 1.0, 2.0])

    def test_vae_source_dtype_detection(self):
        import tempfile

        import torch
        from safetensors.torch import save_file

        from core import vaecache

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertFalse(vaecache.source_is_fp16(d))                                   # シャード無し
            save_file({"decoder.transformer_blocks.0.attn.weight": torch.zeros(2, 2, dtype=torch.float16),
                       "encoder.conv_in.weight": torch.zeros(2, dtype=torch.float32)}, str(d / "a.safetensors"))
            save_file({"decoder.transformer_blocks.1.attn.weight": torch.zeros(2, 2, dtype=torch.float16)}, str(d / "b.safetensors"))
            self.assertTrue(vaecache.source_is_fp16(d))                                    # ブロックは全部 F16(他は問わない)
            self.assertEqual([p.name for p in vaecache.shard_files(d)], ["a.safetensors", "b.safetensors"])
            save_file({"decoder.transformer_blocks.2.ff.weight": torch.zeros(2, dtype=torch.float32)}, str(d / "c.safetensors"))
            self.assertFalse(vaecache.source_is_fp16(d))                                   # fp32 のブロックが混ざる

    def test_slot_names_strip_base_for_buffers(self):
        """turbo LoRA の wrapper(`.base`)の内側にあるバッファ(CKW4A8Linear の qdata など)もファイル側の名前で引ける。"""
        import torch

        from core import filestream
        from core.blockstream import collect_slots

        class _TurboLoRALinear(torch.nn.Module):     # 名前で判定されるので runner のクラスと同名にする
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.register_buffer("lora_a", torch.zeros(2, 4), persistent=False)

        inner = torch.nn.Linear(4, 3, bias=True)
        inner.register_buffer("qdata", torch.zeros(3, 2, dtype=torch.int8))
        block = torch.nn.Module()
        block.to_q = _TurboLoRALinear(inner)
        names = filestream.slot_names(block, "transformer_blocks.0.")
        slots = collect_slots(block)
        self.assertEqual(len(names), len(slots))
        self.assertIn("transformer_blocks.0.to_q.weight", names)
        self.assertIn("transformer_blocks.0.to_q.bias", names)
        self.assertIn("transformer_blocks.0.to_q.qdata", names)
        self.assertIn("transformer_blocks.0.to_q.lora_a", names)      # wrapper 自身のバッファは変えない
        self.assertNotIn("transformer_blocks.0.to_q.base.qdata", names)


if __name__ == "__main__":
    unittest.main()
