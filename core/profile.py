"""H3_PROFILE: 計算用 GPU の総 VRAM から主プロファイル(環境変数一式)を自動で選ぶ。

core/runner.py が `os.environ.get("H3_...")` を読み始める**前**に `apply()` を呼ぶ(runner.py の
DEVICE 定義の直後)。入れ方は `os.environ.setdefault` なので、明示指定された変数は常にそちらが勝つ。

- `H3_PROFILE=auto`(既定): 主プロファイル系の変数(`MAIN_KNOBS`)が**ひとつも**指定されていない
  ときだけ、総 VRAM に応じた級(`TIERS`)の既定値一式を入れる。ひとつでも指定があれば「手動」と
  みなして何も入れない(従来の運用・検証済み経路をバイト単位で変えないため)。
- `H3_PROFILE=96gb|80gb|48gb|32gb|16gb|8gb`: その級を強制(指定済みの変数はそのまま)。
- `H3_PROFILE=lite`: 名前でだけ選べる級(`NAMED_TIERS`)。枝刈り W4A8 + fp16 VAE をファイルから流す小さな構成。
  `H3_VRAM_LIMIT_GB` で小さいカードを模擬するときは総 VRAM が変わらないので、こちらで級を指定する。
- `H3_PROFILE=w4a8`: 名前でだけ選べる級。32GB 以上向けで、4bit(ck-w4a8)の MV 用モデル(transformer_ref)と TE を GPU に
  常駐させ、FF 分割 + lean block(8192)で 32GB の上限の下に収める。creator-studio の「標準・高速」用。
  Windows の自動の VRAM 上限の余白は 2.7GB(CUDA の文脈 + 画面表示の分)。根拠: story-studio の docs/probe-ii-creator-fast-20261212.md。
- `H3_PROFILE=off`: 何もしない。

級の中身は README の「VRAM 級別の起動例」と同じ(group 級は turbo LoRA も既定で ON、下の _TURBO 参照)。別途、`H3_ATTN_BACKEND` が未指定で既定の sage が
使えない(sageattention 未インストール、確かめていない世代の GPU、または起動時の試し計算が通らない)ときは `default`(SDPA)に
落とす(これはプロファイルの手動/自動に関わらず、未指定のときだけ。`attn_fallback_reason()`)。sage を使うのは sm_120(RTX 50 系)と
sm_89(RTX 40 系。2026-12-19 に RTX 4060 Laptop で確認: デノイズ −42%、絵は同等)。
"""
from __future__ import annotations

import importlib.util
import logging
import os

import torch

logger = logging.getLogger("minimax_h3.profile")

# sage(SageAttention)を既定で使う GPU の世代。実機で速さと絵を確かめたものだけ:
#   sm_120(RTX 50 系): 自前ビルド(scripts/build_sageattention.sh)。2026-08-05 から既定。
#   sm_89(RTX 40 系): Windows は woct0rdho の wheel(scripts/install.ps1 が入れる)。RTX 4060 Laptop・lite で
#     デノイズ 106 → 62 秒(−42%)、絵は同等、VRAM は増えない(2026-12-19、creator-studio の lowvram_bench --attn)。
# sm_86(RTX 30 系)は sageattn() が Triton 版を選び、開発機の計測では SDPA より遅かったので対象外のまま。
SAGE_ARCHS = ((12, 0), (8, 9))
SAGE_PROBE_MAX_ERR = 0.1      # 試し計算で SDPA との差(最大)がこれ以上なら使わない。実測は sm_120 で 0.010、sm_89 で 0.025


def sage_probe() -> str:
    """sageattention をこの GPU で 1 回動かし、PyTorch 標準(SDPA)の答えと比べる。使えるなら空文字、使えないなら理由。
    wheel が GPU の世代や torch の版に合っていないと、読み込みは通っても `sageattn()` を呼んだ所で初めて落ちる
    (no kernel image / DLL の読み込み失敗)。最初の生成の途中で落ちるより、起動時に SDPA へ落とす。使う VRAM は数十 MB。"""
    try:
        import sageattention

        g = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = (torch.randn(1, 8, 4096, 128, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(3))
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        out = sageattention.sageattn(q, k, v, tensor_layout="HND")
        torch.cuda.synchronize()
        err = (out.float() - ref.float()).abs().max().item()
        ok = bool(torch.isfinite(out).all())
        del q, k, v, ref, out
        torch.cuda.empty_cache()
        if not ok or not err < SAGE_PROBE_MAX_ERR:
            return f"試し計算の答えが SDPA から離れています(最大 {err:.3f})"
        return ""
    except Exception as e:  # noqa: BLE001 -- 何で落ちても SDPA で動かす
        return f"{type(e).__name__}: {e}"[:200]


def attn_fallback_reason(cap: tuple, has_sage: bool, probe=sage_probe) -> str:
    """`H3_ATTN_BACKEND` が未指定のとき、sage をやめて SDPA に落とす理由(sage を使うなら空文字)。
    sm_120 は今までどおり、入っていれば確かめずに使う(検証済みの経路を変えない)。それ以外の確認済みの世代は、試し計算が通ったときだけ。"""
    if not has_sage:
        return "sageattention 未インストール"
    cap = tuple(cap)
    if cap == (12, 0):
        return ""
    if cap not in SAGE_ARCHS:
        return f"sm_{cap[0]}{cap[1]} は sage の対象外(確認済みは sm_89 / sm_120)"
    why = probe()
    return f"sm_{cap[0]}{cap[1]} で sageattention が動きません({why})" if why else ""

# これらのどれかが環境にあれば「手動」(auto は何も入れない)
MAIN_KNOBS = (
    "H3_LOWVRAM", "H3_TRANSFORMER_QUANT", "H3_TE_PROJ", "H3_TE_QUANT", "H3_TE_PRUNE",
    "H3_VIDEO_VAE_FP16", "H3_TE_STREAM", "H3_TE_DIET", "H3_TE_DEVICE", "H3_PRUNED", "H3_KEEP_TRANSFORMER",
)

# group 級(32GB 以下)は turbo LoRA(4 ステップ蒸留)を既定で ON にする。group では起動時に巻かないと
# リクエスト単位では巻けず(ブロックストリーマの転送対象が構築時に固定される)、GUI のチェックからも使えないため。
# 不要なら H3_TURBO_LORA=0 を明示する(GUI で turbo を外せば 30 ステップで走る)。ファイルは ref2va 用(ref2v)と
# t2va / fl2va 用(fl2v)を分ける(2026-11-17 に A4000 で実測した組み合わせ)。48GB 以上は起動後にリクエスト単位で
# 巻けるので、GUI の turbo チェックに任せる。
_TURBO = {
    "H3_TURBO_LORA": "1",
    "H3_TURBO_LORA_FILE": "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",
    "H3_TURBO_LORA_FILE_BASE": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
}
_16GB = {"H3_LOWVRAM": "group", "H3_TE_PROJ": "NicoLab28/ClipProj-MiniMax-H3", "H3_VIDEO_VAE_FP16": "1", **_TURBO}

# (名前, 総 VRAM の下限 GB(10 進), 既定値一式)。上から順に最初に当てはまった級を使う。
TIERS = (
    ("96gb", 90.0, {}),
    ("80gb", 70.0, {"H3_TRANSFORMER_QUANT": "int8"}),
    ("48gb", 40.0, {"H3_LOWVRAM": "1", "H3_TE_PRUNE": "1", "H3_VIDEO_VAE_FP16": "1"}),
    ("32gb", 20.0, {"H3_LOWVRAM": "group", "H3_TE_PRUNE": "1", **_TURBO}),
    ("16gb", 11.0, dict(_16GB)),
    ("8gb", 0.0, {**_16GB, "H3_TE_STREAM": "1", "H3_TE_DIET": "1"}),
)

# 名前で指定したときだけ使う級(総 VRAM からは選ばない)。
#   lite: 枝刈り + comfy-kitchen W4A8 の本体(12.55GB × 2)をファイルから流し、fp16 の映像 VAE をそのシャードから流す構成
#         (docs/w4a8-file-streaming-20261130.md、2026-11-30 に A4000 で RAM 8〜16GB 制限・VRAM 5GB 上限で実測)。
#         キャッシュは scripts/convert_kijai_w4a8.py / scripts/convert_comfy_vae_fp16.py で作る(公開済みの小さい重みから)。
#         H3_LEAN_BLOCK=0 が条件(省メモリ版のブロック処理が枝刈り版に未対応)。
#         H3_REF_LATENT_CACHE=1(2026-12-16): 参照画像の VAE エンコードの結果を 1 つだけ覚えておき、同じ画像・同じ大きさの
#         次の場面で使い回す。MV は全場面で同じキャラクター画像を参照にするので、2 場面目から毎回効く(RTX 4060 Laptop で
#         1 場面あたり約 5 秒)。覚えるのは CPU 上の数 MB で、出力は使い回さないときと 1 ビットも変わらない。
def _lite_env() -> dict:
    # 2026-12-19: H3_FF_CHUNK 1024 -> 4096 と H3_LORA_FUSE=2(turbo LoRA の加算を GEMM に融合)を既定にした。
    # RTX 4060 Laptop(Windows、768x448・5 秒)の 3 回の計測で、デノイズ 117〜118 -> 106〜108 秒(-9〜10%)、
    # GPU 専用の最大 6.8GB 台・共有メモリは増えず、コマは同じ絵(creator-studio の lowvram_bench --compile)。
    env = {
        **_16GB, "H3_TE_STREAM": "1", "H3_TE_DIET": "1",
        "H3_PRUNED": "1", "H3_PRUNED_QUANT": "ck-w4a8", "H3_TRANSFORMER_QUANT": "ck-w4a8",
        "H3_W4A8_GROUP_EXPERIMENT": "1", "H3_GROUP_STREAM": "own", "H3_GROUP_STREAM_HOST": "file",
        "H3_GROUP_STREAM_UNITS": "block", "H3_LEAN_BLOCK": "0", "H3_FF_CHUNK": "4096",
        "H3_REF_LATENT_CACHE": "1", "H3_LORA_FUSE": "2",
    }
    env.update(_fp16_vae_env())
    return env


def _fp16_vae_env() -> dict:
    """models/vae_fp16(unsloth の fp16 の映像 VAE を scripts/convert_comfy_vae_fp16.py で変換したもの、5.2GB)があれば、それを読む。
    公式の fp32 を fp16 にしたものと全 703 テンソルがビット一致し、H3_VIDEO_VAE_FP16=1 の級では出力も全コマ一致する
    (story-studio のプローブ II の VF、2026-12-12)。無ければ公式の fp32 VAE(vae_decoder_fp16 のキャッシュ経由)で動く。"""
    vae = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "vae_fp16")
    return {"H3_VIDEO_VAE_DIR": vae} if os.path.isfile(os.path.join(vae, "config.json")) else {}


def _w4a8_env() -> dict:
    """w4a8: 4bit の MV 用モデル + TE を GPU に常駐(32GB 以上向け、creator-studio の「標準・高速」)。
    根拠はプローブ II(story-studio の docs/probe-ii-creator-fast-20261212.md)。32GB の上限の下では FeedForward が
    メモリ不足になるので、常駐でも FF 分割 + lean block を当てる(H3_FF_CHUNK / H3_LEAN_BLOCK を明示。auto は group だけ)。
    余白 2.7GB は CUDA の文脈(約 0.8GiB)+ 画面表示(約 1.5GiB)の分(Windows の自動の上限、5090 なら 31.46GB)。"""
    return {
        **_fp16_vae_env(),
        "H3_LOWVRAM": "1", "H3_TE_PRUNE": "1", "H3_VIDEO_VAE_FP16": "1", "H3_TRANSFORMER_QUANT": "ck-w4a8",
        "H3_PRUNED": "1", "H3_KEEP_REF2VA": "1", "H3_TE_DIET": "1", "H3_VAE_SPLIT": "1",
        "H3_REF_PREFIX_CACHE_SINGLE": "1", "H3_REF_PREFIX_PARK": "1", "H3_TE_STREAM": "1", "H3_VAE_PINNED": "1",
        "H3_PRUNED_QUANT": "ck-w4a8", "H3_PRUNED_COMPILE": "0", "H3_BLOCK_COMPILE": "0",
        "H3_TURBO_LORA": "1", "H3_TURBO_LORA_FILE": "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors",
        "H3_TURBO_LORA_FILE_BASE": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
        "H3_TURBO_STEPS_DEFAULT": "4", "H3_FL2VA_KEEP_TE": "1", "H3_REF_IMAGE_SHORT_EDGE": "2048",
        "H3_LEAN_BLOCK": "8192", "H3_FF_CHUNK": "8192", "H3_VRAM_AUTO_CAP_MARGIN_GB": "2.7",
    }


NAMED_TIERS = {"lite": _lite_env, "w4a8": _w4a8_env}

INFO: dict = {"mode": "unapplied"}


# group の原本をファイルから流す(H3_GROUP_STREAM_HOST=file)判定と同じ閾値(core/runner.py の
# H3_GROUP_STREAM_FILE_BELOW_GB の既定)。status の note 用。
FILE_STREAM_BELOW_GB = 48.0


def _host_ram_gb() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().total / 1e9
    except Exception:  # noqa: BLE001
        try:
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1e6
        except OSError:
            pass
    return None


def tier_env(total_vram_gb: float, host_ram_gb: float | None, group_host: str = "auto") -> tuple[str, dict, str | None]:
    """(級, 既定値一式, turbo を外した理由 or None)。純粋関数(テスト用)。"""
    name, env = TIERS[-1][0], TIERS[-1][2]
    for n, floor, e in TIERS:
        if total_vram_gb >= floor:
            name, env = n, e
            break
    env = dict(env)
    note = None
    if "H3_TURBO_LORA" in env:
        # 2026-11-18: file ストリーミング(ホスト RAM 48GB 未満)でも turbo は使える(LoRA 約 1.2GB はホスト RAM から単位ごとに流す)。
        # 以前はここで外していたが、8GB 上限の模擬で問題なく通ることを確認したので入れたままにする。
        below = float(os.environ.get("H3_GROUP_STREAM_FILE_BELOW_GB", "").strip() or FILE_STREAM_BELOW_GB)
        uses_file = group_host == "file" or (group_host == "auto" and host_ram_gb is not None and host_ram_gb < below)
        if uses_file:
            note = "重みはファイルから流す(file)構成。turbo LoRA(約 1.2GB)はホスト RAM からブロックごとに流す"
    return name, env, note


def _tier_for(total_gb: float) -> tuple[str, dict]:
    name, env, _ = tier_env(total_gb, _host_ram_gb(), os.environ.get("H3_GROUP_STREAM_HOST", "auto").strip().lower() or "auto")
    return name, env


def apply() -> dict:
    """環境変数を埋めて、選択結果(status 用)を返す。冪等。"""
    global INFO
    requested = os.environ.get("H3_PROFILE", "auto").strip().lower() or "auto"
    explicit = [k for k in MAIN_KNOBS if k in os.environ]
    info: dict = {"requested": requested, "explicit": explicit, "applied": {}, "tier": None, "total_vram_gb": None}

    if requested in NAMED_TIERS:
        # 名前で選ぶ級は総 VRAM を見ないので、CUDA の有無に関わらず入れる(管理役の設定の確認やテストでも同じ結果になる)
        info["mode"], info["tier"] = "forced", requested
        for k, v in NAMED_TIERS[requested]().items():
            if k not in os.environ:
                os.environ[k] = v
                info["applied"][k] = v

    if not torch.cuda.is_available():
        info["mode"] = "no-cuda" if requested not in NAMED_TIERS else info["mode"]
        INFO = info
        return info

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    info["total_vram_gb"] = round(total_gb, 1)
    names = {name for name, _, _ in TIERS}

    if requested in NAMED_TIERS:
        pass                                     # 上で入れた
    elif requested in ("off", "0", "manual", "none"):
        info["mode"] = "off"
    elif requested == "auto" and explicit:
        info["mode"] = "manual"
    else:
        host_ram = _host_ram_gb()
        group_host = os.environ.get("H3_GROUP_STREAM_HOST", "auto").strip().lower() or "auto"
        info["host_ram_gb"] = round(host_ram, 1) if host_ram else None
        if requested in names:
            floor = next(f for n, f, _ in TIERS if n == requested)
            tier, env, note = tier_env(floor, host_ram, group_host)
            info["mode"] = "forced"
        else:
            if requested != "auto":
                logger.warning("H3_PROFILE=%r は不明です(auto / off / %s / %s)。auto として扱います",
                               requested, " / ".join(sorted(names)), " / ".join(sorted(NAMED_TIERS)))
            tier, env, note = tier_env(total_gb, host_ram, group_host)
            info["mode"] = "auto"
        if note:
            info["note"] = note
        info["tier"] = tier
        for k, v in env.items():
            if k not in os.environ:
                os.environ[k] = v
                info["applied"][k] = v

    # 既定の sage が使えない環境で未指定なら SDPA に落とす(手動/自動を問わない)。
    if "H3_ATTN_BACKEND" not in os.environ:
        cap = torch.cuda.get_device_capability(0)
        has_sage = importlib.util.find_spec("sageattention") is not None
        why = attn_fallback_reason(cap, has_sage)
        if why:
            os.environ["H3_ATTN_BACKEND"] = "default"
            info["applied"]["H3_ATTN_BACKEND"] = "default"
            info["attn_reason"] = why

    if info["mode"] in ("auto", "forced"):
        logger.info("H3_PROFILE=%s: 総 VRAM %.1fGB -> %s 級、設定 %s%s%s", requested, total_gb, info["tier"],
                    info["applied"] or "(なし = 既定)",
                    f"(H3_ATTN_BACKEND=default: {info['attn_reason']})" if "attn_reason" in info else "",
                    f"。{info['note']}" if info.get("note") else "")
    elif info["mode"] == "manual":
        logger.info("H3_PROFILE=auto: %s が明示指定されているので手動扱い(自動設定なし)%s", explicit,
                    f"。H3_ATTN_BACKEND=default({info['attn_reason']})" if "attn_reason" in info else "")
    INFO = info
    return info
