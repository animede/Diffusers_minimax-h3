"""テキストエンコーダ(Qwen3-VL)の注意の計算を、flash attention が無い PyTorch でも省メモリの経路に通す。

transformers は、マスクが無いとき、束ねた頭(GQA: 問い合わせ 32 個に対して key / value は 8 個)をそのまま
`scaled_dot_product_attention(..., enable_gqa=True)` に渡す。これを省メモリで計算できるのは flash attention だけで、
mem_efficient は GQA を受けない。Windows 版の PyTorch には flash attention が入っていないので、残る math の経路が
「頭 32 × トークン数² × 4 バイト」の行列を丸ごと確保する。4305 トークンで 2.21GiB が 2〜3 枚になり、8GB のカードでは、
参照が多いとき(短辺 768 の 16:9 の絵は 1 枚で約 1000 トークンなので、4 枚ほど)に CUDA out of memory になる
(2026-12-27、RTX 4060 Laptop 8GB の ref2va: 「Tried to allocate 2.21 GiB … 3.79 GiB is allocated」)。

頭を先に広げて渡せば(`repeat_kv`)mem_efficient が使える。計算の中身は同じで、差は丸めの範囲。
実測(RTX PRO 5000 Blackwell、4305 トークンの注意 1 回): flash 0.03GiB / math 5.35GiB / 広げて mem_efficient 0.10GiB。
flash attention がある PC(Linux)では何も変えない。
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("minimax_h3.teattn")

# auto = Windows、または flash attention の無い PyTorch のときだけ / 1 = 常に / 0 = 使わない(transformers のまま)
SETTING = os.environ.get("H3_TE_EXPAND_KV", "auto").strip().lower() or "auto"


def needed(setting: str = SETTING, plat: str | None = None) -> bool:
    """頭を先に広げるか。"""
    if setting not in ("auto", "0", "1"):
        raise ValueError(f"H3_TE_EXPAND_KV must be auto/0/1, got {setting!r}")
    if setting != "auto":
        return setting == "1"
    import torch

    return (plat or sys.platform) == "win32" or not torch.backends.cuda.is_flash_attention_available()


def expand_kv_without_flash(setting: str = SETTING) -> bool:
    """transformers の sdpa に、GQA のままではなく頭を広げてから渡させる。入れたら True。何度呼んでもよい。"""
    if not needed(setting):
        return False
    from transformers.integrations import sdpa_attention

    orig = getattr(sdpa_attention, "use_gqa_in_sdpa", None)
    if orig is None:
        logger.warning("transformers has no use_gqa_in_sdpa; the text encoder's attention is left as it is")
        return False
    if not getattr(orig, "_h3_expand_kv", False):
        def use_gqa_in_sdpa(*_args, **_kwargs) -> bool:
            return False

        use_gqa_in_sdpa._h3_expand_kv = True
        sdpa_attention.use_gqa_in_sdpa = use_gqa_in_sdpa
        logger.info("text encoder attention: key/value heads are expanded before SDPA, so the memory-efficient kernel is used "
                    "instead of the full attention matrix (no flash attention here, H3_TE_EXPAND_KV=%s)", setting)
    return True
