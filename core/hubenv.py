"""huggingface_hub の環境変数を、huggingface_hub を import する前に整える。

Windows では開発者モードが OFF(または非管理者)だと symlink を作れない。huggingface_hub は
それを検出してコピーに切り替えるが、検出が「先に True を書いてから試す」順序なので、
snapshot_download の並列ダウンロードでは検出中の他スレッドが symlink を試みて
`OSError: [WinError 1314] クライアントは要求された特権を保有していません` で落ちる(HF キャッシュを
初めて作る PC で起きる)。Windows では既定で symlink を使わない設定にして回避する
(symlink 無しでも blob を snapshot 側へ移動するだけなのでディスクは増えない)。
明示的に `HF_HUB_DISABLE_SYMLINKS=0` を置いた場合はそのまま尊重する。

呼び出しは huggingface_hub / diffusers / transformers のどれよりも先に行うこと(定数は import 時に読まれる)。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def apply() -> None:
    if sys.platform != "win32":
        return
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def keep_retry_client_open() -> None:
    """つながらなかったときのやり直しが `RuntimeError: Cannot send a request, as the client has been closed.` で
    落ちるのを防ぐ(huggingface_hub 1.26.0 で確認。本家の新しい版では直っている)。

    1.26.0 の `_http_backoff_base` は、接続に失敗すると共有の接続を `close_session()` で閉じるのに、やり直しでは
    閉じた接続をそのまま使う。重みがすべて手元にあっても、読み込みの確認で一度つながらないだけで生成が失敗する。
    閉じる代わりに共有の接続を手放すだけにする: やり直しは生きている接続で続き、次の問い合わせは新しい接続を作る。
    つながらないままなら、やり直しのあと(1 件 約 23 秒)手元のファイルに倒れる。
    """
    try:
        from huggingface_hub.utils import _http
    except ImportError:
        return
    if not (hasattr(_http, "_GLOBAL_CLIENT") and hasattr(_http, "close_session")):
        return

    def drop_session() -> None:
        _http._GLOBAL_CLIENT = None

    _http.close_session = drop_session


def tell_missing_files_when_unreachable() -> None:
    """つながらないとき、「Hub にもともと無いファイル」を、手元に残っているファイル一覧の控えで見分ける。

    transformers / diffusers は、無くてもよいファイル(分割の目次・processor の古い設定など)を読み込みのたびに Hub へ確かめる。
    つながらないと「無い」と言い切れないので、1 件ごとに約 23 秒やり直したうえで、要るファイルが無い扱いの失敗になる。
    snapshot_download が残す控え(`trees/<コミット>.json`、そのコミットの全ファイル名)に載っていなければ、つながっている
    ときと同じ「無い」(EntryNotFoundError)を返す。控えが無い・控えに載っているときは、元の動きのまま。
    """
    try:
        from huggingface_hub import constants, file_download
        from huggingface_hub._snapshot_download import read_tree_cache
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:
        return
    ask = getattr(file_download, "_get_metadata_or_catch_error", None)
    unreachable = getattr(file_download, "_DEFAULT_RETRY_ON_EXCEPTIONS", None)
    if ask is None or unreachable is None:
        return

    def get_metadata(**kwargs):
        result = ask(**kwargs)
        if not isinstance(result[-1], unreachable):
            return result
        folder = Path(kwargs["storage_folder"])
        revision = kwargs.get("revision") or constants.DEFAULT_REVISION
        ref = folder / "refs" / revision
        names = read_tree_cache(str(folder), ref.read_text().strip() if ref.is_file() else revision)
        if names and kwargs["filename"] not in names:
            raise EntryNotFoundError(f"{kwargs['filename']} は {kwargs['repo_id']} に無い(手元の一覧の控えで確認)") from result[-1]
        return result

    file_download._get_metadata_or_catch_error = get_metadata


def list_cached_files_when_unreachable() -> None:
    """重みを分割したモデル(映像 VAE)を読む前の「一覧の問い合わせ」がつながらないとき、手元のファイルの一覧で代える。

    diffusers の `_get_checkpoint_shard_files` は、重みがすべて手元にあっても `model_info()` で Hub に一覧を聞き、つながらないと
    そこで失敗する(続く `snapshot_download` は手元に倒れるのに、そこまで進まない)。手元に無いときは、元の失敗をそのまま返す。
    diffusers を import したあとに呼ぶ(core/runner.py)。
    """
    from types import SimpleNamespace

    import httpx
    from diffusers.utils import hub_utils
    from huggingface_hub import constants
    from huggingface_hub.errors import OfflineModeIsEnabled
    from huggingface_hub.file_download import repo_folder_name

    ask = getattr(hub_utils, "model_info", None)
    if ask is None or getattr(ask, "_h3_cached_fallback", False):
        return

    def model_info(repo_id, *args, revision=None, **kwargs):
        try:
            return ask(repo_id, *args, revision=revision, **kwargs)
        except (httpx.ConnectError, httpx.TimeoutException, OfflineModeIsEnabled):
            # snapshot_download(local_files_only=True) は、使わない bf16 の本体が無いだけで断るので、フォルダを直接見る。
            # 要るファイルがそろっているかは、このあと diffusers が 1 つずつ確かめる
            folder = Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=repo_id, repo_type="model")
            commit = revision or constants.DEFAULT_REVISION
            ref = folder / "refs" / commit
            root = folder / "snapshots" / (ref.read_text().strip() if ref.is_file() else commit)
            if not root.is_dir():
                raise
            return SimpleNamespace(siblings=[SimpleNamespace(rfilename=f.relative_to(root).as_posix())
                                             for f in root.rglob("*") if f.is_file()])

    model_info._h3_cached_fallback = True
    hub_utils.model_info = model_info


apply()
keep_retry_client_open()      # ここから下は huggingface_hub を import するので、必ず apply() のあと
tell_missing_files_when_unreachable()
