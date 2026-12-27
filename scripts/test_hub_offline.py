"""Hugging Face につながらないときも、手元の重みだけで読めること(core/hubenv.py)の検査。重みは読まず、GPU もネットワークも使わない。

huggingface_hub 1.26.0 は、接続に失敗したあとのやり直しで閉じた接続を使い、
`Cannot send a request, as the client has been closed.` で落ちる。diffusers は、分割した重みを読む前の一覧の問い合わせで落ちる。

    python scripts/test_hub_offline.py
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))      # scripts/ から直接実行しても core を引けるように
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import core.hubenv as hubenv  # noqa: E402

import httpx  # noqa: E402
from diffusers.utils import hub_utils  # noqa: E402
from huggingface_hub import file_download  # noqa: E402
from huggingface_hub._snapshot_download import TreeCacheEntry, write_tree_cache  # noqa: E402
from huggingface_hub.errors import EntryNotFoundError  # noqa: E402
from huggingface_hub.utils import _http  # noqa: E402

COMMIT = "a" * 40


class RetryTest(unittest.TestCase):
    """つながらない → やり直し。"""

    def setUp(self):
        self.calls, self.fail = 0, 1

        def answer(request):
            self.calls += 1
            if self.calls <= self.fail:
                raise httpx.ConnectError("getaddrinfo failed", request=request)
            return httpx.Response(200, request=request)

        _http.set_client_factory(lambda: httpx.Client(transport=httpx.MockTransport(answer)))
        self.addCleanup(_http.set_client_factory, _http.default_client_factory)
        p = mock.patch.object(_http.time, "sleep")
        p.start()
        self.addCleanup(p.stop)

    def test_one_failure_recovers_on_the_retry(self):
        self.assertEqual(_http.http_backoff("HEAD", "http://hub.test/x").status_code, 200)
        self.assertEqual(self.calls, 2)

    def test_staying_unreachable_ends_as_a_connection_error(self):
        """閉じた接続の RuntimeError ではなく ConnectError で終わる(hf_hub_download は、これなら手元のファイルに倒れる)。"""
        self.fail = 99
        with self.assertRaises(httpx.ConnectError):
            _http.http_backoff("HEAD", "http://hub.test/x")
        self.assertEqual(self.calls, 6)

    def test_the_next_request_gets_a_new_client(self):
        first = _http.get_session()
        _http.http_backoff("HEAD", "http://hub.test/x")
        self.assertIsNot(_http.get_session(), first)
        self.assertFalse(first.is_closed)


class MissingFileTest(unittest.TestCase):
    """hf_hub_download で、手元に無いファイルを確かめる。"""

    def setUp(self):
        self.calls, self.reachable = 0, False

        def answer(request):
            self.calls += 1
            if not self.reachable:
                raise httpx.ConnectError("getaddrinfo failed", request=request)
            return httpx.Response(404, request=request, headers={"X-Error-Code": "EntryNotFound", "X-Repo-Commit": COMMIT})

        _http.set_client_factory(lambda: httpx.Client(transport=httpx.MockTransport(answer)))
        self.addCleanup(_http.set_client_factory, _http.default_client_factory)
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.cache = t.name
        self.repo = Path(t.name) / "models--a--b"
        (self.repo / "refs").mkdir(parents=True)
        (self.repo / "refs" / "main").write_text(COMMIT)
        write_tree_cache(str(self.repo), COMMIT, {"vae/config.json": TreeCacheEntry(size=1, blob_id="0" * 40, lfs_sha256=None, lfs_size=None, xet_hash=None)})
        p = mock.patch.object(_http.time, "sleep")
        p.start()
        self.addCleanup(p.stop)

    def look(self, name, revision=None):
        before = self.calls
        with self.assertRaises(EntryNotFoundError) as e:           # LocalEntryNotFoundError もこの仲間
            file_download.hf_hub_download("a/b", name, cache_dir=self.cache, revision=revision)
        return self.calls - before, type(e.exception).__name__

    def test_not_in_the_repo_is_answered_at_once(self):
        for revision in (None, COMMIT):
            self.assertEqual(self.look("processor/config.json", revision), (1, "EntryNotFoundError"))

    def test_in_the_repo_but_not_here_still_retries_and_says_so(self):
        self.assertEqual(self.look("vae/config.json"), (7, "LocalEntryNotFoundError"))      # 1 回目 + やり直しの 6 回

    def test_without_the_listing_nothing_changes(self):
        (self.repo / "refs" / "main").write_text("b" * 40)         # 控えの無いコミット
        self.assertEqual(self.look("processor/config.json"), (7, "LocalEntryNotFoundError"))

    def test_reachable_asks_the_hub(self):
        self.reachable = True
        self.assertEqual(self.look("processor/config.json"), (1, "RemoteEntryNotFoundError"))


class ShardListTest(unittest.TestCase):
    """分割した重みの一覧の問い合わせ。手元のキャッシュは、本物と同じ並び(refs と snapshots)で、使わない本体は入れない。"""

    def setUp(self):
        self.error = httpx.ConnectError("getaddrinfo failed")
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        repo = Path(t.name) / "models--a--b"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("abc123")
        (repo / "snapshots" / "abc123" / "vae").mkdir(parents=True)
        (repo / "snapshots" / "abc123" / "vae" / "model-00001-of-00002.safetensors").write_bytes(b"")
        for p in (mock.patch("huggingface_hub.constants.HF_HUB_CACHE", t.name), mock.patch.object(hub_utils, "model_info", self.ask)):
            p.start()
            self.addCleanup(p.stop)
        hubenv.list_cached_files_when_unreachable()

    def ask(self, *a, **k):
        if self.error:
            raise self.error
        return "Hub の答え"

    def test_reachable_uses_the_hub(self):
        self.error = None
        self.assertEqual(hub_utils.model_info("a/b", revision="main", token=None), "Hub の答え")

    def test_unreachable_lists_the_cached_files(self):
        for revision in (None, "main", "abc123"):
            names = [s.rfilename for s in hub_utils.model_info("a/b", revision=revision, token=None).siblings]
            self.assertEqual(names, ["vae/model-00001-of-00002.safetensors"], revision)

    def test_unreachable_without_a_cache_keeps_the_first_error(self):
        for repo, revision in (("no-such/repo", None), ("a/b", "other")):
            with self.assertRaises(httpx.ConnectError):
                hub_utils.model_info(repo, revision=revision, token=None)

    def test_other_errors_are_not_hidden(self):
        self.error = ValueError("別の失敗")
        with self.assertRaises(ValueError):
            hub_utils.model_info("a/b", revision=None, token=None)


if __name__ == "__main__":
    unittest.main()
