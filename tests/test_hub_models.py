import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import httpx

from inquiry_loop.providers.hub_models import cached_models, run_model_command, validate_local_model


GIB = 1024 ** 3


def weight(name, size):
    return SimpleNamespace(rfilename=name, size=size)


class HubModelTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.api_factory = self.enterContext(patch("inquiry_loop.providers.hub_models.HfApi", return_value=self.api))
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.set_files()

    def set_files(self, *names):
        self.api.model_info.return_value = SimpleNamespace(
            sha="revision", siblings=[SimpleNamespace(rfilename=name) for name in names])

    def test_download_uses_dotenv_token_and_prefers_exported_token(self):
        env_file = Path(self.enterContext(tempfile.TemporaryDirectory())) / ".env"
        self.set_files("model.gguf")
        self.api.hf_hub_download.return_value = "/cache/model.gguf"
        with (patch("inquiry_loop.providers.hub_models.ENV_FILE", env_file),
              patch.dict(os.environ, {}, clear=True)):
            run_model_command("/download", ["owner/model"])
            env_file.write_text("HF_TOKEN=hf_test_file\n")
            run_model_command("/download", ["owner/model"])
            os.environ["HF_TOKEN"] = "hf_test_exported"
            run_model_command("/download", ["owner/model"])
        self.assertEqual(self.api_factory.call_args_list, [
            call(token=None), call(token="hf_test_file"), call(token="hf_test_exported"),
        ])
        self.assertNotIn("hf_test_", self.output.getvalue())

    def test_empty_search(self):
        self.api.list_models.return_value = iter([])
        run_model_command("/search", ["missing", "model"])
        self.assertIn("No matching", self.output.getvalue())
        self.api.model_info.assert_not_called()

    def test_search_alternates_formats_and_limits_results(self):
        self.api.list_models.side_effect = [
            [SimpleNamespace(id=f"owner/{model_format}-{index}") for index in range(1, 6)]
            for model_format in ("mlx", "gguf")
        ]
        run_model_command("/search", ["model"])
        self.assertEqual(self.output.getvalue().splitlines(), [
            "1. owner/mlx-1 (mlx) — est. VRAM: unknown",
            "2. owner/gguf-1 (gguf) — est. VRAM: unknown",
            "3. owner/mlx-2 (mlx) — est. VRAM: unknown",
            "4. owner/gguf-2 (gguf) — est. VRAM: unknown",
            "5. owner/mlx-3 (mlx) — est. VRAM: unknown",
        ])
        self.assertEqual(self.api.model_info.call_args_list, [
            call(f"owner/{name}", files_metadata=True)
            for name in ("mlx-1", "gguf-1", "mlx-2", "gguf-2", "mlx-3")
        ])

    def test_search_accepts_a_single_format(self):
        self.api.list_models.return_value = [SimpleNamespace(id="owner/mlx")]
        run_model_command("/search", ["--mlx", "some", "model"])
        self.api.list_models.assert_called_once_with(
            search="some model", filter="mlx", limit=5, sort="downloads")
        self.assertIn("owner/mlx (mlx)", self.output.getvalue())

    def test_search_sums_mlx_shards_without_auxiliary_files(self):
        self.api.list_models.return_value = [SimpleNamespace(id="owner/mlx")]
        self.api.model_info.return_value.siblings = [
            weight("model-00001-of-00002.safetensors", 2 * GIB),
            weight("model-00002-of-00002.safetensors", GIB // 2),
            weight("adapter_model.safetensors", GIB),
            weight("alternate/model.safetensors", 7 * GIB),
            weight("tokenizer.json", 1024),
        ]
        run_model_command("/search", ["--mlx", "model"])
        self.assertIn("est. VRAM: 2.5 GiB (weights only)", self.output.getvalue())
        self.api.hf_hub_download.assert_not_called()
        self.api.snapshot_download.assert_not_called()

    def test_search_shows_gguf_variant_range_with_shards_and_excludes_auxiliaries(self):
        self.api.list_models.return_value = [SimpleNamespace(id="owner/gguf")]
        self.api.model_info.return_value.siblings = [
            weight("Q4_K_M.gguf", 3 * GIB),
            weight("quant/Q8-00001-of-00002.gguf", 3 * GIB),
            weight("quant/Q8-00002-of-00002.gguf", 2 * GIB),
            weight("model-mmproj-f16.gguf", 10 * GIB),
            weight("model-imatrix.gguf", GIB // 2),
            weight("incomplete-00001-of-00002.gguf", 9 * GIB),
        ]
        run_model_command("/search", ["--gguf", "model"])
        self.assertIn("est. VRAM: 3.0–5.0 GiB (weights only; some variants unknown)", self.output.getvalue())

    def test_search_keeps_results_when_metadata_is_unavailable(self):
        self.api.list_models.return_value = [SimpleNamespace(id=f"owner/{name}")
                                             for name in ("unreachable", "unknown", "known")]
        self.api.model_info.side_effect = [
            httpx.ConnectError("could not fetch metadata"),
            SimpleNamespace(siblings=[weight("model.safetensors", None)]),
            SimpleNamespace(siblings=[weight("model.safetensors", 4 * GIB)]),
        ]
        run_model_command("/search", ["--mlx", "model"])
        self.assertEqual(self.output.getvalue().splitlines(), [
            "1. owner/unreachable (mlx) — est. VRAM: unknown",
            "2. owner/unknown (mlx) — est. VRAM: unknown",
            "3. owner/known (mlx) — est. VRAM: 4.0 GiB (weights only)",
        ])

    def test_multiple_ggufs_print_download_sizes_and_require_a_selection(self):
        self.api.model_info.return_value.siblings = [
            weight("Q4_K_M.gguf", 4 * GIB),
            weight("Q5_K_M.gguf", None),
            weight("quant/Q8-00001-of-00002.gguf", 5 * GIB),
            weight("quant/Q8-00002-of-00002.gguf", 3 * GIB),
            weight("README.md", 1024),
        ]
        run_model_command("/download", ["owner/model"])
        self.api.model_info.assert_called_once_with("owner/model", files_metadata=True)
        heading, *variants = self.output.getvalue().splitlines()
        self.assertIn("/download owner/model FILENAME", heading)
        self.assertEqual(variants, [
            "  Q4_K_M.gguf — 4.0 GiB",
            "  Q5_K_M.gguf — size unknown",
            "  quant/Q8-00001-of-00002.gguf — 8.0 GiB",
        ])
        self.api.hf_hub_download.assert_not_called()
        self.api.snapshot_download.assert_not_called()

    def test_single_variant_uses_one_file_and_excludes_projector(self):
        self.set_files("nested/Q4_K_M.gguf", "model-mmproj-f16.gguf", "model-imatrix.gguf")
        run_model_command("/download", ["owner/model"])
        self.api.hf_hub_download.assert_called_once_with("owner/model", "nested/Q4_K_M.gguf", revision="revision")
        self.api.snapshot_download.assert_not_called()

    def test_selecting_split_gguf_downloads_all_shards_of_that_variant(self):
        first = "quant/Q4_K_M-00001-of-00002.gguf"
        second = "quant/Q4_K_M-00002-of-00002.gguf"
        self.set_files(first, second, "Q5_K_M.gguf")
        self.api.hf_hub_download.side_effect = ["/cache/" + first, "/cache/" + second]
        run_model_command("/download", ["owner/model", second])
        self.assertEqual(self.api.hf_hub_download.call_args_list, [
            call("owner/model", first, revision="revision"), call("owner/model", second, revision="revision"),
        ])
        self.assertIn("Cached file: /cache/" + first, self.output.getvalue())

    def test_offline_cache_lists_complete_revisions_and_quantizations(self):
        cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("inquiry_loop.providers.hub_models.constants.HF_HUB_CACHE", str(cache)))
        snapshots = cache / "models--owner--model" / "snapshots"

        def put(revision, name, content=b"weights"):
            path = snapshots / revision / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            return path

        for revision in ("first", "second", "incomplete"):
            put(revision, "config.json", b"{}")
            put(revision, "tokenizer.json", b"{}")
            put(revision, "model-00001-of-00002.safetensors")
            if revision != "incomplete":
                put(revision, "model-00002-of-00002.safetensors")
        put("incomplete", "model.safetensors.index.json",
            b'{"weight_map": {"weight": "model-00002-of-00002.safetensors"}}')
        first = put("first", "nested/Q4-00001-of-00002.gguf")
        second = put("first", "nested/Q4-00002-of-00002.gguf")
        put("first", "Q8-mmproj.gguf")
        put("first", "Q5-00001-of-00002.gguf")
        (snapshots / "first" / "Q5-00002-of-00002.gguf").symlink_to("missing")
        self.assertEqual([entry.revision for entry in cached_models("mlx", "OWNER/model")], ["first", "second"])
        self.assertEqual([(entry.path, entry.size) for entry in cached_models("llama", "q4")], [(first, 14)])
        self.assertEqual(cached_models("llama", "q5"), [])
        self.assertEqual(validate_local_model("llama", second), first)
        self.api.model_info.assert_not_called()
        self.set_files("config.json", "tokenizer.json", "model-00001-of-00002.safetensors",
                       "model-00002-of-00002.safetensors")
        self.api.snapshot_download.return_value = str(snapshots / "first")
        self.assertEqual(run_model_command("/download", ["owner/model"]), ("mlx", str(snapshots / "first")))
