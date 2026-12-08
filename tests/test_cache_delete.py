"""Delete only the previewed local cache entries in disposable Hub caches."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from huggingface_hub.utils import DeleteCacheStrategy

from inquiry_loop import cli
from inquiry_loop.backends.stub_eng import StubModel
from inquiry_loop.providers.cache_delete import PartialDeletion, delete_cached_model, preview_delete
from inquiry_loop.providers.cache_locks import cache_mutation, model_cache_lease
from inquiry_loop.providers.hub_models import CacheKey


class CacheDeletionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch("huggingface_hub.constants.HF_HUB_CACHE", str(self.root)))
        self.repo = self.root / "models--owner--example"
        (self.repo / "blobs").mkdir(parents=True)
        self.snapshot = self.repo / "snapshots" / "first"
        self.snapshot.mkdir(parents=True)

    def blob(self, name, size=12):
        path = self.repo / "blobs" / name
        path.write_bytes(b"x" * size)
        return path

    def link(self, snapshot, filename, blob):
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(blob)
        return path

    def test_delete_one_split_gguf_keeps_shared_blob_and_other_variants(self):
        shared, discarded = self.blob("shared"), self.blob("private", size=42)
        first = self.link(self.snapshot, "nested/Q4-00001-of-00002.gguf", shared)
        second = self.link(self.snapshot, "nested/Q4-00002-of-00002.gguf", discarded)
        sibling = self.link(self.snapshot, "Q8.gguf", self.blob("q8"))
        other = self.link(self.repo / "snapshots" / "second", "Q4.gguf", shared)
        preview = preview_delete(CacheKey("llama", "owner/example", "first", "nested/" + first.name))
        self.assertEqual(preview.estimate, 42)
        self.assertEqual(set(preview.details()["files"]), {"nested/" + first.name, "nested/" + second.name})
        delete_cached_model(preview)
        self.assertFalse(first.is_symlink())
        self.assertFalse(second.is_symlink())
        self.assertFalse(discarded.exists())
        self.assertTrue(shared.exists())
        self.assertTrue(other.exists())
        self.assertTrue(sibling.exists())

    def test_mlx_mixed_snapshot_deletes_weights_and_retains_gguf_and_metadata(self):
        for name, content in {"config.json": "{}", "tokenizer.json": "{}", "model.safetensors": "weights",
                              "model.safetensors.index.json": '{"weight_map":{"x":"model.safetensors"}}',
                              "Q4.gguf": "gguf"}.items():
            (self.snapshot / name).write_text(content)
        preview = preview_delete(CacheKey("mlx", "owner/example", "first", ""))
        self.assertEqual(set(preview.files), {"model.safetensors", "model.safetensors.index.json"})
        delete_cached_model(preview)
        self.assertEqual({file.name for file in self.snapshot.iterdir()}, {"config.json", "tokenizer.json", "Q4.gguf"})

    def test_standalone_mlx_removes_only_selected_revision(self):
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (self.snapshot / name).write_text("{}")
        another = self.repo / "snapshots" / "second"
        another.mkdir()
        (another / "config.json").write_text("{}")
        preview = preview_delete(CacheKey("mlx", "owner/example", "first", ""))
        delete_cached_model(preview)
        self.assertFalse(self.snapshot.exists())
        self.assertTrue((another / "config.json").exists())

    def test_locks_and_stale_confirmation_preserve_the_model(self):
        path = self.snapshot / "Q4.gguf"
        path.write_text("gguf")
        key = CacheKey("llama", "owner/example", "first", path.name)
        with cache_mutation():
            with self.assertRaisesRegex(ValueError, "cache is busy"):
                preview_delete(key)
        preview = preview_delete(key)
        with model_cache_lease(path):
            with self.assertRaisesRegex(ValueError, "/model unload"):
                delete_cached_model(preview)
        path.write_text("a later download")
        with self.assertRaisesRegex(ValueError, "cached files changed"):
            delete_cached_model(preview)
        self.assertEqual(path.read_text(), "a later download")
        delete_cached_model(preview_delete(key))
        self.assertFalse(path.exists())

    def test_partial_failure_retries_original_files_after_entry_is_incomplete(self):
        first_blob, second_blob = self.blob("part1"), self.blob("part2")
        first = self.link(self.snapshot, "Q4-00001-of-00002.gguf", first_blob)
        second = self.link(self.snapshot, "Q4-00002-of-00002.gguf", second_blob)
        key = CacheKey("llama", "owner/example", "first", first.name)
        preview = preview_delete(key)

        def fail_partway(strategy):
            first.unlink()
            raise PermissionError("fixture could only unlink the first shard")

        with patch.object(DeleteCacheStrategy, "execute", fail_partway):
            with self.assertRaises(PartialDeletion) as context:
                delete_cached_model(preview)
        self.assertIn(second.name, context.exception.remaining)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            preview_delete(key)
        delete_cached_model(context.exception.preview, retry=True)
        self.assertFalse(second.exists())
        self.assertFalse(first_blob.exists())
        self.assertFalse(second_blob.exists())

    def test_rejects_alias_snapshot_and_escaped_blob(self):
        with tempfile.TemporaryDirectory() as other:
            outside = Path(other) / "outside"
            outside.write_text("do not delete")
            self.link(self.snapshot, "Q4.gguf", outside)
            with self.assertRaisesRegex(ValueError, "outside"):
                preview_delete(CacheKey("llama", "owner/example", "first", "Q4.gguf"))
            self.assertTrue(outside.exists())
        (self.snapshot / "Q4.gguf").unlink()
        alternate = self.repo / "snapshots" / "alias"
        alternate.symlink_to(self.snapshot, target_is_directory=True)
        (self.snapshot / "Q4.gguf").write_text("gguf")
        with self.assertRaisesRegex(ValueError, "cache"):
            preview_delete(CacheKey("llama", "owner/example", "alias", "Q4.gguf"))

    def test_rejects_links_to_non_blob_files_inside_cache(self):
        marker = self.root / "CACHEDIR.TAG"
        marker.write_text("do not delete")
        self.link(self.snapshot, "Q4.gguf", marker)
        with self.assertRaisesRegex(ValueError, "blob directory"):
            preview_delete(CacheKey("llama", "owner/example", "first", "Q4.gguf"))
        self.assertEqual(marker.read_text(), "do not delete")

    def test_cli_cancel_then_delete_refreshes_local_list(self):
        path = self.snapshot / "Q4.gguf"
        path.write_text("gguf")
        commands = ["/models llama", "/model delete 1", "n", "/model delete 1", "y", "/quit"]
        with (patch("builtins.input", side_effect=commands),
              contextlib.redirect_stdout(io.StringIO()) as output):
            cli.run_interactive(StubModel(), backend="stub")
        self.assertFalse(path.exists())
        self.assertIn("Estimated space reclaimed", output.getvalue())
        self.assertIn("Model deletion cancelled.", output.getvalue())
        self.assertIn("Deleted cached model owner/example [first].", output.getvalue())
        self.assertIn("No matching llama models found.", output.getvalue())
