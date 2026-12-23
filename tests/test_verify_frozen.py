import hashlib
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("vf", Path(__file__).resolve().parents[1] / "scripts/verify_frozen.py")
vf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vf)


def test_detects_every_kind_of_change(tmp_path):
    folder = tmp_path / "data/benchmarks/x"
    folder.mkdir(parents=True)
    file = folder / "a.tsv"
    file.write_text("one")
    file.chmod(0o444)
    manifest = tmp_path / "m.sha256"
    manifest.write_text(f"{hashlib.sha256(b'one').hexdigest()}  data/benchmarks/x/a.tsv\n")
    assert vf.verify(manifest, tmp_path) == []

    (folder / "b.tsv").write_text("new")
    assert vf.verify(manifest, tmp_path) == ["unlisted: data/benchmarks/x/b.tsv"]
    (folder / "b.tsv").unlink()

    file.chmod(0o644)
    assert vf.verify(manifest, tmp_path) == ["writable: data/benchmarks/x/a.tsv"]
    file.write_text("two")
    assert vf.verify(manifest, tmp_path) == ["changed: data/benchmarks/x/a.tsv"]
    file.unlink()
    assert vf.verify(manifest, tmp_path) == ["missing: data/benchmarks/x/a.tsv"]


def test_a_repeated_id_inside_a_partition_is_reported():
    """Permanent (D65): the first M4 draw put two ATT&CK items into GRPO twice."""
    assert vf.within_pool_duplicates({"grpo": ["a", "b"], "sft": ["c"]}) == []
    assert vf.within_pool_duplicates({"grpo": ["a", "b", "a"], "sft": ["c"]}) == ["duplicate ids inside grpo: 1"]
