import pytest
from src.rag.store import VectorStore


def _item(i: int, dim: int = 3):
    return (
        f"00000000-0000-0000-0000-{i:012d}",
        [0.1 * (i + 1)] * dim,
        {"file": f"f{i}.md", "n": i},
    )


def test_index_neuf_sans_modele(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        assert store.model is None
        assert store.count() == 0


def test_reset_puis_upsert_puis_relecture_apres_reouverture(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        store.upsert([_item(1), _item(2)])
        assert store.count() == 2
    with VectorStore(tmp_path / "idx") as store:
        assert store.model == "m/x"
        assert store.count() == 2
        assert {p["file"] for p in store.payloads()} == {"f1.md", "f2.md"}


def test_upsert_est_idempotent(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        store.upsert([_item(1)])
        store.upsert([_item(1)])
        assert store.count() == 1
        assert store.ids() == {_item(1)[0]}


def test_suppression_par_identifiant(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        store.upsert([_item(1), _item(2), _item(3)])
        store.delete({_item(1)[0], _item(3)[0]})
        assert store.ids() == {_item(2)[0]}
        store.delete(set())
        assert store.count() == 1


def test_reset_vide_l_index_et_change_de_modele(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        store.upsert([_item(1)])
        store.reset("m/y", dim=5)
        assert store.count() == 0
        assert store.model == "m/y"
        store.upsert([_item(2, dim=5)])
        assert store.count() == 1


def test_upsert_sans_reset_prealable_refuse(tmp_path):
    with VectorStore(tmp_path / "idx") as store, pytest.raises(RuntimeError, match="reset"):
        store.upsert([_item(1)])
