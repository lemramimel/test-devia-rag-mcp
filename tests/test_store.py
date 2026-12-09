import pytest

from src.rag.store import INDEX_SCHEMA, VectorStore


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


def test_collection_absente_malgre_les_meta_index_considere_vide(tmp_path):
    import shutil

    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        store.upsert([_item(1)])
    shutil.rmtree(tmp_path / "idx" / "qdrant")
    with VectorStore(tmp_path / "idx") as store:
        assert store.model is None
        assert store.count() == 0


def test_meta_corrompu_traite_comme_absent(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
    (tmp_path / "idx" / "meta.json").write_text("{pas du json")
    with VectorStore(tmp_path / "idx") as store:
        assert store.model is None


def test_dimension_incoherente_entre_meta_et_collection_traitee_comme_absente(tmp_path):
    import json

    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
    meta = tmp_path / "idx" / "meta.json"
    meta.write_text(json.dumps({"embedding_model": "m/x", "dimension": 7, "schema": INDEX_SCHEMA}))
    with VectorStore(tmp_path / "idx") as store:
        assert store.model is None


def test_dossier_deja_ouvert_leve_une_erreur_claire(tmp_path):
    from src.rag.store import IndexLockedError

    with VectorStore(tmp_path / "idx"), pytest.raises(IndexLockedError, match="idx"):
        VectorStore(tmp_path / "idx")


def test_enregistrements_et_mise_a_jour_de_payload(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        store.upsert([_item(1)])
        store.set_payload(_item(1)[0], {"file": "f1.md", "n": 99})
        assert store.records() == {_item(1)[0]: {"file": "f1.md", "n": 99}}
        assert store.dimension == 3


def test_recherche_par_similarite_renvoie_id_score_et_payload(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        store.upsert(
            [
                (_item(1)[0], [1.0, 0.0, 0.0], {"file": "a.md"}),
                (_item(2)[0], [0.0, 1.0, 0.0], {"file": "b.md"}),
            ]
        )
        resultats = store.search([1.0, 0.1, 0.0], limit=5)
    assert [r[0] for r in resultats] == [_item(1)[0], _item(2)[0]]
    assert resultats[0][1] > resultats[1][1]
    assert resultats[0][2] == {"file": "a.md"}


def test_recherche_sur_index_vide(tmp_path):
    with VectorStore(tmp_path / "idx") as store:
        assert store.search([1.0, 0.0, 0.0], limit=3) == []


def test_index_d_un_ancien_format_est_considere_absent(tmp_path):
    import json

    with VectorStore(tmp_path / "idx") as store:
        store.reset("m/x", dim=3)
        assert store.model == "m/x"
    meta = tmp_path / "idx" / "meta.json"
    donnees = json.loads(meta.read_text())
    assert donnees["schema"] >= 2
    del donnees["schema"]
    meta.write_text(json.dumps(donnees))
    with VectorStore(tmp_path / "idx") as store:
        assert store.model is None
