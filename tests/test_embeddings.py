from types import SimpleNamespace

import openai
import pytest

from src.rag.embeddings import EmbeddingError, OpenRouterEmbedder, make_openrouter_client


class FakeClient:
    def __init__(self, dim=4, error=None, inverse=False, short=False):
        self.embeddings = self
        self.dim, self.error, self.inverse, self.short = dim, error, inverse, short
        self.calls: list[dict] = []

    def create(self, model, input, **kwargs):
        self.calls.append({"model": model, "input": list(input)})
        if self.error:
            raise self.error
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t))] * self.dim)
            for i, t in enumerate(input)
        ]
        if self.short:
            data = data[:-1]
        if self.inverse:
            data.reverse()
        return SimpleNamespace(data=data)


def test_un_vecteur_par_texte_dans_l_ordre():
    emb = OpenRouterEmbedder(FakeClient(), "m/x")
    assert emb.embed(["a", "bbb", "cc"]) == [[1.0] * 4, [3.0] * 4, [2.0] * 4]


def test_ordre_restaure_si_la_reponse_est_inversee():
    emb = OpenRouterEmbedder(FakeClient(inverse=True), "m/x")
    assert [v[0] for v in emb.embed(["a", "bbb", "cc"])] == [1.0, 3.0, 2.0]


def test_envoi_par_lots_avec_le_bon_modele():
    client = FakeClient()
    emb = OpenRouterEmbedder(client, "qwen/test", batch_size=2)
    assert len(emb.embed(["a", "b", "c", "d", "e"])) == 5
    assert [len(c["input"]) for c in client.calls] == [2, 2, 1]
    assert {c["model"] for c in client.calls} == {"qwen/test"}
    assert emb.model == "qwen/test"


def test_liste_vide_aucun_appel():
    client = FakeClient()
    assert OpenRouterEmbedder(client, "m/x").embed([]) == []
    assert client.calls == []


def test_erreur_du_fournisseur_devient_embedding_error_avec_le_modele():
    emb = OpenRouterEmbedder(FakeClient(error=openai.OpenAIError("boom")), "m/x")
    with pytest.raises(EmbeddingError, match="m/x"):
        emb.embed(["a"])


def test_reponse_incomplete_refusee():
    emb = OpenRouterEmbedder(FakeClient(short=True), "m/x")
    with pytest.raises(EmbeddingError):
        emb.embed(["a", "b"])


def test_taille_de_lot_invalide_refusee():
    with pytest.raises(ValueError):
        OpenRouterEmbedder(FakeClient(), "m/x", batch_size=0)


def test_client_pointe_vers_openrouter_avec_reessais():
    client = make_openrouter_client("sk-test")
    assert str(client.base_url).startswith("https://openrouter.ai/api/v1")
    assert client.max_retries >= 2


def test_vecteurs_de_dimensions_differentes_refuses():
    class Heterogene(FakeClient):
        def create(self, model, input, **kwargs):
            reponse = super().create(model, input, **kwargs)
            reponse.data[-1].embedding = [0.0]
            return reponse

    with pytest.raises(EmbeddingError, match="dimension"):
        OpenRouterEmbedder(Heterogene(), "m/x").embed(["a", "b"])


def test_dimension_changeante_entre_deux_lots_refusee():
    class Derive(FakeClient):
        def create(self, model, input, **kwargs):
            reponse = super().create(model, input, **kwargs)
            self.dim += 1
            return reponse

    with pytest.raises(EmbeddingError, match="dimension"):
        OpenRouterEmbedder(Derive(), "m/x", batch_size=1).embed(["a", "b"])


def test_e5_prefixe_les_documents_et_les_requetes():
    client = FakeClient()
    emb = OpenRouterEmbedder(client, "intfloat/multilingual-e5-large")
    emb.embed(["un document"])
    emb.embed_query("une question")
    assert client.calls[0]["input"] == ["passage: un document"]
    assert client.calls[1]["input"] == ["query: une question"]


def test_qwen3_donne_une_instruction_a_la_requete_seulement():
    client = FakeClient()
    emb = OpenRouterEmbedder(client, "qwen/qwen3-embedding-8b")
    emb.embed(["un document"])
    emb.embed_query("une question")
    assert client.calls[0]["input"] == ["un document"]
    requete = client.calls[1]["input"][0]
    assert requete.startswith("Instruct: ") and requete.endswith("\nQuery:une question")


def test_modele_inconnu_aucun_prefixe():
    client = FakeClient()
    emb = OpenRouterEmbedder(client, "autre/modele")
    emb.embed(["doc"])
    emb.embed_query("q")
    assert [c["input"] for c in client.calls] == [["doc"], ["q"]]


def test_embed_query_renvoie_un_vecteur_et_propage_les_erreurs():
    assert len(OpenRouterEmbedder(FakeClient(dim=4), "m/x").embed_query("q")) == 4
    with pytest.raises(EmbeddingError):
        OpenRouterEmbedder(FakeClient(error=openai.OpenAIError("x")), "m/x").embed_query("q")
