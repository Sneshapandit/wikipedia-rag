import numpy as np
import pytest

import rag_model
from rag_model import RetrievedChunk, WikipediaRAG


class FakeEmbedder:
    """Embeds text as word counts over a small vocabulary."""

    vocabulary = ["python", "language", "turing", "computer", "football"]

    def encode(self, texts, **kwargs):
        vectors = np.array(
            [[text.lower().count(word) for word in self.vocabulary] for text in texts], dtype="float32"
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


@pytest.fixture
def rag(monkeypatch):
    monkeypatch.setattr(WikipediaRAG, "_load_embedding_model", staticmethod(lambda name: FakeEmbedder()))
    monkeypatch.setattr(rag_model.wikipedia, "search", lambda term, results: ["Alan Turing"])
    system = WikipediaRAG()
    system.add_documents([
        ("Alan Turing", "Alan Turing was an English mathematician. Turing is known for early computer science work in Cambridge."),
        ("Football", "Football is a team sport played by two teams. Football is popular all over the world, on every continent."),
    ])
    return system


@pytest.mark.parametrize("query, topic", [
    ("Who is Alan Turing?", "Alan Turing"),
    ("Who was Alan Turing?", "Alan Turing"),
    ("What are neural networks?", "Neural networks"),
    ("Tell me about the DNA molecule", "The DNA molecule"),
])
def test_topic_keeps_its_capital_letters(query, topic):
    assert WikipediaRAG.extract_topic_from_query(query) == topic


def test_chunks_overlap():
    chunks = WikipediaRAG.chunk_text(" ".join(f"word{i}" for i in range(300)), chunk_size=180, overlap=40)
    assert len(chunks) == 2
    assert chunks[1].startswith("word140 ")


def test_clean_text_keeps_ordinary_sentences():
    assert WikipediaRAG.clean_text("She studied at Oxford University[3] in 1950.") == "She studied at Oxford University in 1950."


def test_answer_comes_from_the_matching_source(rag):
    result = rag.answer_question("Who was Alan Turing?", augment_with_search=False)
    assert result.status == "answered"
    assert {item["source"] for item in result.contexts} == {"Alan Turing"}
    assert "mathematician" in result.answer


def test_answer_adds_no_invented_facts():
    context = RetrievedChunk("Asha Rao is the recipient of a national science award for physics.", "Asha Rao", 0.9)
    answer = WikipediaRAG.build_grounded_answer("Who is Asha Rao?", [context])
    assert answer == context.text


def test_unrelated_question_is_not_answered(rag, monkeypatch):
    monkeypatch.setattr(rag_model.wikipedia, "search", lambda term, results: [])
    result = rag.answer_question("zebra habitats", augment_with_search=False)
    assert result.status == "no_match"
    assert result.contexts == []


def test_empty_question(rag):
    assert rag.answer_question("   ").status == "empty_query"


def test_source_filter_still_works_when_many_topics_are_loaded(rag):
    rag.add_documents([
        (f"Turing copy {n}", "Turing Turing Turing. " + f"Page number {n} repeats the same name so that it ranks first in the results.")
        for n in range(30)
    ])
    results = rag.retrieve_for_sources("Turing", allowed_sources=["Alan Turing"], k=1)
    assert [item.source for item in results] == ["Alan Turing"]
