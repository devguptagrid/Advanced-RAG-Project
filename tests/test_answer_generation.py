from unittest.mock import Mock

from omnisearch.generation.answer import generate_answer
from omnisearch.models import Chunk, SourceReference


def test_one_answer_uses_evidence_and_citations_for_both_parts() -> None:
    shortlist = SourceReference("movie", "movie.pdf", page_number=3)
    selection = SourceReference("movie", "movie.pdf", page_number=8)
    evidence = [
        Chunk("shortlist", "Shortlist: Family and Horror.", shortlist),
        Chunk("selection", "Final choice: Horror.", selection),
    ]
    question = "Which genres were shortlisted, and which one was chosen?"
    reply = "The producer shortlisted Family and Horror [S1] and chose Horror [S2]."
    generator = Mock(return_value=reply)

    answer = generate_answer(
        question, evidence, generator,
        subquestions=["Which genres were shortlisted?", "Which genre was chosen?"],
    )

    generator.assert_called_once()
    prompt, = generator.call_args.args
    assert question in prompt
    assert "1. Which genres were shortlisted?\n2. Which genre was chosen?" in prompt
    assert "[S1]\nShortlist: Family and Horror." in prompt
    assert "[S2]\nFinal choice: Horror." in prompt
    assert answer.text == reply
    assert answer.citations == {"S1": shortlist, "S2": selection}
