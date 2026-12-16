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


def test_missing_labels_can_be_resolved_from_quotes_in_the_supplied_evidence() -> None:
    shortlist = SourceReference("movie", "movie.pdf", page_number=3)
    selection = SourceReference("movie", "movie.pdf", page_number=8)
    evidence = [
        Chunk("shortlist", "The shortlist includes Family and\n Horror.", shortlist),
        Chunk("selection", "The producer chose Horror.", selection),
    ]
    reply = "The producer shortlisted Family and Horror and chose Horror."
    generator = Mock(side_effect=[
        reply,
        '```json\n[["S1", "The shortlist includes Family and Horror."], '
        '"The producer chose Horror.", "The producer chose Comedy."]\n```',
    ])

    answer = generate_answer("What was shortlisted and chosen?", evidence, generator)

    assert answer.text == reply
    assert answer.citations == {"S1": shortlist, "S2": selection}
    assert generator.call_count == 2


def test_unmatched_quotes_do_not_create_citations() -> None:
    source = SourceReference("movie", "movie.pdf", page_number=8)
    generator = Mock(side_effect=["The producer chose Comedy.", '["The producer chose Comedy."]'])

    answer = generate_answer(
        "What was chosen?", [Chunk("selection", "The producer chose Horror.", source)], generator
    )

    assert answer.citations == {}


def test_quote_introduction_does_not_hide_the_exact_retrieved_excerpt() -> None:
    source = SourceReference("movie", "movie.pdf", page_number=6)
    evidence = [Chunk("theme", "Focus on themes such as wizard, rebellion,\nsociety, and bravery.", source)]
    generator = Mock(side_effect=[
        "The film uses several themes.",
        '[["S9", "The movie revolves around themes such as wizard, rebellion, society, and bravery."]]',
    ])

    answer = generate_answer("What themes does the movie use?", evidence, generator)

    assert answer.citations == {"S1": source}
