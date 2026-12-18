"""Tests for reasoning format grading with custom tags."""

import pytest

from openjudge.graders.format.reasoning_format import ReasoningFormatGrader


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "score"),
    [
        ("<assistant.think>first\nsecond</assistant.think><result.final>42</result.final>", 1.0),
        ("<assistantXthink>first</assistantXthink><result.final>42</result.final>", 0.0),
        ("<assistant.think>first</assistant.think><resultXfinal>42</resultXfinal>", 0.0),
    ],
)
async def test_custom_reasoning_tags_are_literal(response: str, score: float) -> None:
    """A dot in the configured tag matches only the literal dot."""
    grader = ReasoningFormatGrader(think_token="assistant.think", answer_token="result.final")
    result = await grader.aevaluate(response=response)
    assert result.score == score
