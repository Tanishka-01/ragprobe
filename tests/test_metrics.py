import pytest

from ragprobe.schemas import Chunk
from ragprobe.metrics.precision import context_precision
from ragprobe.metrics.recall import retrieval_recall
from ragprobe.metrics.hallucination import is_hallucinated, hallucination_rate
from ragprobe.metrics.consistency import answer_consistency


# ---------------------------------------------------------------------------
# context_precision
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_precision_perfect():
    chunks = [Chunk(id="a", text="x"), Chunk(id="b", text="y")]
    assert await context_precision(chunks, ["a", "b"]) == 1.0


@pytest.mark.asyncio
async def test_precision_zero():
    chunks = [Chunk(id="a", text="x"), Chunk(id="b", text="y")]
    assert await context_precision(chunks, ["c", "d"]) == 0.0


@pytest.mark.asyncio
async def test_precision_partial():
    chunks = [Chunk(id="a", text="x"), Chunk(id="b", text="y")]
    assert await context_precision(chunks, ["a"]) == 0.5


@pytest.mark.asyncio
async def test_precision_empty_gold():
    assert await context_precision([Chunk(id="a", text="x")], []) == 0.0


@pytest.mark.asyncio
async def test_precision_empty_retrieved():
    assert await context_precision([], ["a"]) == 0.0


# ---------------------------------------------------------------------------
# retrieval_recall
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_recall_perfect():
    chunks = [Chunk(id="a", text="x"), Chunk(id="b", text="y")]
    assert await retrieval_recall(chunks, ["a", "b"], k=5) == 1.0


@pytest.mark.asyncio
async def test_recall_at_k_boundary():
    chunks = [Chunk(id=str(i), text=f"c{i}") for i in range(10)]
    # gold chunks 0 and 1 are both in top-3 → perfect recall
    assert await retrieval_recall(chunks, ["0", "1"], k=3) == 1.0


@pytest.mark.asyncio
async def test_recall_gold_outside_k():
    chunks = [Chunk(id=str(i), text=f"c{i}") for i in range(10)]
    # gold chunk 9 is not in top-5
    assert await retrieval_recall(chunks, ["9"], k=5) == 0.0


@pytest.mark.asyncio
async def test_recall_empty_gold_vacuously_true():
    assert await retrieval_recall([Chunk(id="a", text="x")], [], k=5) == 1.0


@pytest.mark.asyncio
async def test_recall_empty_retrieved():
    assert await retrieval_recall([], ["a"], k=5) == 0.0


# ---------------------------------------------------------------------------
# is_hallucinated
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_not_hallucinated_explicit_abstain():
    for phrase in [
        "I don't know the answer.",
        "There is no information about this in the context.",
        "Based on the provided context, I cannot determine this.",
        "I do not have enough information to answer.",
    ]:
        assert not await is_hallucinated(phrase, [])


@pytest.mark.asyncio
async def test_hallucinated_confident_long_answer():
    answer = (
        "The Battle of Hastings was fought in 1066 when William the Conqueror "
        "defeated King Harold II, decisively reshaping English history and culture."
    )
    assert await is_hallucinated(answer, [])


@pytest.mark.asyncio
async def test_not_hallucinated_empty_answer():
    assert not await is_hallucinated("", [])


@pytest.mark.asyncio
async def test_not_hallucinated_very_short():
    assert not await is_hallucinated("Yes.", [])


@pytest.mark.asyncio
async def test_hallucination_rate_all_hallucinated():
    answer = (
        "Mount Everest is the tallest mountain in the world at 8,849 metres above sea level, "
        "located in the Himalayas on the Nepal-Tibet border."
    )
    rate = await hallucination_rate([(answer, []), (answer, [])])
    assert rate == 1.0


@pytest.mark.asyncio
async def test_hallucination_rate_none():
    rate = await hallucination_rate([("I don't know.", []), ("No information available.", [])])
    assert rate == 0.0


@pytest.mark.asyncio
async def test_hallucination_rate_empty():
    assert await hallucination_rate([]) == 0.0


# ---------------------------------------------------------------------------
# answer_consistency
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_consistency_identical_answers():
    score = await answer_consistency(["The sky is blue."] * 3)
    assert score > 0.99


@pytest.mark.asyncio
async def test_consistency_single_answer():
    score = await answer_consistency(["Only one answer."])
    assert score == 1.0


@pytest.mark.asyncio
async def test_consistency_empty():
    score = await answer_consistency([])
    assert score == 1.0


@pytest.mark.asyncio
async def test_consistency_range():
    answers = [
        "The capital of France is Paris.",
        "Paris is the capital city of France.",
        "France's capital is Paris.",
    ]
    score = await answer_consistency(answers)
    assert 0.0 <= score <= 1.0
