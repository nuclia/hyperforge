from hyperforge.harness import TurnRequest, TurnResult


def test_turn_request_initializes_independent_collections():
    first = TurnRequest(question="First question", session_id="session")
    second = TurnRequest(question="Second question", session_id="session")

    assert first.arguments == {}
    assert second.arguments == {}
    assert first.question_id != second.question_id

    first.arguments["format"] = "Be concise."
    assert second.arguments == {}

    res1 = TurnResult(question_id=first.question_id, question=first.question)
    res2 = TurnResult(question_id=second.question_id, question=second.question)
    res1.future_questions.append("Next?")
    assert res2.future_questions == []
