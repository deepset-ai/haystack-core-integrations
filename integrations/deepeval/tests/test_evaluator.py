import copy
import os
from dataclasses import dataclass

import pytest
from deepeval.evaluate.types import EvaluationResult, TestResult
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from haystack import DeserializationError

from haystack_integrations.components.evaluators.deepeval import DeepEvalEvaluator
from haystack_integrations.components.evaluators.deepeval import evaluator as deepeval_evaluator_module
from haystack_integrations.components.evaluators.deepeval.metrics import DeepEvalMetric, InputConverters

DEFAULT_QUESTIONS = [
    "Which is the most popular global sport?",
    "Who created the Python language?",
]
DEFAULT_CONTEXTS = [
    [
        (
            "The popularity of sports can be measured in various ways, including TV viewership, social media "
            "presence, number of participants, and economic impact. Football is undoubtedly the world's most popular "
            "sport with major events like the FIFA World Cup and sports personalities like Ronaldo and Messi, "
            "drawing a followership of more than 4 billion people."
        )
    ],
    [
        (
            "Python, created by Guido van Rossum in the late 1980s, is a high-level general-purpose programming "
            "language. Its design philosophy emphasizes code readability, and its language constructs aim to help "
            "programmers write clear, logical code for both small and large-scale software projects."
        )
    ],
]
DEFAULT_RESPONSES = [
    "Football is the most popular sport with around 4 billion followers worldwide",
    "Python language was created by Guido van Rossum.",
]
DEFAULT_GROUND_TRUTHS = [
    "Football is the most popular sport with over 4 billion followers worldwide. It's horrible...",
    "Python language was created by the seventh son of the seventh son.",
]


@dataclass(frozen=True)
class Unserializable:
    something: str


@dataclass(frozen=True)
class MockResult:
    score: float
    reason: str | None = None
    score_breakdown: dict[str, float] | None = None


# Only returns results for the passed metrics.
class MockBackend:
    def __init__(self, metric: DeepEvalMetric) -> None:
        self.metric = metric

    def eval(self, test_cases, metric) -> EvaluationResult:
        assert isinstance(metric, BaseMetric)

        output_map = {
            DeepEvalMetric.ANSWER_RELEVANCY: [MockResult(0.5, "1")],
            DeepEvalMetric.FAITHFULNESS: [MockResult(0.1, "2")],
            DeepEvalMetric.CONTEXTUAL_PRECISION: [MockResult(0.2, "3")],
            DeepEvalMetric.CONTEXTUAL_RECALL: [MockResult(35, "4")],
            DeepEvalMetric.CONTEXTUAL_RELEVANCE: [MockResult(1.5, "5")],
        }

        out = []
        for x in test_cases:
            r = TestResult(
                name=x.name or "",
                success=False,
                metrics_data=copy.deepcopy(output_map[self.metric]),  # type: ignore
                conversational=False,
                input=x.input,
                actual_output=x.actual_output,
                expected_output=x.expected_output,
                context=x.context,
                retrieval_context=x.retrieval_context,
            )
            out.append(r)
        return EvaluationResult(test_results=out, confident_link=None, test_run_id=None)


class MockAsyncBackend:
    """Async wrapper around `MockBackend` for `run_async` tests."""

    def __init__(self, metric: DeepEvalMetric) -> None:
        self._backend = MockBackend(metric)
        self.max_concurrent: int | None = None

    async def eval(self, test_cases, metric, max_concurrent) -> EvaluationResult:
        self.max_concurrent = max_concurrent
        return self._backend.eval(test_cases, metric)


def test_evaluator_metric_init_params(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    evaluator = DeepEvalEvaluator(DeepEvalMetric.ANSWER_RELEVANCY, metric_params={"model": "gpt-4o"})
    assert evaluator._backend_metric.evaluation_model == "gpt-4o"

    with pytest.raises(ValueError, match="Invalid init parameters"):
        DeepEvalEvaluator(DeepEvalMetric.FAITHFULNESS, metric_params={"role": "village idiot"})

    with pytest.raises(ValueError, match="expected init parameters"):
        DeepEvalEvaluator(DeepEvalMetric.CONTEXTUAL_RECALL)


def test_evaluator_serde(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    init_params = {
        "metric": DeepEvalMetric.ANSWER_RELEVANCY,
        "metric_params": {"model": "gpt-4o"},
        "max_concurrent": 2,
    }
    evaluator = DeepEvalEvaluator(**init_params)
    serde_data = evaluator.to_dict()
    new_eval = DeepEvalEvaluator.from_dict(serde_data)

    assert evaluator.metric == new_eval.metric
    assert evaluator.metric_params == new_eval.metric_params
    assert new_eval.max_concurrent == 2
    assert isinstance(new_eval._backend_metric, type(evaluator._backend_metric))

    with pytest.raises(DeserializationError, match=r"cannot serialize the metric parameters"):
        evaluator.metric_params["model"] = Unserializable("")
        evaluator.to_dict()


@pytest.mark.parametrize(
    "metric, inputs, params",
    [
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": [""], "contexts": [[""]], "responses": [""]},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.FAITHFULNESS,
            {"questions": [""], "contexts": [[""]], "responses": [""]},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_PRECISION,
            {"questions": [""], "contexts": [[""]], "responses": [""], "ground_truths": [""]},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RECALL,
            {"questions": [""], "contexts": [[""]], "responses": [""], "ground_truths": [""]},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RELEVANCE,
            {"questions": [""], "contexts": [[""]], "responses": [""]},
            {"model": "gpt-4o"},
        ),
    ],
)
def test_evaluator_valid_inputs(metric, inputs, params, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    init_params = {
        "metric": metric,
        "metric_params": params,
    }
    evaluator = DeepEvalEvaluator(**init_params)
    InputConverters.validate_input_parameters(evaluator.metric, evaluator.descriptor.input_parameters, inputs)


@pytest.mark.parametrize(
    "metric, inputs, error_string, params",
    [
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": [], "contexts": [], "responses": []},
            "expected init parameters but got none",
            None,
        ),
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": {}, "contexts": [], "responses": []},
            "to be a collection of type 'list'",
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": [], "contexts": [], "responses": []},
            "Invalid init parameters",
            {"role": "chatbot"},
        ),
        (
            DeepEvalMetric.FAITHFULNESS,
            {"questions": [1], "contexts": [2], "responses": [3]},
            "expects inputs to be of type 'str'",
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.FAITHFULNESS,
            {"questions": [], "contexts": [[]], "responses": []},
            "Mismatching counts ",
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RECALL,
            {"questions": [], "contexts": [], "responses": []},
            "expected input parameter ",
            {"model": "gpt-4o"},
        ),
    ],
)
def test_evaluator_invalid_inputs(metric, inputs, error_string, params, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    with pytest.raises(ValueError, match=error_string):
        init_params = {
            "metric": metric,
            "metric_params": params,
        }
        evaluator = DeepEvalEvaluator(**init_params)
        _ = evaluator.run(**inputs)


# This test validates the expected outputs of the evaluator.
# Each output is parameterized as a list of tuples, where each tuple is
# (name, score, explanation). The name and explanation are optional. If
# the name is None, then the metric name is used.
@pytest.mark.parametrize(
    "metric, inputs, expected_outputs, metric_params",
    [
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            [[(None, 0.5, "1")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.FAITHFULNESS,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            [[(None, 0.1, "2")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_PRECISION,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            [[(None, 0.2, "3")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RECALL,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            [[(None, 35, "4")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RELEVANCE,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            [[(None, 1.5, "5")]] * 2,
            {"model": "gpt-4o"},
        ),
    ],
)
def test_evaluator_outputs(metric, inputs, expected_outputs, metric_params, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    init_params = {
        "metric": metric,
        "metric_params": metric_params,
    }
    evaluator = DeepEvalEvaluator(**init_params)
    evaluator._backend_callable = lambda testcases, metrics: MockBackend(metric).eval(testcases, metrics)
    results = evaluator.run(**inputs)["results"]

    assert isinstance(results, type(expected_outputs))
    assert len(results) == len(expected_outputs)

    for r, o in zip(results, expected_outputs, strict=True):
        assert len(r) == len(o)

        expected = {(name if name is not None else str(metric), score, exp) for name, score, exp in o}
        got = {(x["name"], x["score"], x["explanation"]) for x in r}
        assert got == expected


@pytest.mark.parametrize(
    "metric, inputs, expected_outputs, metric_params",
    [
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            [[(None, 0.5, "1")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.FAITHFULNESS,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            [[(None, 0.1, "2")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_PRECISION,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            [[(None, 0.2, "3")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RECALL,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            [[(None, 35, "4")]] * 2,
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RELEVANCE,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            [[(None, 1.5, "5")]] * 2,
            {"model": "gpt-4o"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_evaluator_outputs_async(metric, inputs, expected_outputs, metric_params, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    init_params = {
        "metric": metric,
        "metric_params": metric_params,
        "max_concurrent": 2,
    }
    evaluator = DeepEvalEvaluator(**init_params)
    backend = MockAsyncBackend(metric)
    evaluator._backend_callable_async = backend.eval
    results = (await evaluator.run_async(**inputs))["results"]

    assert backend.max_concurrent == 2

    assert isinstance(results, type(expected_outputs))
    assert len(results) == len(expected_outputs)

    for r, o in zip(results, expected_outputs, strict=True):
        assert len(r) == len(o)

        expected = {(name if name is not None else str(metric), score, exp) for name, score, exp in o}
        got = {(x["name"], x["score"], x["explanation"]) for x in r}
        assert got == expected


@pytest.mark.asyncio
async def test_invoke_deepeval_async(monkeypatch):
    """The async helper should evaluate each test case concurrently with a copied metric."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    metric = DeepEvalMetric.ANSWER_RELEVANCY
    evaluator = DeepEvalEvaluator(metric, metric_params={"model": "gpt-4o"})
    test_cases = [
        LLMTestCase(input="Which sport?", actual_output="Football."),
        LLMTestCase(input="Who created Python?", actual_output="Guido van Rossum."),
    ]

    class FakeMetric:
        def __init__(self):
            self.score = 0.8
            self.reason = "looks good"

        async def a_measure(self, test_case: LLMTestCase) -> None:
            pass

    def fake_copy_metrics(_metrics: list):
        return [FakeMetric()]

    monkeypatch.setattr(deepeval_evaluator_module, "copy_metrics", fake_copy_metrics)
    result = await DeepEvalEvaluator._invoke_deepeval_async(test_cases, evaluator._backend_metric, max_concurrent=2)

    assert len(result.test_results) == 2
    for test_case, test_result in zip(test_cases, result.test_results, strict=True):
        assert test_result.input == test_case.input
        assert test_result.actual_output == test_case.actual_output
        assert test_result.metrics_data[0].name == "FakeMetric"
        assert test_result.metrics_data[0].score == 0.8
        assert test_result.metrics_data[0].reason == "looks good"


def test_run_keeps_results_in_input_order(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    responses = ["first", "second", "third"]

    # In async mode, DeepEval returns results in the order the test cases finish,
    # and records each result's input position in `TestResult.index`.
    def fake_evaluate(test_cases, **_kwargs):
        out = [
            TestResult(
                name="",
                success=True,
                metrics_data=[MockResult(float(i), test_case.actual_output)],  # type: ignore
                conversational=False,
                index=i,
                input=test_case.input,
                actual_output=test_case.actual_output,
            )
            for i, test_case in enumerate(test_cases)
        ]
        return EvaluationResult(test_results=out[::-1], confident_link=None, test_run_id=None)

    monkeypatch.setattr(deepeval_evaluator_module, "evaluate", fake_evaluate)
    evaluator = DeepEvalEvaluator(DeepEvalMetric.ANSWER_RELEVANCY, metric_params={"model": "gpt-4o"})
    results = evaluator.run(questions=["q1", "q2", "q3"], contexts=[["c"]] * 3, responses=responses)["results"]

    assert [r[0]["explanation"] for r in results] == responses
    assert [r[0]["score"] for r in results] == [0.0, 1.0, 2.0]


# This integration test validates the evaluator by running it against the
# OpenAI API. It is parameterized by the metric, the inputs to the evalutor
# and the metric parameters.
@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
@pytest.mark.integration
@pytest.mark.parametrize(
    "metric, inputs, metric_params",
    [
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.FAITHFULNESS,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_PRECISION,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RECALL,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RELEVANCE,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            {"model": "gpt-4o"},
        ),
    ],
)
def test_integration_run(metric, inputs, metric_params):
    init_params = {
        "metric": metric,
        "metric_params": metric_params,
    }
    evaluator = DeepEvalEvaluator(**init_params)
    output = evaluator.run(**inputs)

    assert isinstance(output, dict)
    assert len(output) == 1
    assert "results" in output
    assert len(output["results"]) == len(next(iter(inputs.values())))


# This integration test validates the async evaluator by running it against the
# OpenAI API. It is parameterized by the metric, the inputs to the evaluator
# and the metric parameters.
@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metric, inputs, metric_params",
    [
        (
            DeepEvalMetric.ANSWER_RELEVANCY,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.FAITHFULNESS,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_PRECISION,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RECALL,
            {
                "questions": DEFAULT_QUESTIONS,
                "contexts": DEFAULT_CONTEXTS,
                "responses": DEFAULT_RESPONSES,
                "ground_truths": DEFAULT_GROUND_TRUTHS,
            },
            {"model": "gpt-4o"},
        ),
        (
            DeepEvalMetric.CONTEXTUAL_RELEVANCE,
            {"questions": DEFAULT_QUESTIONS, "contexts": DEFAULT_CONTEXTS, "responses": DEFAULT_RESPONSES},
            {"model": "gpt-4o"},
        ),
    ],
)
async def test_integration_run_async(metric, inputs, metric_params):
    init_params = {
        "metric": metric,
        "metric_params": metric_params,
    }
    evaluator = DeepEvalEvaluator(**init_params)
    output = await evaluator.run_async(**inputs)

    assert isinstance(output, dict)
    assert len(output) == 1
    assert "results" in output
    assert len(output["results"]) == len(next(iter(inputs.values())))
