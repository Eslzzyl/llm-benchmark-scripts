from pydantic import BaseModel

from api_client.base import BaseApiClient


class EvaluateResult(BaseModel):
    """
    Represents the result of an evaluation.
    """

    accuracy: float


class BaseBenchmark:
    def __init__(self, task_name: str, report_detail: bool = False):
        self.task_name = task_name
        self.report_detail = report_detail

    def evaluate(
        self, target_client: BaseApiClient, judge_client: BaseApiClient
    ) -> EvaluateResult:
        pass
