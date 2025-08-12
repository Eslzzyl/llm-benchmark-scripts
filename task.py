import json

from pydantic import BaseModel

from api_client.base import APIConfig


class ModelInfo(BaseModel):
    name: str
    provider: str
    config: APIConfig


class TaskConfig(BaseModel):
    name: str
    report_detail: bool
    target_model: ModelInfo
    judge_model: ModelInfo
    benchmarks: list[str]


def parse_task_config(config_json_path: str) -> TaskConfig:
    with open(config_json_path, "r") as f:
        config_dict = json.load(f)
    return TaskConfig(**config_dict)
