from pydantic import BaseModel


class APICallResult(BaseModel):
    content: str
    input_tokens: int
    output_tokens: int
    time: float


class APIConfig(BaseModel):
    api_key: str
    base_url: str
    model: str
    system_prompt: str = "You are a helpful assistant."
    temperature: float = 0.0
    batch_size: int = 1


JUDGE_PROMPT = """
Check whether the provided answer is equivalent to the reference answer (for example, mathematically equivalent):  

Answer: {predicted_answer}
Reference answer: {reference_answer}

Return "true" if they are the same, otherwise return "false". Do not return anything else.
"""


class BaseApiClient:
    """
    A generic LLM API client.
    """

    def __init__(self, config: APIConfig):
        self.api_key = config.api_key
        self.base_url = config.base_url
        self.system_prompt = config.system_prompt
        self.model = config.model
        self.temperature = config.temperature
        self.batch_size = config.batch_size
        self.judge_prompt = JUDGE_PROMPT

    def send_single_request(self, prompt: str) -> APICallResult:
        # Code to send a request to the LLM API
        pass

    def send_batch_request(self, prompts: list[str]) -> list[APICallResult]:
        # Code to send a batch request to the LLM API
        pass

    def judge(self, answer: str, predicted_answer: str) -> bool:
        pass
