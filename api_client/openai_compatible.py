import asyncio
import time

import aiohttp

from api_client.base import APICallResult, APIConfig, BaseApiClient


class OpenaiCompatibleClient(BaseApiClient):
    """
    A client for OpenAI-compatible APIs.
    """

    def __init__(self, config: APIConfig):
        super().__init__(config)

    def send_single_request(self, prompt: str) -> APICallResult:
        """
        Send a single request to the OpenAI-compatible API.
        """

        async def single():
            async with aiohttp.ClientSession() as session:
                return await self._send_request_async(session, prompt)

        return asyncio.run(single())

    def send_batch_request(self, prompts: list[str]) -> list[APICallResult]:
        """
        Send a batch request to the OpenAI-compatible API, respecting batch_size. 返回 dict 列表。
        """

        async def batch(prompts, batch_size):
            results = []
            async with aiohttp.ClientSession() as session:
                for i in range(0, len(prompts), batch_size):
                    batch_prompts = prompts[i : i + batch_size]
                    tasks = [
                        self._send_request_async(session, prompt)
                        for prompt in batch_prompts
                    ]
                    batch_results = await asyncio.gather(*tasks)
                    results.extend(batch_results)
                    # sleep 1 second
                    await asyncio.sleep(1)
            return results

        return asyncio.run(batch(prompts, self.batch_size))

    async def _send_request_async(self, session, prompt: str) -> APICallResult:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        start_time = time.time()
        async with session.post(url, json=payload, headers=headers) as resp:
            resp_json = await resp.json()
            elapsed = time.time() - start_time
            content = resp_json["choices"][0]["message"]["content"]
            usage = resp_json.get("usage", {})
            input_tokens = usage.get("prompt_tokens", None)
            output_tokens = usage.get("completion_tokens", None)
            return APICallResult(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                time=elapsed,
            )

    def judge(self, answer: str, predicted_answer: str) -> bool:
        prompt = self.judge_prompt.format(
            predicted_answer=predicted_answer, reference_answer=answer
        )
        result = self.send_single_request(prompt)
        return result.content.strip().lower() == "true"
