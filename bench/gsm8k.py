# https://huggingface.co/datasets/openai/gsm8k

import json
import os
import re

from datasets import load_dataset
from rich import print
from tqdm import tqdm

from api_client.base import BaseApiClient
from bench.base import BaseBenchmark, EvaluateResult


def load():
    dataset = load_dataset(
        "openai/gsm8k", "main", split="test", cache_dir="./bench_data/datasets"
    )
    return [dict(question=each["question"], answer=each["answer"]) for each in dataset]


def extract_answer(text):
    if not text:
        return None
    match = re.search(r"####\s*(.*)", text)
    if match:
        return match.group(1).strip()
    return None


class GSM8K(BaseBenchmark):
    def __init__(self, task_name: str, report_detail: bool = False):
        super().__init__(task_name=task_name, report_detail=report_detail)
        self.questions = load()
        self.finished_questions = self.load_finished_questions()

    def get_run_file(self):
        run_dir = "./bench_data/runs/gsm8k"
        os.makedirs(run_dir, exist_ok=True)
        return os.path.join(run_dir, f"{self.task_name}.json")

    def load_finished_questions(self):
        run_file = self.get_run_file()
        if os.path.exists(run_file):
            with open(run_file, "r", encoding="utf-8") as f:
                try:
                    finished = json.load(f)
                except Exception:
                    finished = {}
            return finished
        return {}

    def save_finished_question(self, idx: int, result_dict: dict):
        run_file = self.get_run_file()
        if os.path.exists(run_file):
            with open(run_file, "r", encoding="utf-8") as f:
                try:
                    finished = json.load(f)
                except Exception:
                    finished = {}
        else:
            finished = {}
        finished[str(idx)] = result_dict
        with open(run_file, "w", encoding="utf-8") as f:
            json.dump(finished, f, ensure_ascii=False, indent=2)

    def calculate_accuracy(self):
        total = len(self.questions)
        correct = sum(1 for q in self.questions if q.get("correct"))
        return correct / total if total > 0 else 0

    def evaluate(
        self, target_client: BaseApiClient, judge_client: BaseApiClient
    ) -> EvaluateResult:
        batch_size = target_client.batch_size
        num_questions = len(self.questions)
        batch_prompts = []
        batch_indices = []
        for idx, test_question in tqdm(
            enumerate(self.questions), total=num_questions, desc="Evaluating GSM8K"
        ):
            if str(idx) in self.finished_questions:
                finished_result = self.finished_questions[str(idx)]
                test_question.update(finished_result)
                continue
            prompt = (
                "Solve the following problem, and provide the answer at the end: first ####, then a space with the final answer. Example: #### 72\n\n"
                + test_question["question"]
            )
            batch_prompts.append(prompt)
            batch_indices.append(idx)
            if len(batch_prompts) == batch_size or idx == num_questions - 1:
                try:
                    results = target_client.send_batch_request(batch_prompts)
                except Exception as e:
                    print(f"Error occurred: {e}")
                    results = [None] * len(batch_prompts)
                for bidx, result in enumerate(results):
                    content = result.content if result else None
                    predicted_answer = extract_answer(content) if content else None
                    test_q = self.questions[batch_indices[bidx]]
                    test_q["predicted_answer"] = predicted_answer
                    test_q["model_outputs"] = content
                    gold_answer = extract_answer(test_q["answer"])
                    if predicted_answer is not None:
                        test_q["correct"] = judge_client.judge(
                            gold_answer, predicted_answer
                        )
                    else:
                        test_q["correct"] = False
                    self.save_finished_question(
                        batch_indices[bidx],
                        {
                            "answer": gold_answer,
                            "predicted_answer": predicted_answer,
                            "model_outputs": content,
                            "correct": test_q["correct"],
                        },
                    )
                batch_prompts = []
                batch_indices = []
        accuracy = self.calculate_accuracy()
        return EvaluateResult(accuracy=accuracy)
