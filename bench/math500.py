# https://huggingface.co/datasets/HuggingFaceH4/MATH-500

import json
import os
import re

from datasets import load_dataset
from rich import print
from tqdm import tqdm

from api_client.base import BaseApiClient
from bench.base import BaseBenchmark, EvaluateResult


def preprocess(split):
    result_df = [each for each in split]
    result_dict = {}
    for each in result_df:
        if each["subject"] not in result_dict:
            result_dict[each["subject"]] = []
        result_dict[each["subject"]].append(each)
    return result_dict


def load():
    dataset = load_dataset("HuggingFaceH4/MATH-500", cache_dir="./bench_data/datasets")
    return preprocess(dataset["test"])


def extract_answer(text):
    if not text:
        return None
    match = re.search(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}", text)
    if match:
        return match.group(1).strip()
    return None


class MATH500(BaseBenchmark):
    def __init__(self, task_name: str, report_detail: bool = False):
        super().__init__(task_name=task_name, report_detail=report_detail)
        self.questions = load()
        self.finished_questions = self.load_finished_questions()

    def get_run_file(self):
        run_dir = "./bench_data/runs/math500"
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

    def save_finished_question(self, subject: str, unique_id: str, result_dict: dict):
        run_file = self.get_run_file()
        if os.path.exists(run_file):
            with open(run_file, "r", encoding="utf-8") as f:
                try:
                    finished = json.load(f)
                except Exception:
                    finished = {}
        else:
            finished = {}
        if subject not in finished:
            finished[subject] = {}
        finished[subject][unique_id] = result_dict
        with open(run_file, "w", encoding="utf-8") as f:
            json.dump(finished, f, ensure_ascii=False, indent=2)

    def calculate_accuracy(self):
        total = 0
        correct = 0
        for question in self.questions.items():
            total += 1
            if question.get("correct"):
                correct += 1
        return correct / total if total > 0 else 0

    def evaluate(
        self, target_client: BaseApiClient, judge_client: BaseApiClient
    ) -> EvaluateResult:
        batch_size = target_client.batch_size
        subjects = self.questions.keys()
        for subject in subjects:
            test_data = self.questions[subject]
            batch_prompts = []
            batch_questions = []
            for test_question in tqdm(test_data, desc=f"Evaluating {subject}"):
                question_id = test_question.get("unique_id", "null")
                if (
                    subject in self.finished_questions
                    and question_id in self.finished_questions[subject]
                ):
                    finished_result = self.finished_questions[subject][question_id]
                    test_question.update(finished_result)
                    continue
                prompt = (
                    "Solve the following problem, and provide the answer in $\\boxed{}$\n\n"
                    + test_question["problem"]
                )
                batch_prompts.append(prompt)
                batch_questions.append(test_question)
                if len(batch_prompts) == batch_size or test_question is test_data[-1]:
                    try:
                        results = target_client.send_batch_request(batch_prompts)
                    except Exception as e:
                        print(f"Error occurred: {e}")
                        results = [None] * len(batch_prompts)
                    for idx, result in enumerate(results):
                        content = result.content.replace("**", "") if result else None
                        predicted_answer = extract_answer(content) if content else None
                        test_q = batch_questions[idx]
                        test_q["predicted_answer"] = predicted_answer
                        test_q["model_outputs"] = content
                        if predicted_answer is not None:
                            test_q["correct"] = judge_client.judge(
                                test_q["answer"], predicted_answer
                            )
                        else:
                            test_q["correct"] = False
                        self.save_finished_question(
                            subject,
                            test_q.get("unique_id", "null"),
                            {
                                "answer": test_q.get("answer", ""),
                                "predicted_answer": predicted_answer,
                                "model_outputs": content,
                                "correct": test_q["correct"],
                            },
                        )
                    batch_prompts = []
                    batch_questions = []
        accuracy = self.calculate_accuracy()
        return EvaluateResult(accuracy=accuracy)
