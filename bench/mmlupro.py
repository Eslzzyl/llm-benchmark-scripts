# https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro

import json
import os
import re

from datasets import load_dataset
from tqdm import tqdm

from api_client.base import BaseApiClient
from bench.base import BaseBenchmark, EvaluateResult


def preprocess(split):
    result_df = []
    for each in split:
        options = []
        for option in each["options"]:
            if option == "N/A":
                continue
            options.append(option)
        each["options"] = options
        result_df.append(each)
    result_dict = {}
    for each in result_df:
        if each["category"] not in result_dict:
            result_dict[each["category"]] = []
        result_dict[each["category"]].append(each)
    return result_dict


def format_example(question, options, cot_content=""):
    if cot_content == "":
        cot_content = "Let's think step by step."
    if cot_content.startswith("A: "):
        cot_content = cot_content[3:]
    example = "Question: {}\nOptions: ".format(question)
    choice_map = "ABCDEFGHIJ"
    for i, opt in enumerate(options):
        example += "{}. {}\n".format(choice_map[i], opt)
    if cot_content == "":
        example += "Answer: "
    else:
        example += "Answer: " + cot_content + "\n\n"
    return example


def extract_answer(text):
    pattern = r"answer is \(?([A-J])\)?"
    match = re.search(pattern, text)
    if match:
        return match.group(1)
    else:
        print("1st answer extract failed\n" + text)
        return extract_again(text)


def extract_again(text):
    match = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if match:
        return match.group(1)
    else:
        return extract_final(text)


def extract_final(text):
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(0)
    else:
        return None


def load():
    dataset = load_dataset("TIGER-Lab/MMLU-Pro", cache_dir="./bench_data/datasets")
    test_split = dataset["test"]
    val_split = dataset["validation"]
    return preprocess(test_split), preprocess(val_split)


class MMLUPro(BaseBenchmark):
    def __init__(self, task_name: str, report_detail: bool = False):
        super().__init__(task_name=task_name, report_detail=report_detail)
        self.test_split, self.val_split = load()
        self.finished_questions = self.load_finished_questions()

    def get_run_file(self):
        run_dir = "./bench_data/runs/mmlupro"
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

    def save_finished_question(self, subject, question_id, result_dict):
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
        finished[subject][question_id] = result_dict
        with open(run_file, "w", encoding="utf-8") as f:
            json.dump(finished, f, ensure_ascii=False, indent=2)

    def calculate_accuracy(self):
        total = 0
        correct = 0
        for question in self.test_split.items():
            total += 1
            if question.get("correct"):
                correct += 1
        return correct / total if total > 0 else 0

    def evaluate(
        self, target_client: BaseApiClient, _: BaseApiClient
    ) -> EvaluateResult:
        subjects = self.test_split.keys()
        batch_size = target_client.batch_size
        for subject in subjects:
            test_data = self.test_split[subject]
            prompt_base = (
                f"The following are multiple choice questions (with answers) about {subject}. Think step by"
                ' step and then output the answer in the format of "The answer is (X)" at the end.\n\n'
            )
            # preprocess examples (few shot)
            examples = self.val_split[subject]
            example_prompts = ""
            for example in examples:
                example_prompts += format_example(
                    question=example["question"],
                    options=example["options"],
                    cot_content=example["cot_content"],
                )
            # collect batch prompts and questions
            batch_prompts = []
            batch_questions = []
            for test_question in tqdm(test_data, desc=f"Evaluating {subject}"):
                question_id = test_question.get("question_id", -1)
                # skip finished questions
                if (
                    subject in self.finished_questions
                    and question_id in self.finished_questions[subject]
                ):
                    # If finished, directly fill in the results
                    finished_result = self.finished_questions[subject][question_id]
                    test_question.update(finished_result)
                    continue
                question = test_question["question"]
                options = test_question["options"]
                prompt = prompt_base + example_prompts
                prompt += format_example(question=question, options=options)
                batch_prompts.append(prompt)
                batch_questions.append(test_question)
                # send batch request when reaching batch size or last question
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
                            test_q["correct"] = predicted_answer == test_q["answer"]
                        else:
                            test_q["correct"] = False
                        self.save_finished_question(
                            subject,
                            test_q.get("question_id", -1),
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
