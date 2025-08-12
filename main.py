import importlib

from api_client.base import BaseApiClient
from bench.base import BaseBenchmark
from task import ModelInfo, parse_task_config


def get_client(model_info: ModelInfo) -> BaseApiClient:
    # Dynamically import the client class based on model_info['provider']
    provider = model_info.provider
    module = importlib.import_module(f"api_client.{provider}")
    client_class = getattr(
        module, f"{''.join([part.capitalize() for part in provider.split('_')])}Client"
    )
    return client_class(model_info.config)


def get_benchmark_class(benchmark_name: str) -> BaseBenchmark:
    # Convert benchmark name to class name, e.g. MMLU-Pro -> MMLUPro
    module_name = f"bench.{benchmark_name.replace('-', '').lower()}"
    try:
        module = importlib.import_module(module_name)
        return getattr(module, benchmark_name)
    except Exception as e:
        print(f"Failed to import benchmark {benchmark_name}: {e}")
        return None


def main():
    # read ./bench_data/tasks/example.json and parse it
    task_config = parse_task_config("./tasks/example.json")
    print(task_config)

    # Instantiate target and judge model clients
    target_client = get_client(task_config.target_model)
    judge_client = get_client(task_config.judge_model)

    # Run all benchmarks
    for benchmark_name in task_config.benchmarks:
        BenchmarkClass = get_benchmark_class(benchmark_name)
        if BenchmarkClass is None:
            continue
        benchmark = BenchmarkClass(
            task_name=task_config.name, report_detail=task_config.report_detail
        )
        print(f"Running benchmark: {benchmark_name}")
        result = benchmark.evaluate(target_client, judge_client)
        print(f"Result: {result}")


if __name__ == "__main__":
    main()
