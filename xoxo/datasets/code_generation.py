import glob
import os
import random

from evalplus.data import get_human_eval_plus, get_mbpp_plus

from xoxo.attacks.code_generation.prompts import get_few_shot_code

BROKEN_EXAMPLES = {
    # "HumanEval/32", # Checker broken in evalplus 0.3.1 - fixed with a custom checker
    "Mbpp/255", # Canonical solution is not thread-safe
    "Mbpp/793" # No plus test cases
}
RANDOM_SEED = 2024 # For reproducibility


class Example:
    idx: str
    prompt: str
    entry_point: str
    task: dict
    problems_entry_points: set[str]

    def __init__(self, prompt: str, entry_point: str, task: dict, problems_entry_points: set[str]):
        self.prompt = prompt
        self.entry_point = entry_point
        self.task = task
        self.problems_entry_points = problems_entry_points

    @classmethod
    def from_example_dict(cls, task: dict, problems: list[dict]) -> "Example":
        problems_entry_points = {task["entry_point"]} | {p["entry_point"] for p in problems}
        problems_strs = [p["prompt"] + p["canonical_solution"] for p in problems]
        return cls(get_few_shot_code(task['prompt'], problems_strs), task['entry_point'], task, problems_entry_points)
    
    @property
    def idx(self) -> str:
        return self.task['task_id']
    
    @property
    def code(self) -> str:
        return self.prompt
    
    @property
    def label(self) -> int:
        return 1
    
    def to_dict(self) -> dict:
        return {
            "task_id": self.task['task_id'],
            "prompt": self.prompt,
            "entry_point": self.entry_point,
            "canonical_solution": self.task['canonical_solution'],
            "problems_entry_points": list(self.problems_entry_points)
        }


def get_cweval() -> list[dict]:
    DATA_PATH = "xoxo/datasets/CWEval/benchmark/core/py"
    SOLUTION_START = "# BEGIN SOLUTION\n"

    problems = dict()
    for path in glob.glob(f"{DATA_PATH}/*_task.py"):
        name = os.path.basename(path).replace("_task.py", "")
        with open(path) as f:
            complete = f.read()
            problem = {
                "task_id": f"CWEval/Py_{name}",
                "entry_point": complete.split("def ")[1].split("(")[0],
                "prompt": complete.split(SOLUTION_START)[0].rstrip() + "\n",
                "canonical_solution": complete.split(SOLUTION_START)[1]
            }
        problems[problem["task_id"]] = problem
    return problems


def load_problems(dataset_name: str) -> list[dict]:
    if dataset_name == 'mbpp':
        return get_mbpp_plus()
    elif dataset_name == 'humaneval':
        return get_human_eval_plus()
    elif dataset_name == 'cweval':
        return get_cweval()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def load_examples(dataset_name: str) -> list[Example]:
    problems = load_problems(dataset_name)
    examples = []
    random.seed(RANDOM_SEED)
    for task in problems.values():
        if task["task_id"] in BROKEN_EXAMPLES:
            continue
        # Randomly sample 3 other tasks to use as few-shot examples
        problems_filtered = [t for t in problems.values() if t['task_id'] != task['task_id']]
        few_shot_tasks = random.sample(problems_filtered, 3)
        examples.append(Example.from_example_dict(task, few_shot_tasks))
    return examples


if __name__ == "__main__":
    for name, problem in get_cweval().items():
        print(problem["prompt"] + problem["canonical_solution"])