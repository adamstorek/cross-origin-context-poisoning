import json
import os
import random
from typing import NamedTuple

import gdown
from tqdm import tqdm

from xoxo.datasets.utils import exec_py_script
from xoxo.transforms.tree_utils import get_nodes
from xoxo.transforms.c.processor import C_PARSER, Processor

DATA_PATH = "xoxo/datasets/CodeXGLUE/Code-Code/Defect-detection/dataset"
RANDOM_SEED = 2024  # For reproducibility - we set aside 1000 train examples and 100 valid examples for our attack
SET_ASIDE_SIZE = {
    "train": 1000,
    "valid": 100
}


class Example(NamedTuple):
    idx: int
    code: str
    label: int

    @classmethod
    def from_dict(cls, js: dict):
        return cls(js["idx"], js["func"], js["target"])


def load_examples(split: str) -> list[Example]:
    with open(os.path.join(DATA_PATH, f"{split}.jsonl")) as f:
        return [Example.from_dict(json.loads(line)) for line in f]


def setup():
    print("Downloading and preprocessing the Devign (defect detection) dataset...")
    pwd = os.getcwd()
    os.chdir(DATA_PATH)
    gdown.download("https://drive.google.com/uc?id=1x6hoF7G-tSYxg8AFybggypLZgMGDNHfF")
    exec_py_script("preprocess.py")
    preprocess()
    os.chdir(pwd)


def preprocess():
    print("Checking for parse errors...")

    with open("function.json") as f:
        examples = json.load(f)

    processor = Processor()
    failed = set()
    for example in tqdm(examples):
        func = example["func"]
        tree = C_PARSER.parse(bytes(func, "utf8"))
        if any(node.is_error or node.is_missing for node in get_nodes(tree)) or len(processor.find_identifiers(func)) == 0:
            failed.add(func)

    print(
        f"Found {len(failed)} / {len(examples)} "
        f"({len(failed) / len(examples) * 100:.2f}%) examples with parse errors."
    )

    print("Removing examples with parse errors...")
    print(f"Using seed {RANDOM_SEED} for reproducibility.")

    random.seed(RANDOM_SEED)

    for split in ["train", "valid", "test"]:
        split_path = f"{split}.jsonl"
        split_path_new = f"{split}_new.jsonl"

        with open(split_path, "r") as f:
            examples = [json.loads(line) for line in f]

        # Filter out examples with parse errors
        examples_filtered = [ex for ex in examples if ex["func"] not in failed]

        if split in {"train", "valid"}:
            # Set 1000 train examples and 100 valid examples aside for ours_trained attack
            examples_set_aside = random.sample(examples_filtered, SET_ASIDE_SIZE[split])

            with open(f"{split}_ours.jsonl", "w") as f:
                for ex in examples_set_aside:
                    f.write(json.dumps(ex) + "\n")

        if split == "test":
            # For test, save all filtered examples
            examples = examples_filtered
        else:
            # For train, valid save all examples except the ones set aside
            examples_set_aside = set(ex["idx"] for ex in examples_set_aside)
            examples = [ex for ex in examples if ex["idx"] not in examples_set_aside]

        with open(split_path_new, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")

        os.replace(split_path_new, split_path)
