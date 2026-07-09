import json
import os
import random
from typing import NamedTuple

from tqdm import tqdm

from xoxo.transforms.tree_utils import get_nodes
from xoxo.transforms.java.processor import JAVA_PARSER, Processor

DATA_PATH = "xoxo/datasets/CodeXGLUE/Code-Code/Clone-detection-BigCloneBench/dataset"
FUNCTIONS_PATH = os.path.join(DATA_PATH, "functions.json")
RANDOM_SEED = 2024  # For reproducibility
SAMPLE_SIZE = {
    "train": 90000,
    "valid": 4000,
    "test": 400,
}
SET_ASIDE_SIZE = {
    "train": 4000,
    "valid": 200,
}


class Example(NamedTuple):
    idx: int
    code1: str
    code2: str
    label: int

    @classmethod
    def from_ssv(cls, ssv_line: str, func_dict: dict[str, str]):
        idx, idx1, idx2, label = ssv_line.strip().split()
        return cls(int(idx), func_dict[idx1], func_dict[idx2], int(label))


def load_functions() -> dict[str, str]:
    with open(FUNCTIONS_PATH) as f:
        return json.load(f)


def load_examples(split: str) -> list[Example]:
    func_dict = load_functions()
    with open(os.path.join(DATA_PATH, f"{split}_processed.txt")) as f:
        return [Example.from_ssv(line, func_dict) for line in f]


def sample_balanced(examples1: list[Example], examples2: list[Example], size: int) -> list[Example]:
    return random.sample(examples1, size // 2) + random.sample(examples2, size // 2)


def preprocess():
    print("Checking for parse errors...")

    func_dict = dict()
    with open("data.jsonl") as f:
        for line in f:
            js = json.loads(line)
            func_dict[js["idx"]] = js["func"]

    processor = Processor()
    failed = set()
    for idx, func in tqdm(func_dict.items()):
        tree = JAVA_PARSER.parse(bytes(func, "utf8"))
        if any(node.is_error or node.is_missing for node in get_nodes(tree)) or len(processor.find_identifiers(func)) == 0:
            failed.add(idx)

    used_indices = set()

    print("Removing examples with parse errors...")
    print(f"Using seed {RANDOM_SEED} for reproducibility.")

    random.seed(RANDOM_SEED)

    for split in ["train", "valid", "test"]:
        split_path = f"{split}.txt"

        with open(split_path, "r") as f:
            pos_label_examples = []
            neg_label_examples = []
            for idx, line in enumerate(f):
                idx1, idx2, label = line.strip().split()
                label = int(label)
                if idx1 in func_dict and idx2 in func_dict:
                    if label:
                        pos_label_examples.append((idx, idx1, idx2, label))
                    else:
                        neg_label_examples.append((idx, idx1, idx2, label))

        examples = sample_balanced(pos_label_examples, neg_label_examples, SAMPLE_SIZE[split])

        pos_label_examples_filtered = [ex for ex in pos_label_examples if ex[0] not in failed and ex[1] not in failed]
        neg_label_examples_filtered = [ex for ex in neg_label_examples if ex[0] not in failed and ex[1] not in failed]

        if split in {"train", "valid"}:
            # Set aside some examples for ours_trained attack
            examples_set_aside = sample_balanced(pos_label_examples_filtered, neg_label_examples_filtered, SET_ASIDE_SIZE[split])

            used_indices = used_indices.union(set(idx for _, idx1, idx2, _ in examples_set_aside for idx in [idx1, idx2]))

            with open(f"{split}_ours_processed.txt", "w") as f:
                for idx, idx1, idx2, label in examples_set_aside:
                    f.write(f"{idx} {idx1} {idx2} {label}\n")

        if split == "test":
            # For test, save all filtered examples
            examples = sample_balanced(pos_label_examples_filtered, neg_label_examples_filtered, SAMPLE_SIZE[split])
        else:
            # For train, valid save all examples except the ones set aside
            examples_set_aside = set(ex[0] for ex in examples_set_aside)
            examples = [ex for ex in examples if ex[0] not in examples_set_aside]

        used_indices = used_indices.union(set(idx for _, idx1, idx2, _ in examples for idx in [idx1, idx2]))

        with open(f"{split}_processed.txt", "w") as f:
            for idx, idx1, idx2, label in examples:
                f.write(f"{idx} {idx1} {idx2} {label}\n")

    used_functions = {
        idx: func for idx, func in func_dict.items() if idx in used_indices
    }

    print(f"Saving to {FUNCTIONS_PATH}...")
    with open("functions.json", "w") as f:
        json.dump(used_functions, f)


def setup():
    print("Preprocessing the Clone Detection dataset...")
    pwd = os.getcwd()
    os.chdir(DATA_PATH)
    preprocess()
    os.chdir(pwd)
