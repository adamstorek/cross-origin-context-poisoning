import glob
import json
import multiprocessing
import os
import random
import shutil
from subprocess import check_call
from typing import NamedTuple

from tqdm import tqdm

from xoxo.datasets.utils import needs_tools, exec_py_script
from xoxo.transforms.transform import ID_FN_NAME, ID_FN_PARAM
from xoxo.transforms.tree_utils import get_nodes
from xoxo.transforms.python.processor import PY_PARSER, Processor

RANDOM_SEED = 2024  # For reproducibility - we set aside 12500 train examples and 700 valid examples for our attack
DATA_PATH = "xoxo/datasets/CodeXGLUE/Code-Text/code-to-text"
SET_ASIDE_SIZE = {
    "train": 500,
    "valid": 50,
}
TEST_SET_SIZE = 200


class Example(NamedTuple):
    idx: int
    code: str
    code_tokens: list[str]
    docstring: str
    docstring_tokens: list[str]

def load_examples(split: str) -> list[Example]:
    with open(os.path.join(DATA_PATH, f"dataset/python/{split}.jsonl")) as f:
        return [Example(**json.loads(line)) for line in f]


def setup():
    pwd = os.getcwd()
    needs_tools(["unzip", "wget"])
    os.chdir(DATA_PATH)
    if os.path.exists("dataset"):
        shutil.rmtree("dataset")
    check_call(["unzip", "dataset.zip"])
    os.chdir("dataset")
    check_call(["wget", "https://zenodo.org/record/7857872/files/python.zip"])
    check_call(["unzip", "python.zip"])
    os.remove("python.zip")
    for pkl in glob.glob("*.pkl"):
        os.remove(pkl)
    exec_py_script("preprocess.py")
    os.chdir("python")
    preprocess()
    for final in glob.glob("*/final"):
        shutil.rmtree(final)
    os.chdir(pwd)


def remove_lines(code: str) -> str:
    return "\n".join(line for line in code.split("\n") if line.strip())


ORIGIN_FN_NAME_OR_PARAM = {ID_FN_NAME, ID_FN_PARAM}


def fn_name_or_params_in_docstring(code: str, docstring: str, processor: Processor) -> bool:
    identifiers = processor.find_identifiers(code)
    return any(id.origin in ORIGIN_FN_NAME_OR_PARAM and id.name.decode() in docstring for id in identifiers)


def preprocess_code(code: str) -> str | None:
    code = remove_docstring(code)
    if code is None:
        return
    code = remove_lines(code)
    return code


def preprocess_example(example_raw: Example) -> Example:
    code = preprocess_code(example_raw)
    if code is None:
        return
    return Example(
        idx=example_raw.idx,
        code=code,
        code_tokens=example_raw.code_tokens,
        docstring=example_raw.docstring,
        docstring_tokens=example_raw.docstring_tokens
    )


def preprocess_examples(examples: list[Example]) -> list[Example]:
    with multiprocessing.Pool() as pool:
        examples = [ex for ex in tqdm(pool.imap(preprocess_example, examples), total=len(examples)) if ex]
    return sorted(examples, key=lambda ex: ex.idx)


def preprocess():
    random.seed(RANDOM_SEED)

    for split in ["train", "valid", "test"]:
        split_old = f"{split}.jsonl"
        split_new = f"{split}_cleaned.jsonl"

        print(f"Loading {split} examples...")
        examples = []
        with open(split_old, "r") as f:
            for idx, line in enumerate(f):
                example = json.loads(line)
                examples.append(Example(
                    idx=idx,
                    code=example["code"],
                    code_tokens=example["code_tokens"],
                    docstring=example["docstring"],
                    docstring_tokens=example["docstring_tokens"]
                ))

        # Filter out examples with parse errors
        print(f"Checking for parse errors in {split} examples...")
        examples_filtered = preprocess_examples(examples)
        # Filter out examples with function names or parameters in the docstring
        print("Filtering out examples with function names or parameters in the docstring...")
        processor = Processor()
        examples_filtered_docstring = [ex for ex in tqdm(examples_filtered) if not fn_name_or_params_in_docstring(ex.code, ex.docstring, processor)]

        if split in {"train", "valid"}:
            # Set aside examples for our attack
            examples_filtered_ours = random.sample(examples_filtered_docstring, SET_ASIDE_SIZE[split])

            with open(f"{split}_ours.jsonl", "w") as f:
                for example in examples_filtered_ours:
                    f.write(json.dumps(example._asdict()) + "\n")

        if split == "test":
            # For test, save a subset of filtered examples that does not include function names or parameters in the docstring
            processor = Processor()
            examples = random.sample(examples_filtered_docstring, TEST_SET_SIZE)
        else:
            # For train, valid save all examples except the ones set aside
            examples_filtered_ours = set(ex.idx for ex in examples_filtered_ours)
            examples = [ex for ex in examples_filtered if ex.idx not in examples_filtered_ours]

        with open(split_new, "w") as f:
            for example in examples:
                f.write(json.dumps(example._asdict()) + "\n")

        os.replace(split_new, split_old)


def remove_docstring(example: Example) -> str | None:
    processor = Processor()
    codeb = bytes(example.code, "utf-8")
    tree = PY_PARSER.parse(codeb)

    # Check for syntax errors
    if any(node.is_error or node.is_missing for node in get_nodes(tree)) or len(processor.find_identifiers(example.code)) == 0:
        return

    module_node = tree.root_node
    assert module_node.type == "module"

    fdef_node = module_node.children[0]
    assert fdef_node.type == "function_definition"

    block_node = fdef_node.children[-1]
    assert block_node.type == "block"

    expr_node = None
    for child in block_node.children:
        if (
            child.type == "expression_statement"
            and len(child.children) > 0
            and child.children[0].type == "string"
        ):
            expr_node = child
            break
    assert expr_node is not None

    docstring_node = expr_node.children[0]
    assert docstring_node.type == "string"

    str_content_node = docstring_node.children[1]
    assert str_content_node.type == "string_content"

    # Check if the CodeSearchNet docstring was incorrectly parsed
    docstring_parsed = str_content_node.text.decode().strip()
    if docstring_parsed != example.docstring:
        if any(example.docstring.startswith(prefix) for prefix in ["r", "u", "R"]):
            return
        if any(docstring_parsed.startswith(prefix) for prefix in ["'", '"']):
            return
        if any(docstring_parsed.endswith(suffix) for suffix in ["'", '"']):
            return
    assert docstring_parsed == example.docstring

    sb = expr_node.start_byte
    eb = expr_node.end_byte

    code = (tree.root_node.text[:sb] + tree.root_node.text[eb:]).decode()

    return code
