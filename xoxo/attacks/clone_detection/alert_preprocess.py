import argparse

from xoxo.attacks.common import get_preprocess_path, Config
from xoxo.attacks.clone_detection.alert import preprocess
from xoxo.datasets.clone_detection import load_examples


DATASET = "clone_detection"


if __name__ == "__main__":
    Config(DATASET).set_global_vars()
    args = argparse.Namespace()
    args.preprocess_path = get_preprocess_path(DATASET, "alert")
    args.from_scratch = True
    args.block_size = 512
    args.device = "cuda"
    preprocess(load_examples("test"), args)
