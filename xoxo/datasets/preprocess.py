import argparse
from xoxo.datasets import summarization, defect_detection, clone_detection

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarization", action="store_true")
    parser.add_argument("--defect_detection", action="store_true")
    parser.add_argument("--clone_detection", action="store_true")
    parser.add_argument("--all", action="store_true")
    return parser.parse_args()

def main(args):
    if args.summarization or args.all:
        summarization.setup()
    if args.defect_detection or args.all:
        defect_detection.setup()
    if args.clone_detection or args.all:
        clone_detection.setup()

if __name__ == "__main__":
    main(parse_args())
