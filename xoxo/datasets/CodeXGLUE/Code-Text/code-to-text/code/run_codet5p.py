"""
Finetune CodeT5+ models on any Seq2Seq LM tasks
You can customize your own training data by following the HF dataset format to cache it to args.cache_data
Author: Yue Wang
Date: June 2023
"""


import argparse
import numpy as np
import os
import pprint

from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainingArguments, Seq2SeqTrainer

from bleu import compute_bleu


def run_training(args, model, train_data):
    print("Starting main loop")

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=False,

        do_train=True,
        save_strategy="epoch",

        # BLEU evaluation during training
        do_eval=True,
        predict_with_generate=True,
        eval_strategy="epoch",
        generation_num_beams=5,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",

        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size_per_replica,
        gradient_accumulation_steps=args.grad_acc_steps,

        learning_rate=args.lr,
        weight_decay=0.05,
        warmup_steps=args.lr_warmup_steps,

        logging_dir=args.output_dir,
        logging_first_step=True,
        logging_steps=args.log_freq,
        save_total_limit=1,

        dataloader_drop_last=True,
        dataloader_num_workers=4,

        local_rank=args.local_rank,
        deepspeed=args.deepspeed,
        fp16=args.fp16,
        seed = args.seed,
    )


    tokenizer = AutoTokenizer.from_pretrained(args.load, use_fast=True)

    def compute_metrics(pred):
        preds, labels = pred

        if isinstance(preds, tuple):
            preds = preds[0]

        # Replace -100 in the preds as we can't decode them
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)

        # Decode generated summaries into text
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

        # Replace -100 in the labels as we can't decode them
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        # Decode generated summaries into text
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Compute BLEU score
        bleu = compute_bleu(decoded_labels, decoded_preds)

        return {"bleu": bleu}

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data["train"],
        eval_dataset=train_data["valid"],
        compute_metrics=compute_metrics
    )

    trainer.train()

    if args.local_rank in [0, -1]:
        final_checkpoint_dir = os.path.join(args.output_dir, "checkpoint-best-bleu")
        model.save_pretrained(final_checkpoint_dir)
        print(f'  ==> Finish training and save to {final_checkpoint_dir}')


def load_tokenize_data(args):
    datasets = load_dataset("json", data_files={split: f"../dataset/python/{split}.jsonl" for split in ["train", "valid", "test"]})
    tokenizer = AutoTokenizer.from_pretrained(args.load, use_fast=True)

    def preprocess_function(examples):
        source = examples["code"]
        target = examples["docstring"]

        model_inputs = tokenizer(source, max_length=args.max_source_len, padding="max_length", truncation=True)
        labels = tokenizer(target, max_length=args.max_target_len, padding="max_length", truncation=True)

        model_inputs["labels"] = labels["input_ids"].copy()
        model_inputs["labels"] = [
            [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in model_inputs["labels"]
        ]
        return model_inputs

    preprocessed_datasets = datasets.map(
        preprocess_function,
        batched=True,
        num_proc=64,
        load_from_cache_file=False,
    )
    print(f'  ==> Loaded {len(preprocessed_datasets["train"])} training examples')
    print(f'  ==> Loaded {len(preprocessed_datasets["valid"])} validation examples')
    return preprocessed_datasets


def main(args):
    argsdict = vars(args)
    print(pprint.pformat(argsdict))

    # Save command to file
    with open(os.path.join(args.output_dir, "command.txt"), 'w') as f:
        f.write(pprint.pformat(argsdict))

    # Load and tokenize data using the tokenizer from `args.load`. If the data is already cached, load it from there.
    # You can customize this function to load your own data for any Seq2Seq LM tasks.
    preprocessed_datasets = load_tokenize_data(args)

    # Load model from `args.load`
    model = AutoModelForSeq2SeqLM.from_pretrained(args.load)
    print(f"  ==> Loaded model from {args.load}, model size {model.num_parameters()}")

    run_training(args, model, preprocessed_datasets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CodeT5+ finetuning on Seq2Seq LM task")
    parser.add_argument('--max-source-len', default=320, type=int)
    parser.add_argument('--max-target-len', default=128, type=int)
    parser.add_argument('--cache-data', default='cache_data/summarize_python', type=str)
    parser.add_argument('--load', default='Salesforce/codet5p-220m', type=str)

    # Training
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--lr', default=5e-5, type=float)
    parser.add_argument('--lr-warmup-steps', default=200, type=int)
    parser.add_argument('--batch-size-per-replica', default=8, type=int)
    parser.add_argument('--grad-acc-steps', default=4, type=int)
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--deepspeed', default=None, type=str)
    parser.add_argument('--fp16', default=False, action='store_true')
    parser.add_argument('--seed', default=2024, type=int)

    # Logging and stuff
    parser.add_argument('--output_dir', default="saved_models/summarize_python", type=str)
    parser.add_argument('--log-freq', default=10, type=int)
    parser.add_argument('--save-freq', default=500, type=int)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    main(args)
