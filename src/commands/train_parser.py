"""CLI flags for the train command."""

from __future__ import annotations

import argparse


def add_train_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default="lstm")
    parser.add_argument("--n_seq", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=21)
    parser.add_argument("--pred_len", type=int, default=3)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--n_encode_layers", type=int, default=2)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr_model", type=float, default=1e-4)
    parser.add_argument("--lr_decay", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--run_name", default="run")
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--load_path", default=None)
    parser.add_argument("--epoch_start", type=int, default=0)
    parser.add_argument("--no_tensorboard", action="store_true")
    parser.add_argument("--no_progress_bar", action="store_true")
    parser.add_argument("--checkpoint_epochs", type=int, default=100)
    parser.add_argument("--log_step", type=int, default=1)
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--local_rank", type=int, default=0)
    return parser
