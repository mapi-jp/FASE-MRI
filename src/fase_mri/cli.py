"""Command-line interface: ``fase-mri {score,embed,matrix}``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from .scoring import MU_GEN, MU_IMP, cosine_similarity_matrix


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", type=Path, help="Path to the weight file.")
    parser.add_argument("--device", help="e.g. cuda, cuda:0, cpu (default: auto).")


def _cmd_score(args: argparse.Namespace) -> int:
    from .api import FaseMRI

    result = FaseMRI(args.weights, args.device).score(
        args.original, args.anonymized, mu_gen=args.mu_gen, mu_imp=args.mu_imp
    )
    if args.json:
        print(json.dumps({"similarity": result.similarity, "anon_score": result.anon_score}))
    else:
        print(f"Cosine similarity: {result.similarity:.4f}")
        print(f"AnonScore:         {result.anon_score:.4f}")
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    from .api import FaseMRI

    input_dir: Path = args.input_dir
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    images = sorted(p for p in input_dir.rglob(args.pattern) if p.is_file())
    if not images:
        raise RuntimeError(f"No files matching {args.pattern!r} under {input_dir}")

    model = FaseMRI(args.weights, args.device)
    saved = skipped = failed = 0
    for image in images:
        out_path = (args.output_dir / image.relative_to(input_dir)).with_suffix(".npy")
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            vector = model.embed(image)
        except Exception as exc:  # keep going; report at the end
            print(f"[warn] failed: {image}: {exc}", file=sys.stderr)
            failed += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, vector)
        saved += 1

    print(f"total={len(images)} saved={saved} skipped={skipped} failed={failed}")
    return 1 if failed else 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    vector_dir: Path = args.vector_dir
    paths = sorted(vector_dir.rglob("*.npy"))
    if not paths:
        raise RuntimeError(f"No .npy files under {vector_dir}")

    vectors = np.stack([np.load(p).astype(np.float32).reshape(-1) for p in paths])
    matrix = cosine_similarity_matrix(vectors)
    if args.distance:
        matrix = 1.0 - matrix

    labels = [p.relative_to(vector_dir).with_suffix("").as_posix() for p in paths]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + labels)
        for label, row in zip(labels, matrix):
            writer.writerow([label] + [f"{value:.{args.decimals}f}" for value in row])

    kind = "distance" if args.distance else "similarity"
    print(f"Wrote {len(labels)} x {len(labels)} cosine {kind} matrix: {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fase-mri",
        description="Facial similarity and AnonScore for face renderings of head MRI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser(
        "score", help="Cosine similarity and AnonScore for a pair of renderings."
    )
    score.add_argument("original", type=Path, help="Rendering of the original MRI.")
    score.add_argument("anonymized", type=Path, help="Rendering of the anonymized MRI.")
    score.add_argument("--mu-gen", type=float, default=MU_GEN, help=f"default: {MU_GEN}")
    score.add_argument("--mu-imp", type=float, default=MU_IMP, help=f"default: {MU_IMP}")
    score.add_argument("--json", action="store_true", help="Print the result as JSON.")
    _add_model_args(score)
    score.set_defaults(func=_cmd_score)

    embed = sub.add_parser(
        "embed", help="Save a 1024-d embedding (.npy) for every image in a directory."
    )
    embed.add_argument("input_dir", type=Path)
    embed.add_argument("output_dir", type=Path)
    embed.add_argument("--pattern", default="*.png", help="File name pattern (default: *.png).")
    embed.add_argument("--overwrite", action="store_true", help="Recompute existing .npy files.")
    _add_model_args(embed)
    embed.set_defaults(func=_cmd_embed)

    matrix = sub.add_parser(
        "matrix", help="Pairwise cosine similarity matrix (CSV) of saved embeddings."
    )
    matrix.add_argument("vector_dir", type=Path, help="Directory written by `fase-mri embed`.")
    matrix.add_argument("--output", "-o", type=Path, required=True, help="Output CSV path.")
    matrix.add_argument(
        "--distance", action="store_true", help="Write cosine distance (1 - similarity)."
    )
    matrix.add_argument("--decimals", type=int, default=4)
    matrix.set_defaults(func=_cmd_matrix)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
