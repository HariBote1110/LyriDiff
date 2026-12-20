"""Command-line entry point: train the LyriDiff model (model-spec section 7).

Usage: python -m lyridiff.cli.train --ckpt-dir DIR --train-bundle DIR --total-steps N [options]
Every option mirrors a TrainConfig field and takes its default from there.
"""

import argparse
import dataclasses
import json
import sys
import typing

from lyridiff.train import TrainConfig, train


def _scalar_type(annotation):
    """Map a field annotation (possibly `X | None`) to the argparse type: str, int or float."""
    if annotation in (str, int, float):
        return annotation
    for arg in typing.get_args(annotation):
        if arg in (str, int, float):
            return arg
    return str


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the LyriDiff model.")
    for f in dataclasses.fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        required = f.default is dataclasses.MISSING
        if f.type is bool:
            parser.add_argument(
                flag, dest=f.name, action="store_true", default=bool(f.default),
                help=f"default: {f.default!r}",
            )
            continue
        kwargs = dict(dest=f.name, type=_scalar_type(f.type), required=required)
        if not required:
            kwargs["default"] = f.default
            kwargs["help"] = f"default: {f.default!r}"
        parser.add_argument(flag, **kwargs)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg = TrainConfig(**vars(args))
    print(json.dumps(train(cfg)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
