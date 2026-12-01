# Ported from ipal_evaluate v1.3.2 (https://github.com/ipal-ids/ipal_evaluate, commit
# fd247ac, MIT licence: evaluation/LICENSE-ipal_evaluate): evaluate/evaluate.py. Changes:
# the standard-library gzip replaces zlib_ng (same file format) and the evaluation loop is
# in core.py. Same options and same output as `ipal-evaluate`.
"""`python3 -m evaluation FILE --attacks ATTACKS.json`: the ipal-evaluate command."""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
from os import PathLike
from pathlib import Path
from typing import IO

from . import settings
from .core import (REQUIRED_KEYS, check_dataset, check_timed_attacks_keys,
                   check_timed_attacks_order, evaluate, parse_ipal_input)


def open_file(
    filename: str | PathLike | Path,
    mode: str = "r",
    compresslevel: int | None = None,
    force_gzip: bool = False,
) -> IO | None:
    """
    Wrapper to hide .gz files and stdin/stdout

    :param filename: filename to open
    :param mode: file mode
    :param compresslevel: force compresslevel, if None level is taken from settings
    :param force_gzip: if file should be treated as gzip even without .gz ending
    :return: file-like object or None
    """

    # make sure filename is a string and not path-like object
    filename = str(filename)

    if not compresslevel:
        compresslevel = settings.compresslevel

    if filename == "-" and force_gzip:
        # we can give gzip stdin/stdout to read / write from if explicitly wanted
        if "r" in mode:
            filename = sys.stdin
        elif "w" in mode:
            filename = sys.stdout

    if filename is None:
        return None
    elif filename.endswith(".gz") or force_gzip:
        return gzip.open(filename, mode=mode, compresslevel=compresslevel)
    elif (filename == "-" or filename == "stdin") and "r" in mode:
        return sys.stdin
    elif (filename == "-" or filename == "stdout") and "w" in mode:
        return sys.stdout
    else:
        if "b" in mode:
            return open(filename, mode=mode, buffering=0)
        else:
            return open(filename, mode=mode, buffering=1)


# Initialize logger
def initialize_logger(args):
    if args.log:
        settings.log = getattr(logging, args.log.upper(), None)

        if not isinstance(settings.log, int):
            logging.getLogger("evaluation").error("Option '--log' parameter not found")
            exit(1)

    if args.logfile:
        settings.logfile = args.logfile
        logging.basicConfig(
            filename=settings.logfile, level=settings.log, format=settings.logformat
        )
    else:
        logging.basicConfig(level=settings.log, format=settings.logformat)

    settings.logger = logging.getLogger("evaluation")


def prepare_arg_parser(parser):
    # Input and output
    parser.add_argument(
        "input",
        metavar="FILE",
        nargs=1,
        help="input file of IPAL messages to evaluate ('-' stdin, '*.gz' compressed) (Default: '-')",
        default="-",
    )

    parser.add_argument(
        "--output",
        dest="output",
        metavar="FILE",
        help="output file to write the evaluation to ('-' stdout, '*.gz' compress) (Default: '-')",
        default="-",
        required=False,
    )
    parser.add_argument(
        "--attacks",
        dest="attacks",
        metavar="FILE",
        help="JSON file containing the attacks from the used dataset ('*.gz' compress) (Default: None)",
        required=False,
    )
    parser.add_argument(
        "--timed-dataset",
        dest="timed",
        metavar="bool",
        help="is the dataset timed? Required by some metrics (True, False) (Default: True)",
        default="True",
        required=False,
    )

    # Logging
    parser.add_argument(
        "--log",
        dest="log",
        metavar="STR",
        help="define logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL) (Default: WARNING)",
        required=False,
    )
    parser.add_argument(
        "--logfile",
        dest="logfile",
        metavar="FILE",
        default=False,
        help="file to log to (Default: stderr)",
        required=False,
    )

    # Gzip compress level
    parser.add_argument(
        "--compresslevel",
        dest="compresslevel",
        metavar="INT",
        default=6,
        help="set the gzip compress level (0 no compress, 1 fast/large, ..., 9 slow/tiny) (Default: 6)",
        required=False,
    )

    # Version number
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {settings.version}"
    )


def load_settings(args):
    # Gzip compress level
    if args.compresslevel:
        try:
            settings.compresslevel = int(args.compresslevel)
        except ValueError:
            settings.logger.error(
                "Option '--compresslevel' must be an integer from 0-9"
            )
            exit(1)

        if 9 < settings.compresslevel < 0:
            settings.logger.error(
                "Option '--compresslevel' must be an integer from 0-9"
            )
            exit(1)

    # Parse and open input file
    if args.input:
        settings.input = args.input[0]

    settings.inputfd = open_file(settings.input, "rb")

    # Parse and open output file
    if args.output:
        settings.output = args.output

    settings.outputfd = open_file(settings.output, "wb")

    # Parse attacks
    if args.attacks:
        settings.attacks = args.attacks

    # Parse timed
    if args.timed:
        timed_value = args.timed.lower()
        if timed_value == "true":
            settings.timed_dataset = True
        elif timed_value == "false":
            settings.timed_dataset = False
        else:
            settings.logger.error("Option '--timed-dataset' must be 'true' or 'false'.")
            sys.exit(1)
    else:
        settings.timed_dataset = True


def main(argv=None):
    # Argument parser and settings
    parser = argparse.ArgumentParser(prog="python3 -m evaluation")
    prepare_arg_parser(parser)
    args = parser.parse_args(argv)
    initialize_logger(args)
    load_settings(args)

    # 1) Load attacks
    if args.attacks:
        settings.logger.info(f"Loading attacks from {settings.attacks}")
        with open_file(settings.attacks, "rb") as f:
            attacks = json.loads(f.read())

    else:
        settings.logger.warning("No attack file provided! Some metrics may be skipped")
        attacks = None

    # 1.5) If dataset is timed, check attack order and overlap
    if settings.timed_dataset and attacks is not None:
        if check_timed_attacks_keys(attacks) or check_timed_attacks_order(attacks):
            sys.exit(1)

    # 2) Load IDS classification results
    settings.logger.info(f"Loading dataset from {settings.input}")

    dataset = []
    configs = {}
    _first = True

    for line in settings.inputfd:
        js = json.loads(line)

        if _first:  # Forward transcriber/ipal_iids parameters
            configs = {k: v for k, v in js.items() if k.startswith("_")}
            _first = False

        # Avoid loading the entire dataset into memory
        js = {key: js[key] for key in REQUIRED_KEYS if key in js}

        dataset.append(js)

    # 3) Test if dataset is sorted by timestamp
    settings.logger.info("Validating dataset")
    error = check_dataset(dataset)
    if error:
        settings.logger.error(error)
        exit(1)

    # 4) Evaluate
    settings.logger.info("Evaluation started")

    truth, predicted = parse_ipal_input(dataset)
    ergs = evaluate(attacks, truth, predicted, dataset)
    ergs["_evaluation-config"] = settings.evaluation_settings_to_dict()

    # 5) json export
    settings.logger.info(f"Writing evaluation files to {settings.output}")
    serialized_json = json.dumps({**ergs, **configs}, indent=4)

    # need to handle stdout differently, since it expects text output
    if settings.outputfd == sys.stdout:
        settings.outputfd.write(serialized_json)
    else:
        settings.outputfd.write(serialized_json.encode("utf-8"))

    # Finalize and close
    if settings.output and settings.outputfd != sys.stdout:
        settings.outputfd.close()
    if settings.input:
        settings.inputfd.close()
