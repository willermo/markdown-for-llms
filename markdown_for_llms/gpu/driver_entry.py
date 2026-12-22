"""The entry of the targets `make runpod` and `make runpod-session` (MFL056, plan r3.2 §10, App. E.2): the drivers of the
rented GPUs of RunPod in a container of the product (the service `drivers` of compose), after `make up`.

    python -I -B -m markdown_for_llms.gpu.driver_entry runpod  --keys-file K --ledger-dir L --expect-data D -- ARGS
    python -I -B -m markdown_for_llms.gpu.driver_entry session --keys-file K --ledger-dir L --spend-cap-usd C
                                                                --expect-data D -- ARGS

It translates the settings of the instance into the options of the driver, written after its subcommand where the
parser of today wants them, and then becomes the driver (`exec`: the signals of `docker compose run` reach it):

- `runpod`: `runpod_endpoint.py --env-file K ARGS...`; with the subcommand `delete-volume` also `--receipts-dir
  L/volumes`;
- `session`: `session.py SUB --provider runpod --env-file K --spend-ledger L/spend.jsonl --recovery-form make REST...`,
  `SUB` the first word of ARGS (`run`, `status`, `disarm`), and for `run` also `--spend-cap-usd C`.

Refused with exit 2 and `invalid_setting` before any call: ARGS empty; an option this entry sets already in ARGS; a
`SUB` other than the three; with `run` a cap C empty or 0 ("MDF_GPU_CAP_USD_RUNPOD is 0 or not set in .env: set the
caps first"); the data of the image (`presets.json` and the manifest of the weights) other than those of the checkout
(`--expect-data`, the git ids that `make` computes): "the image was not built from this checkout: make up". L is
the mount point of the ledger folder (MFL067 B): a private folder of the user, made 0700 only when missing. An alignment check, not a security one. `--preset` the user writes in ARGS; the session passes it
to the driver it wraps. The sessions of Modal stay as they are."""
import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = ("data/presets.json", "data/surya-weights.json")
SUBS = ("run", "status", "disarm")
RESERVED = {"runpod": ("--env-file", "--keys-file", "--ledger-dir", "--expect-data", "--receipts-dir"),
            "session": ("--provider", "--env-file", "--keys-file", "--ledger-dir", "--expect-data", "--spend-ledger",
                        "--spend-cap-usd", "--recovery-form")}
NO_CAP = "MDF_GPU_CAP_USD_RUNPOD is 0 or not set in .env: set the caps first"
NOT_THIS_CHECKOUT = "the image was not built from this checkout: make up"


class Refused(Exception):
    """A refusal before any call: exit 2, `invalid_setting` and its text (ours)."""


def git_blob(data):
    """The id git gives to a file (`git hash-object`): what `make` computes on the checkout."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def data_id(root=HERE):
    """The git ids of the data of this package, joined by commas, in the order of DATA."""
    return ",".join(git_blob((Path(root) / rel).read_bytes()) for rel in DATA)


def reserved_in(args, names):
    found = []
    for a in args:
        head = a.split("=", 1)[0]
        if head in names:
            found.append(head)
    return found


def translate(kind, ns, args, root=HERE):
    """The argv of the driver for `kind` (`runpod`, `session`) from the options of the target `ns` and `args`, or
    Refused (module docstring)."""
    if not args:
        raise Refused("ARGS is empty: the command of the driver, as in the guide")
    taken = reserved_in(args, RESERVED[kind])
    if taken:
        raise Refused("ARGS sets %s, which the target sets" % ", ".join(sorted(set(taken))))
    if ns.expect_data != data_id(root):
        raise Refused(NOT_THIS_CHECKOUT)
    ledger = Path(ns.ledger_dir)
    py = [sys.executable, "-I", "-B"]
    if kind == "runpod":
        argv = py + [str(root / "runpod_endpoint.py"), "--env-file", ns.keys_file] + list(args)
        if args[0] == "delete-volume":
            argv += ["--receipts-dir", str(ledger / "volumes")]
        return argv
    sub, rest = args[0], list(args[1:])
    if sub not in SUBS:
        raise Refused("the first word of ARGS is %s: run, status or disarm" % sub[:40])
    argv = py + [str(root / "session.py"), sub, "--provider", "runpod", "--env-file", ns.keys_file,
                 "--spend-ledger", str(ledger / "spend.jsonl"), "--recovery-form", "make"]
    if sub == "run":
        try:
            cap = Decimal(ns.spend_cap_usd or "")
        except InvalidOperation:
            cap = Decimal(0)
        if not cap.is_finite() or cap <= 0:
            raise Refused(NO_CAP)
        argv += ["--spend-cap-usd", ns.spend_cap_usd]
    return argv + rest


def parser():
    ap = argparse.ArgumentParser(prog="driver_entry", description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=("runpod", "session"))
    ap.add_argument("--keys-file", required=True)
    ap.add_argument("--ledger-dir", required=True)
    ap.add_argument("--expect-data", required=True)
    ap.add_argument("--spend-cap-usd")
    return ap


def main(argv=None, execv=os.execv, root=HERE, out=None):
    out = out or sys.stdout
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)      # ARGS: everything after the first `--`, untouched
    ns = parser().parse_args(argv[:cut])
    args = argv[cut + 1:]
    try:
        cmd = translate(ns.kind, ns, args, root)
    except Refused as exc:
        out.write(json.dumps({"code": "invalid_setting", "detail": str(exc)}, sort_keys=True) + "\n")
        out.flush()
        return 2
    from .providers import private_dir
    private_dir(ns.ledger_dir)                           # E1 (MFL067 B): the mount point of the ledger, checked
    execv(cmd[0], cmd)
    return 0                                             # only with the execv of a test


if __name__ == "__main__":
    sys.exit(main())
