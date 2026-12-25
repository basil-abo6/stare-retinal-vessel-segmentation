"""Check the files used by the STARE pipeline before a full run."""
import argparse
from pathlib import Path
import sys
import zlib

if __package__:
    from .utils import DATA_DIR, SELECTED_IMAGES, load_stare_case
else:
    from utils import DATA_DIR, SELECTED_IMAGES, load_stare_case


def check_case(case_id, root):
    try:
        rgb, primary, secondary = load_stare_case(case_id, root)
    except (OSError, ValueError, EOFError, zlib.error) as error:
        return [f"cannot load case ({error})"]
    errors = []
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        errors.append(f"expected RGB, got shape {rgb.shape}")
    for observer, mask in (("ah", primary), ("vk", secondary)):
        if mask.shape != rgb.shape[:2]:
            errors.append(f"{observer} mask shape {mask.shape} must match {rgb.shape[:2]}")
        elif not mask.any() or mask.all():
            errors.append(f"{observer} mask needs both foreground and background")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--case", action="append", choices=[row[0] for row in SELECTED_IMAGES],
                        help="Check one selected case. Repeat to check several.")
    args = parser.parse_args(argv)
    cases = args.case or [record[0] for record in SELECTED_IMAGES]
    failed = 0
    for case in dict.fromkeys(cases):
        errors = check_case(case, args.data_dir)
        if errors:
            failed += 1
            for error in errors:
                print(f"{case}: {error}", file=sys.stderr)
        else:
            print(f"{case}: OK")
    print(f"Checked {len(set(cases))} cases, {failed} failed.")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
