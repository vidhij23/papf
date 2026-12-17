#!/usr/bin/env python3
"""
Initialise the repository and make the first commit using dulwich.

Why dulwich rather than git: the git binary is unavailable on this machine (the
Xcode Command Line Tools directory exists but xcrun is broken, and Homebrew
cannot run because it does not recognise macOS 26.0). dulwich is a pure-Python
git implementation, so it produces a byte-compatible repository that the real
git will read once it is working again.

Safety gates run against the ACTUAL staged set, not against assumptions about
.gitignore, because one unanchored pattern can silently include or exclude a
whole tree. Nothing is committed if any gate fires.
"""
import os
import re
import sys

from dulwich import porcelain
from dulwich.repo import Repo
from dulwich.ignore import IgnoreFilterManager

ROOT = os.path.dirname(os.path.abspath(__file__))

SECRET_RE = re.compile(
    rb'(sk-[A-Za-z0-9_-]{20,}|fw_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})')
RESTRICTED_RE = re.compile(
    r'(HIPO.*\.xlsx|WVS_Cross-National.*\.csv|anes_timeseries.*\.csv|_QUESTIONNAIRE_.*\.pdf)', re.I)
MANUSCRIPT_RE = re.compile(r'Mind_the_Gap.*\.pdf', re.I)
CANARY = 'analysis/anes/papf_lib.py'   # must be present, else .gitignore ate the tree

# Directories never worth walking into.
SKIP_DIRS = {'.git', '.venv', 'venv', '__pycache__', '.ipynb_checkpoints',
             'papf_clean_package', 'papf_paper_pipeline'}


def collect(repo):
    """Relative paths that are not ignored by .gitignore."""
    ignore = IgnoreFilterManager.from_repo(repo)
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        rel_dir = os.path.relpath(dirpath, ROOT)
        if rel_dir == '.':
            rel_dir = ''
        # prune ignored directories so we do not descend into them
        dirnames[:] = [d for d in dirnames
                       if not ignore.is_ignored(os.path.join(rel_dir, d) + '/')]
        for fn in filenames:
            rel = os.path.join(rel_dir, fn) if rel_dir else fn
            if ignore.is_ignored(rel):
                continue
            if os.path.islink(os.path.join(ROOT, rel)):
                continue
            out.append(rel.replace(os.sep, '/'))
    return sorted(out)


def main():
    repo = Repo.init(ROOT) if not os.path.isdir(os.path.join(ROOT, '.git')) \
        else Repo(ROOT)
    print(f"repository at {ROOT}")

    files = collect(repo)
    total = sum(os.path.getsize(os.path.join(ROOT, f)) for f in files)
    print(f"files to stage: {len(files)}  ({total/1e6:.1f} MB)")

    fail = []

    # 1 & 2. credentials, by name and by content
    for f in files:
        if re.search(r'(^|/)\.env($|\.)', f):
            fail.append(f"credential file staged: {f}")
        p = os.path.join(ROOT, f)
        try:
            if os.path.getsize(p) < 20_000_000:
                with open(p, 'rb') as fh:
                    if SECRET_RE.search(fh.read()):
                        fail.append(f"credential-like string in: {f}")
        except OSError:
            pass

    # 3. the confidential manuscript
    for f in files:
        if MANUSCRIPT_RE.search(f):
            fail.append(f"confidential manuscript staged: {f}")

    # 4. raw third-party survey data
    for f in files:
        if RESTRICTED_RE.search(f):
            fail.append(f"raw third-party data staged: {f}")

    # 5. the .gitignore anchoring trap
    if CANARY not in files:
        fail.append(f"{CANARY} is NOT staged - check .gitignore for an unanchored "
                    f"directory pattern such as 'anes/', which matches at any depth")

    if fail:
        print("\nBLOCKED — nothing committed:", file=sys.stderr)
        for m in fail:
            print(f"  - {m}", file=sys.stderr)
        sys.exit(1)

    print("safety checks passed:")
    print("  no credentials staged")
    print("  no confidential manuscript staged")
    print("  no raw third-party data staged")
    print(f"  pipeline code present ({CANARY})")

    # dulwich >=1.2 removed Repo.stage(); porcelain.add is the supported entry
    # point and also returns the set it refused, which is worth surfacing.
    added, ignored = porcelain.add(repo=ROOT, paths=files)
    print(f"\nstaged {len(added)} files"
          + (f", {len(ignored)} skipped as ignored" if ignored else ""))

    author = os.environ.get('GIT_AUTHOR', 'Vidhi Jain <60235738+vidhij23@users.noreply.github.com>').encode()
    message = (
        b"PAPF: pipeline, metrics, and measurement experiments\n\n"
        b"Pipeline for conditioning LLMs to simulate individual survey respondents\n"
        b"(psychological features -> personas -> cognitive-framework mapping ->\n"
        b"steering), with metrics computed from expressed reasoning, predictions,\n"
        b"and internal representations across three survey datasets and five model\n"
        b"families.\n\n"
        b"Raw survey data is excluded (ANES and WVS data-use agreements; the\n"
        b"battleground workbook is proprietary); all derived files regenerate from\n"
        b"the build scripts. Committed with dulwich because the git binary is\n"
        b"unavailable on this machine.\n")
    sha = porcelain.commit(repo=ROOT, message=message,
                           committer=author, author=author)
    print(f"\ncommitted {sha.decode()[:12]}  ({len(files)} files tracked)")

    with open(os.path.join(ROOT, '.git', 'HEAD'), 'rb') as fh:
        print(f"HEAD -> {fh.read().decode().strip()}")


if __name__ == '__main__':
    main()
