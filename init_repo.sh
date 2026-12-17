#!/bin/bash
# Initialise the git repository and make the first commit.
#
# Run this AFTER the Xcode Command Line Tools are installed, i.e. after
#   xcode-select --install
# completes (git is unavailable until then).
#
# Safety: this refuses to commit if anything staged looks like a credential, a
# raw third-party data file, or the confidential manuscript. The check runs on
# the actual staged set rather than on assumptions about .gitignore, because a
# single unanchored pattern can silently include or exclude an entire tree.
set -euo pipefail
cd "$(dirname "$0")"

if ! git --version >/dev/null 2>&1; then
  echo "git is not working. Run:  xcode-select --install" >&2
  exit 1
fi

[ -d .git ] || { git init -q; echo "initialised empty repository"; }
git add -A

echo "=== staged files: $(git diff --cached --name-only | wc -l | tr -d ' ') ==="

FAIL=0

# 1. credentials, by filename
if git diff --cached --name-only | grep -qE '(^|/)\.env($|\.)'; then
  echo "BLOCKED: a .env file is staged" >&2; FAIL=1
fi

# 2. credentials, by content
for f in $(git diff --cached --name-only); do
  [ -f "$f" ] || continue
  if grep -qIE '(sk-[A-Za-z0-9_-]{20,}|fw_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})' "$f" 2>/dev/null; then
    echo "BLOCKED: credential-like string in $f" >&2; FAIL=1
  fi
done

# 3. the confidential manuscript
if git diff --cached --name-only | grep -qiE 'Mind_the_Gap.*\.pdf'; then
  echo "BLOCKED: the submitted manuscript is staged (marked confidential)" >&2; FAIL=1
fi

# 4. raw third-party survey data
if git diff --cached --name-only | grep -qiE '(HIPO.*\.xlsx|WVS_Cross-National.*\.csv|anes_timeseries.*\.csv|_QUESTIONNAIRE_.*\.pdf)'; then
  echo "BLOCKED: raw third-party survey data is staged (data-use agreements)" >&2; FAIL=1
fi

# 5. the .gitignore anchoring trap that would exclude analysis/anes/
if ! git diff --cached --name-only | grep -q '^analysis/anes/papf_lib.py$'; then
  echo "BLOCKED: analysis/anes/papf_lib.py is NOT staged - check .gitignore for an" >&2
  echo "         unanchored 'anes/' pattern, which matches any directory of that name." >&2
  FAIL=1
fi

if [ "$FAIL" -ne 0 ]; then
  echo >&2
  echo "Nothing committed. Fix .gitignore and re-run." >&2
  exit 1
fi

echo "safety checks passed:"
echo "  no credentials staged"
echo "  no confidential manuscript staged"
echo "  no raw third-party data staged"
echo "  pipeline code present"
echo
git -c user.name="${GIT_AUTHOR_NAME:-$(whoami)}" \
    -c user.email="${GIT_AUTHOR_EMAIL:-$(whoami)@local}" \
    commit -q -m "PAPF: pipeline, metrics, and measurement experiments

Pipeline for conditioning LLMs to simulate individual survey respondents
(psychological features -> personas -> cognitive-framework mapping ->
steering), with metrics computed from expressed reasoning, predictions, and
internal representations across three survey datasets and five model families.

Raw survey data is excluded (ANES and WVS data-use agreements; the battleground
workbook is proprietary); all derived files regenerate from the build scripts."

echo "committed. $(git rev-list --count HEAD) commit(s), $(git ls-files | wc -l | tr -d ' ') files tracked."
echo
echo "Next, create the PRIVATE remote and push:"
echo "  gh repo create papf --private --source=. --remote=origin --push"
echo "or, without gh:"
echo "  (create an empty private repo on github.com, then)"
echo "  git remote add origin git@github.com:<you>/papf.git"
echo "  git branch -M main && git push -u origin main"
