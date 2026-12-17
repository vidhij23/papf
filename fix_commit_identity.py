#!/usr/bin/env python3
"""
Rewrite the commit identity and force-push.

The initial commits carried a placeholder author string derived from the
local machine account. GitHub cannot map that to an account, so
the commits render with a generic avatar and no profile link. This rebuilds the
same two commits with the correct identity, preserving trees, messages and
timestamps, then force-pushes.

Safe to rewrite history here: the repository is private, two commits old, and
has no other clones.

The GitHub noreply address is used rather than a personal email so that commit
metadata never carries one, while GitHub still attributes the commits.

Note on output: dulwich's push echoes the full remote URL on success, which
would print the token. stdout/stderr are captured during the push and a
sanitised message is printed instead.
"""
import contextlib
import io
import os
import re
import sys

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))

from dulwich import porcelain
from dulwich.objects import Commit
from dulwich.repo import Repo

ROOT = os.path.dirname(os.path.abspath(__file__))
OWNER, REPO = 'vidhij23', 'papf'
IDENTITY = b'Vidhi Jain <60235738+vidhij23@users.noreply.github.com>'

r = Repo(ROOT)

# oldest -> newest
chain = []
sha = r.refs[b'refs/heads/main']
while True:
    c = r[sha]
    chain.append(c)
    if not c.parents:
        break
    sha = c.parents[0]
chain.reverse()

print(f"rewriting {len(chain)} commits -> {IDENTITY.decode()}\n")

new_parent = None
for old in chain:
    n = Commit()
    n.tree = old.tree
    n.parents = [new_parent] if new_parent else []
    n.author = IDENTITY
    n.committer = IDENTITY
    n.author_time = old.author_time
    n.author_timezone = old.author_timezone
    n.commit_time = old.commit_time
    n.commit_timezone = old.commit_timezone
    n.encoding = old.encoding
    n.message = old.message
    r.object_store.add_object(n)
    subject = old.message.decode().split('\n')[0]
    print(f"  {old.id.decode()[:10]} -> {n.id.decode()[:10]}  {subject[:58]}")
    new_parent = n.id

r.refs[b'refs/heads/main'] = new_parent
print(f"\nrefs/heads/main -> {new_parent.decode()[:12]}")

token = os.environ['GITHUB_TOKEN']
url = f'https://x-access-token:{token}@github.com/{OWNER}/{REPO}.git'

buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        porcelain.push(r, url, [b'refs/heads/main:refs/heads/main'], force=True)
    ok = True
except Exception as e:
    ok = False
    err = re.sub(r'https://[^@\s]+@', 'https://***@', str(e))

# never echo captured output verbatim - it contains the tokenised URL
if ok:
    print(f"force-pushed to github.com/{OWNER}/{REPO} (main)")
else:
    print(f"push failed: {err}", file=sys.stderr)
    sys.exit(1)
