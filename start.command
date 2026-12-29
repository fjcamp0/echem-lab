#!/usr/bin/env bash
# Double-click launcher for macOS: Finder opens .command files in Terminal.
#
# Before starting, it warns when this copy is behind GitHub: the app runs whatever is in
# this folder, and nothing else updates it. It never pulls by itself (a pull can stop on
# local changes, and that is the user's call). Without git, a remote or a network it
# starts as before. Written for macOS's bash 3.2.
cd "$(dirname "$0")" || exit 1

FETCH_WAIT_HALF_S=16 # 8 s: enough for a fetch on a normal network, short when offline

check_updates() {
  command -v git >/dev/null 2>&1 || return 0
  # Only a copy whose repository tracks this launcher: a folder copied into some other
  # repository must not report that repository's state as echem-lab's.
  git ls-files --error-unmatch start.command >/dev/null 2>&1 || return 0
  local upstream branch behind ahead pid n=0
  if ! branch=$(git symbolic-ref -q --short HEAD); then
    echo "Note: this copy is on a fixed commit or tag, not a branch: not checked for updates."
    return 0
  fi
  if [ "$branch" != "main" ]; then
    echo "Note: this copy is on branch '$branch', not main."
  fi
  upstream=$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null) || return 0
  # In the background with a deadline: offline, the app must still start. set -m gives
  # the fetch its own process group, so a kill also stops git's network helper. No
  # prompts: a stopped background ssh would leave its passphrase or host-key question on
  # screen, unanswerable, and swallow what the user types next.
  set -m
  GIT_TERMINAL_PROMPT=0 GCM_INTERACTIVE=never GIT_SSH_COMMAND="ssh -o BatchMode=yes" \
    git fetch --quiet </dev/null >/dev/null 2>&1 &
  pid=$!
  set +m
  while kill -0 "$pid" 2>/dev/null && [ "$n" -lt "$FETCH_WAIT_HALF_S" ]; do
    sleep 0.5
    n=$((n + 1))
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -- "-$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    echo "Could not reach GitHub to check for updates; starting this copy."
    return 0
  fi
  if ! wait "$pid"; then
    echo "Could not check GitHub for updates; starting this copy."
    return 0
  fi
  # Commits that touch this folder only: echem-lab shares its repository with other tools.
  behind=$(git rev-list --count "HEAD..$upstream" -- . 2>/dev/null) || return 0
  [ "$behind" -gt 0 ] || return 0
  ahead=$(git rev-list --count "$upstream..HEAD" 2>/dev/null) || ahead=0
  echo "=================================================================="
  echo " This copy of echem-lab is $behind commit(s) behind $upstream."
  echo " The app will start, but it is not the latest version."
  if [ -n "$(git status --porcelain -- . 2>/dev/null)" ] || [ "$ahead" -gt 0 ]; then
    echo " This copy also has local changes or commits: update it by hand"
    echo " (commit or stash them, then git pull) in:"
    printf '   %s\n' "$(git rev-parse --show-toplevel)"
  else
    echo " To update, close this window, run in Terminal:"
    printf '   cd %q && git pull --ff-only\n' "$(git rev-parse --show-toplevel)"
    echo " and double-click start.command again."
  fi
  echo "=================================================================="
  read -r -p "Press Enter to start this version anyway: " _
}

check_updates
exec ./start.sh
