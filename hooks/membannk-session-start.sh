#!/usr/bin/env bash
# MemBannk SessionStart hook: tells Claude to pull prior cross-agent context.
# Output on stdout is added to Claude's context at session start.

set -u

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$PWD}"
PROJECT_NAME="$(basename "$PROJECT_DIR")"

if git -C "$PROJECT_DIR" rev-parse --show-toplevel >/dev/null 2>&1; then
  REPO_ROOT="$(git -C "$PROJECT_DIR" rev-parse --show-toplevel)"
  BRANCH="$(git -C "$PROJECT_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
else
  REPO_ROOT="$PROJECT_DIR"
  BRANCH="none"
fi

cat <<EOF
[MemBannk session context]
Project: ${PROJECT_NAME}
Repository root: ${REPO_ROOT}
Git branch: ${BRANCH}

Before starting work, search MemBannk (search_kb) for this project and task.
Look for: discussions from other agents (ChatGPT, Claude, Gemini, Grok), architecture,
decisions, rejected alternatives, open questions, unfinished work, and prior implementation details.
Reconcile anything you find with the current codebase. Do not trust stale memory blindly.
EOF

exit 0
