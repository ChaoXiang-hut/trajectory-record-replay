#!/usr/bin/env bash
# Run the plugin against a uni-agent checkout without installing the framework.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UNI_AGENT_REPO="${UNI_AGENT_REPO:-/home/xc/agent/uni-agent-official}"
export PYTHONPATH="${UNI_AGENT_REPO}${PYTHONPATH:+:$PYTHONPATH}"
exec "${HERE}/.venv/bin/python" -m uni_agent_replay "$@"
