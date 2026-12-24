#!/bin/bash
set -eu
exec "$(dirname "$0")/run.sh" test "${1:-60}"
