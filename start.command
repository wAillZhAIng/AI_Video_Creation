#!/usr/bin/env bash
# macOS one-click launcher: double-click in Finder. Delegates to start.sh.
cd "$(dirname "$0")" || exit 1
exec /bin/bash ./start.sh "$@"
