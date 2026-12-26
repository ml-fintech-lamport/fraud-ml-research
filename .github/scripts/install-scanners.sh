#!/usr/bin/env bash
# Usage: .github/scripts/install-scanners.sh <target-directory>
# Downloads the pinned CI tools (linux x86_64) and checks each archive against its sha256.
set -euo pipefail
dest="${1:?usage: .github/scripts/install-scanners.sh <target-directory>}"
mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fetch() { # url sha256 path-in-archive
  local archive="$tmp/${1##*/}"
  curl -fsSL --retry 3 --retry-all-errors -o "$archive" "$1"
  echo "$2  $archive" | sha256sum --check --quiet
  tar -xzf "$archive" -C "$tmp" "$3"
  install -m 755 "$tmp/$3" "$dest/${3##*/}"
}

fetch https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz \
  551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb gitleaks
fetch https://github.com/aquasecurity/trivy/releases/download/v0.77.0/trivy_0.77.0_Linux-64bit.tar.gz \
  c9504e6ff8184b91e8e7266c84ad8538f76347f1e5488e07cb083855883cd9a6 trivy
echo "installed in $dest"
