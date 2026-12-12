#!/usr/bin/env bash
set -euo pipefail

readonly FDB_VERSION="7.3.69"
readonly FDB_CLIENT_SHA256="ea59d1708519798c7bc4f514cd29af1ac8e41dccbec4371f22d86b713ea81cbf"
readonly FDB_SERVER_SHA256="1a4088133d088be93a868e26e058250040ddfa725580701170ad2fb9e3d38ede"
readonly MODE="${1:-}"

if [[ $# -ne 1 || ("$MODE" != "client" && "$MODE" != "server" && "$MODE" != "restart") ]]; then
  echo "usage: $0 client|server|restart" >&2
  exit 2
fi

wait_until_ready() {
  for _ in {1..30}; do
    if timeout 3s fdbcli --exec "status minimal"; then
      return
    fi
    sleep 1
  done

  echo "FoundationDB did not become ready" >&2
  exit 1
}

# Succeeds once data distribution is healthy and every storage server runs
# the storage engine named by $1.
storage_engine_is() {
  timeout 10s fdbcli --exec "status json" | python3 -c '
import json, sys
cluster = json.load(sys.stdin)["cluster"]
engines = [
    role.get("storage_metadata", {}).get("storage_engine")
    for process in cluster["processes"].values()
    for role in process.get("roles", [])
    if role["role"] == "storage"
]
healthy = cluster.get("data", {}).get("state", {}).get("name") == "healthy"
sys.exit(0 if healthy and engines and all(e == sys.argv[1] for e in engines) else 1)
' "$1"
}

if [[ "$MODE" == "restart" ]]; then
  sudo service foundationdb restart
  wait_until_ready
  exit 0
fi

PACKAGE_DIR="$(mktemp -d)"
readonly PACKAGE_DIR
trap 'rm -rf -- "$PACKAGE_DIR"' EXIT
readonly CLIENT_PACKAGE="$PACKAGE_DIR/foundationdb-clients.deb"
readonly SERVER_PACKAGE="$PACKAGE_DIR/foundationdb-server.deb"
readonly RELEASE_URL="https://github.com/apple/foundationdb/releases/download/$FDB_VERSION"

curl --fail --location --retry 3 \
  --output "$CLIENT_PACKAGE" \
  "$RELEASE_URL/foundationdb-clients_${FDB_VERSION}-1_amd64.deb"
printf '%s  %s\n' "$FDB_CLIENT_SHA256" "$CLIENT_PACKAGE" | sha256sum --check --strict

packages=("$CLIENT_PACKAGE")
if [[ "$MODE" == "server" ]]; then
  curl --fail --location --retry 3 \
    --output "$SERVER_PACKAGE" \
    "$RELEASE_URL/foundationdb-server_${FDB_VERSION}-1_amd64.deb"
  printf '%s  %s\n' "$FDB_SERVER_SHA256" "$SERVER_PACKAGE" | sha256sum --check --strict
  packages+=("$SERVER_PACKAGE")
fi

sudo env DEBIAN_FRONTEND=noninteractive apt-get install --yes "${packages[@]}"

if [[ "$MODE" == "client" ]]; then
  exit 0
fi

sudo service foundationdb restart
wait_until_ready

# The package creates one `memory` storage server capped at 1 GiB, which stalls
# every read and write once a large load fills it. Migrate to the disk-backed
# engine production uses; this is a no-op on an already migrated cluster.
readonly STORAGE_ENGINE="ssd-redwood-1"
fdbcli --exec "configure $STORAGE_ENGINE storage_migration_type=aggressive"
for _ in {1..150}; do
  if storage_engine_is "$STORAGE_ENGINE"; then
    exit 0
  fi
  sleep 2
done
echo "FoundationDB storage did not migrate to $STORAGE_ENGINE" >&2
exit 1
