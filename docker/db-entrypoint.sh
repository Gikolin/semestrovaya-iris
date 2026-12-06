#!/bin/sh
set -eu

secret_dir=/run/iris-secrets
password_file="$secret_dir/postgres_password"
umask 077
mkdir -p "$secret_dir"

if [ ! -s "$password_file" ]; then
    if [ -n "${POSTGRES_PASSWORD:-}" ]; then
        printf '%s' "$POSTGRES_PASSWORD" > "$password_file"
    else
        od -vAn -N32 -tx1 /dev/urandom | tr -d ' \n' > "$password_file"
    fi
fi

chown 10001:10001 "$secret_dir" "$password_file"
chmod 700 "$secret_dir"
chmod 600 "$password_file"
POSTGRES_PASSWORD=$(cat "$password_file")
export POSTGRES_PASSWORD

exec docker-entrypoint.sh "$@"
