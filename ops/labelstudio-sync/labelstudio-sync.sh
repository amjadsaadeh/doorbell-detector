#!/usr/bin/env bash
# Trigger Label Studio to synchronize a project's cloud storages, then wait for
# each sync to finish.
#
#   import (source) storages : bucket -> Label Studio, creates tasks for new audio
#                              (raw/, raw/esp32-recordings/<device>/)
#   export (target) storages : Label Studio -> bucket, backs up annotations
#                              (annotations/)
#
# Imports run before exports, so annotations on freshly imported tasks are
# exported in the same pass. Exits non-zero if any sync fails or times out, so
# the systemd unit shows as failed and the journal holds the reason.
#
# Configuration (environment, e.g. via systemd EnvironmentFile):
#   LABEL_STUDIO_URL       required  e.g. https://labelstudio.example
#   LABEL_STUDIO_API_KEY   required  personal access token (JWT refresh token)
#   LS_PROJECT_ID          default 1
#   LS_SYNC_DIRECTION      import | export | both   (default both)
#   LS_SYNC_TIMEOUT        seconds to wait per storage (default 900)
#   LS_POLL_INTERVAL       seconds between status polls (default 5)
#
# Usage: labelstudio-sync.sh [--dry-run] [--env-file FILE]
#   --dry-run    list the storages that would be synced, trigger nothing
#   --env-file   source FILE first (handy for manual runs, e.g. the repo .env)
set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --env-file) set -a; # shellcheck disable=SC1090
                source "$2"; set +a; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

: "${LABEL_STUDIO_URL:?LABEL_STUDIO_URL is not set}"
: "${LABEL_STUDIO_API_KEY:?LABEL_STUDIO_API_KEY is not set}"
PROJECT="${LS_PROJECT_ID:-1}"
DIRECTION="${LS_SYNC_DIRECTION:-both}"
TIMEOUT="${LS_SYNC_TIMEOUT:-900}"
INTERVAL="${LS_POLL_INTERVAL:-5}"
BASE="${LABEL_STUDIO_URL%/}/api"

case "$DIRECTION" in import|export|both) ;; *)
  echo "LS_SYNC_DIRECTION must be import, export or both (got '$DIRECTION')" >&2; exit 2 ;;
esac
for bin in curl jq; do
  command -v "$bin" >/dev/null || { echo "missing dependency: $bin" >&2; exit 2; }
done

log() { printf '%s\n' "$*"; }

# Personal access tokens are JWT refresh tokens; the API wants a short-lived
# access token as Bearer (the legacy "Token" header returns 401).
ACCESS_TOKEN=""
refresh_token() {
  ACCESS_TOKEN=$(curl -sS --fail-with-body --max-time 30 -X POST "$BASE/token/refresh" \
      -H "Content-Type: application/json" \
      --data "$(jq -cn --arg r "$LABEL_STUDIO_API_KEY" '{refresh: $r}')" \
    | jq -er .access) || { echo "token exchange failed" >&2; return 1; }
}

# api METHOD PATH -> body on stdout. Refreshes the access token once on 401,
# since a long sync can outlive it.
api() {
  local method=$1 path=$2 out code attempt
  for attempt in 1 2; do
    [[ -n "$ACCESS_TOKEN" ]] || refresh_token
    out=$(curl -sS --max-time 60 -X "$method" -w '\n%{http_code}' \
            -H "Authorization: Bearer $ACCESS_TOKEN" \
            -H "Content-Type: application/json" "$BASE/$path") || return 1
    code=${out##*$'\n'}; out=${out%$'\n'*}
    if [[ "$code" == 401 && $attempt == 1 ]]; then ACCESS_TOKEN=""; continue; fi
    if [[ "$code" != 2?? ]]; then
      echo "$method /api/$path -> HTTP $code: ${out:0:300}" >&2; return 1
    fi
    printf '%s' "$out"; return 0
  done
}

# sync_storage KIND(import|export) TYPE ID TITLE
sync_storage() {
  local kind=$1 type=$2 id=$3 title=$4 prefix path status body waited=0 count before now
  prefix=$([[ $kind == export ]] && echo "storages/export" || echo "storages")
  path="$prefix/$type/$id"

  if (( DRY_RUN )); then log "[dry-run] would sync $kind storage #$id '$title' ($type)"; return 0; fi

  # Right after the POST the storage can still report the *previous* sync as
  # completed, so a terminal status only counts once last_sync has moved.
  before=$(api GET "$path" | jq -r '.last_sync // ""') || return 1
  log "sync $kind storage #$id '$title' ($type): triggering"
  api POST "$path/sync" >/dev/null || return 1

  while :; do
    body=$(api GET "$path") || return 1
    status=$(jq -r '.status // "unknown"' <<<"$body")
    now=$(jq -r '.last_sync // ""' <<<"$body")
    [[ "$now" == "$before" && $status == completed* ]] && status="pending (previous result)"
    case "$status" in
      completed)
        count=$(jq -r '.last_sync_count // 0' <<<"$body")
        log "sync $kind storage #$id '$title': completed, $count item(s) synced"
        return 0 ;;
      completed_with_errors)
        log "sync $kind storage #$id '$title': completed WITH ERRORS" >&2
        jq -r '.traceback // empty' <<<"$body" | tail -n 20 >&2
        return 1 ;;
      failed)
        log "sync $kind storage #$id '$title': FAILED" >&2
        jq -r '.traceback // empty' <<<"$body" | tail -n 20 >&2
        return 1 ;;
    esac
    if (( waited >= TIMEOUT )); then
      log "sync $kind storage #$id '$title': still '$status' after ${TIMEOUT}s, giving up" >&2
      return 1
    fi
    sleep "$INTERVAL"; waited=$(( waited + INTERVAL ))
  done
}

# sync_all KIND LIST_PATH
sync_all() {
  local kind=$1 list_path=$2 storages n rc=0 type id title
  storages=$(api GET "$list_path?project=$PROJECT") || return 1
  n=$(jq 'length' <<<"$storages")
  if (( n == 0 )); then log "no $kind storages on project $PROJECT"; return 0; fi
  while IFS=$'\t' read -r type id title; do
    sync_storage "$kind" "$type" "$id" "$title" || rc=1
  done < <(jq -r '.[] | [.type, (.id|tostring), (.title // "")] | @tsv' <<<"$storages")
  return $rc
}

rc=0
if [[ $DIRECTION == import || $DIRECTION == both ]]; then sync_all import storages || rc=1; fi
if [[ $DIRECTION == export || $DIRECTION == both ]]; then sync_all export storages/export || rc=1; fi
if (( rc != 0 )); then log "one or more syncs failed" >&2
elif (( DRY_RUN )); then log "dry run: nothing triggered"
else log "all storages of project $PROJECT synced"; fi
exit $rc
