#!/bin/bash
# colab_train.sh: run a LyriDiff training stage on a Google Colab GPU session.
#
#   new NAME GPU                          create a session, check the GPU
#   push-code NAME                        ship committed code (HEAD) to /content/repo
#   push-dir NAME LOCAL_DIR REMOTE_DIR    upload a directory; its contents end up in REMOTE_DIR
#   start NAME STAGE -- ARGS...           start lyridiff.cli.train detached on the VM
#   status NAME STAGE CKPT_DIR            one-shot status query
#   pull NAME CKPT_DIR LOCAL_DIR          download latest.pt (checksummed) and log.jsonl
#   sync NAME STAGE CKPT_DIR LOCAL_DIR INTERVAL_MIN DEADLINE_MIN [stop]
#                                         pull periodically until STAGE.done/.fail or the deadline
#   stop NAME                             stop the session, then print the balance
#
# Every colab call is wrapped in with_timeout.pl, which kills the whole process
# group at the deadline, so a hung `colab exec` cannot keep a session running.
# Long jobs run detached on the VM and report through /content/STAGE.done|.fail.
set -u

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SK="${COLAB_SKILL_SCRIPTS:-$HOME/.claude/skills/colab/scripts}"
WT="$SK/with_timeout.pl"
SCRATCH="${COLAB_TRAIN_SCRATCH:-/Volumes/ExtendSSD-W/LyriDiff/tmp/colab_train}"
PART_BYTES=$((45 * 1024 * 1024))
TRAIN_PROC_RE='^python[0-9.]* .*-m lyridiff\.cli\.train( |$)'
COLAB_NOISE='^\[colab\] (A new version|Run .colab update|To silence)'

die() { echo "colab_train: $*" >&2; exit 1; }
say() { echo "colab_train: $*" >&2; }

usage() {
  cat >&2 <<'EOF'
usage: colab_train.sh SUBCOMMAND ...
  new NAME GPU                          create a session and check the GPU
  push-code NAME                        ship committed code (HEAD) to /content/repo
  push-dir NAME LOCAL_DIR REMOTE_DIR    upload a directory; contents end up in REMOTE_DIR
  start NAME STAGE -- ARGS...           start lyridiff.cli.train detached
  status NAME STAGE CKPT_DIR            one-shot status query
  pull NAME CKPT_DIR LOCAL_DIR          download latest.pt (checksummed) and log.jsonl
  sync NAME STAGE CKPT_DIR LOCAL_DIR INTERVAL_MIN DEADLINE_MIN [stop]
  stop NAME                             stop the session and print the balance
EOF
  exit 2
}

check_name() { [[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] || die "bad name: $1"; }
check_remote() { [[ "$1" =~ ^/content/[A-Za-z0-9_./-]+$ ]] || die "remote path must be under /content and plain: $1"; }
check_number() { [[ "$1" =~ ^[1-9][0-9]*$ ]] || die "expected a positive integer: $1"; }

need_tools() {
  [ -x "$WT" ] || die "with_timeout.pl not found at $WT (set COLAB_SKILL_SCRIPTS)"
  command -v colab >/dev/null 2>&1 || die "colab CLI not on PATH"
  mkdir -p "$SCRATCH" || die "cannot create scratch directory $SCRATCH"
}

# capped SECONDS cmd... : run a command with a hard time cap (whole process group killed).
capped() { local secs=$1; shift; "$WT" "$secs" "$@"; }

# colab_cli SECONDS args... : colab CLI call with a time cap and update-banner noise removed.
colab_cli() {
  local secs=$1 out rc
  shift
  out=$(capped "$secs" colab "$@" 2>&1)
  rc=$?
  printf '%s\n' "$out" | grep -Ev "$COLAB_NOISE"
  return $rc
}

# retry N cmd... : run a command up to N times with a pause between attempts.
retry() {
  local n=$1 i rc
  shift
  for ((i = 1; i <= n; i++)); do
    "$@" && return 0
    rc=$?
    say "attempt $i/$n failed (rc=$rc): $1"
    [ "$i" -lt "$n" ] && /bin/sleep 15
  done
  return 1
}

# vm_run NAME LIMIT_S 'shell command'
# Runs a shell command on the VM through `colab exec` (python wrapper, shell=True).
# Prints the command's output. Returns the command's exit status, or 255 when the
# exec itself failed (connection lost, time cap, no result marker).
vm_run() {
  local name=$1 lim=$2 cmd=$3 jcmd py out rc
  jcmd=$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1]))' "$cmd") || return 255
  py="import subprocess
r = subprocess.run($jcmd, shell=True, capture_output=True, text=True, errors='replace')
print(r.stdout + r.stderr)
print('__RC__=%d' % r.returncode)"
  out=$(printf '%s\n' "$py" | capped $((lim + 40)) colab exec -s "$name" --timeout "$lim" 2>&1)
  rc=$(printf '%s\n' "$out" | sed -n 's/^__RC__=\([0-9][0-9]*\)$/\1/p' | tail -n 1)
  printf '%s\n' "$out" | grep -Ev "$COLAB_NOISE" | grep -v '^__RC__=' || true
  [ -n "$rc" ] || return 255
  return "$rc"
}

vm_retry() { local n=$1; shift; retry "$n" vm_run "$@"; }

# vm_sha_once NAME REMOTE_FILE : prints the sha256 of a file on the VM (one attempt).
vm_sha_once() {
  local out
  out=$(vm_run "$1" 300 "sha256sum $2 | cut -d' ' -f1") || return 1
  printf '%s\n' "$out" | grep -E '^[0-9a-f]{64}$' | tail -n 1 | grep -E '^[0-9a-f]{64}$'
}

# train_count NAME : prints how many lyridiff.cli.train processes run on the VM.
# The pattern is anchored at the start of the argument string, so the querying
# shell and grep (whose arguments begin with "/bin/sh" or "grep") do not match.
train_count() {
  local out
  out=$(vm_run "$1" 90 "ps -eo args | grep -cE '$TRAIN_PROC_RE' || true") || return 1
  printf '%s\n' "$out" | grep -E '^[0-9]+$' | tail -n 1 | grep -E '^[0-9]+$'
}

# upload_file NAME LOCAL REMOTE : uploads one file and checks its sha256 on the VM.
# Files over 45 MB are split into parts (the CLI rejects large single uploads with
# HTTP 400), uploaded one by one, concatenated on the VM and then checked.
upload_file() {
  local name=$1 local_path=$2 remote=$3 size sha rsha work part
  size=$(stat -f%z "$local_path") || return 1
  sha=$(shasum -a 256 "$local_path" | awk '{print $1}')
  [ -n "$sha" ] || return 1
  if [ "$size" -le "$PART_BYTES" ]; then
    retry 3 colab_cli 900 upload -s "$name" "$local_path" "$remote" >/dev/null || return 1
  else
    work=$(mktemp -d "$SCRATCH/up.XXXXXX") || return 1
    split -b 45m -a 3 -d "$local_path" "$work/part." || { rm -rf "$work"; return 1; }
    for part in "$work"/part.*; do
      retry 3 colab_cli 900 upload -s "$name" "$part" "$remote.$(basename "$part")" >/dev/null \
        || { rm -rf "$work"; return 1; }
    done
    rm -rf "$work"
    vm_retry 2 "$name" 300 "cat $remote.part.* > $remote && rm -f $remote.part.*" >/dev/null || return 1
  fi
  rsha=$(retry 3 vm_sha_once "$name" "$remote") || { say "could not read sha256 of $remote on the VM"; return 1; }
  if [ "$rsha" != "$sha" ]; then
    say "sha256 mismatch for $remote (local $sha, VM $rsha)"
    return 1
  fi
  say "uploaded $remote ($size bytes, sha256 ok)"
}

cmd_new() {
  local name=$1 gpu=$2
  colab_cli 120 usage || die "colab usage failed"
  colab_cli 300 new -s "$name" --gpu "$gpu" || die "colab new failed for $name"
  vm_run "$name" 120 "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && python --version && python -c 'import torch;print(\"cuda_available\", torch.cuda.is_available())'" \
    || die "session $name is not ready"
}

cmd_push_code() {
  local name=$1 rev tgz
  rev=$(git -C "$REPO" rev-parse HEAD) || die "not a git repository: $REPO"
  if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
    say "warning: tracked files have uncommitted changes; only HEAD ($rev) is shipped"
  fi
  tgz="$SCRATCH/code.$$.tar.gz"
  git -C "$REPO" archive --format=tar.gz -o "$tgz" HEAD lyridiff requirements.txt pyproject.toml \
    || die "git archive failed"
  [ "$(train_count "$name")" = 0 ] || die "training is running; refusing to replace /content/repo"
  upload_file "$name" "$tgz" /content/code.tar.gz || { rm -f "$tgz"; die "code upload failed"; }
  rm -f "$tgz"
  vm_retry 2 "$name" 300 "rm -rf /content/repo && mkdir -p /content/repo && tar -xzf /content/code.tar.gz -C /content/repo && rm -f /content/code.tar.gz && echo $rev > /content/repo/COMMIT && python -m pip install -q sentencepiece && echo COMMIT=\$(cat /content/repo/COMMIT)" \
    || die "unpacking code on the VM failed"
  say "shipped $rev to /content/repo"
}

cmd_push_dir() {
  local name=$1 src=$2 dst=$3 work tgz remote_tgz
  [ -d "$src" ] || die "not a directory: $src"
  check_remote "$dst"
  [ "$(train_count "$name")" = 0 ] || die "training is running; refusing to replace $dst"
  work=$(mktemp -d "$SCRATCH/dir.XXXXXX") || die "mktemp failed"
  tgz="$work/payload.tar.gz"
  remote_tgz="/content/xfer/$(basename "$dst").$$.tar.gz"
  COPYFILE_DISABLE=1 tar -C "$src" -czf "$tgz" . || { rm -rf "$work"; die "tar failed for $src"; }
  vm_retry 2 "$name" 60 "mkdir -p /content/xfer" >/dev/null || { rm -rf "$work"; die "cannot create /content/xfer"; }
  upload_file "$name" "$tgz" "$remote_tgz" || { rm -rf "$work"; die "upload of $src failed"; }
  rm -rf "$work"
  vm_retry 2 "$name" 300 "rm -rf $dst && mkdir -p $dst && tar -xzf $remote_tgz -C $dst && rm -f $remote_tgz && echo UNPACKED=$dst && ls -A $dst | wc -l" \
    || die "unpacking into $dst failed"
  say "pushed $src -> $dst"
}

cmd_start() {
  local name=$1 stage=$2 args script b64 n
  shift 2
  [ "${1:-}" = "--" ] && shift
  [[ "$stage" =~ ^[A-Za-z0-9_-]+$ ]] || die "bad STAGE name: $stage"
  [ $# -gt 0 ] || die "no arguments given for lyridiff.cli.train"
  args=$(printf '%q ' "$@")
  script=$(printf '#!/bin/bash\nset -e\ncd /content/repo\nexport PYTHONUNBUFFERED=1\nexport PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\npython -m lyridiff.cli.train %s> /content/%s.log 2>&1\n' "$args" "$stage")
  b64=$(printf '%s' "$script" | base64 | tr -d '\n')
  n=$(train_count "$name") || die "cannot query the VM"
  [ "$n" = 0 ] || die "$n training process(es) already running; refusing to start"
  vm_run "$name" 120 "( rm -f /content/$stage.done /content/$stage.fail && test -d /content/repo/lyridiff/cli && echo $b64 | base64 -d > /content/$stage.sh ) || { echo PREP_FAILED; exit 7; }; nohup bash -c 'bash /content/$stage.sh && touch /content/$stage.done || touch /content/$stage.fail' > /content/$stage.out 2>&1 < /dev/null & echo STARTED" \
    || die "could not start $stage"
  /bin/sleep 10
  n=$(train_count "$name") || die "cannot query the VM after start"
  [ "$n" -ge 1 ] || die "no training process found 10 s after start; see /content/$stage.log on the VM"
  say "started stage $stage (train processes: $n); sentinels /content/$stage.done or .fail"
}

cmd_status() {
  local name=$1 stage=$2 ckpt=$3
  check_remote "$ckpt"
  vm_run "$name" 90 "echo train_processes=\$(ps -eo args | grep -cE '$TRAIN_PROC_RE' || true); for s in done fail; do [ -e /content/$stage.\$s ] && echo sentinel=\$s; done; echo log_jsonl_last=\$(tail -n 1 $ckpt/log.jsonl 2>/dev/null); echo '--- stage log (last 3 lines)'; tail -n 3 /content/$stage.log 2>/dev/null; echo '--- gpu'; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null; echo '--- checkpoint dir'; find $ckpt -maxdepth 1 -type f -printf '%f %s bytes\n' 2>/dev/null"
}

# pull_once NAME STAGE CKPT_DIR LOCAL_DIR
# Copies latest.pt and log.jsonl on the VM to a temporary name, downloads them,
# and replaces the local files only after the sha256 matches. Sets PULL_SENTINEL to
# done, fail or none (STAGE empty: no sentinel check). Returns non-zero on failure.
PULL_SENTINEL=none
pull_once() {
  local name=$1 stage=$2 ckpt=$3 dir=$4 out rc sha loc_sha file step extra
  local sentinel_cmd="s=none; [ -e /content/$stage.done ] && s=done; [ -e /content/$stage.fail ] && s=fail; echo SENTINEL=\$s;"
  [ -n "$stage" ] || sentinel_cmd="echo SENTINEL=none;"
  # Sentinel is read before the copy, so a DONE seen here means latest.pt is final.
  out=$(vm_run "$name" 120 "$sentinel_cmd if [ ! -f $ckpt/latest.pt ]; then echo NO_CKPT; exit 0; fi; mkdir -p /content/pull && rm -f /content/pull/* && cp $ckpt/latest.pt /content/pull/latest.pt && { cp $ckpt/log.jsonl /content/pull/log.jsonl 2>/dev/null || true; }; for f in DONE FAIL; do [ -e $ckpt/\$f ] && cp $ckpt/\$f /content/pull/\$f && echo EXTRA=\$f; done; echo SHA=\$(sha256sum /content/pull/latest.pt | cut -d' ' -f1)")
  rc=$?
  [ $rc -eq 0 ] || return 1
  PULL_SENTINEL=$(printf '%s\n' "$out" | sed -n 's/^SENTINEL=//p' | tail -n 1)
  [ -n "$PULL_SENTINEL" ] || PULL_SENTINEL=none
  if printf '%s\n' "$out" | grep -qx 'NO_CKPT'; then
    say "no checkpoint yet ($ckpt/latest.pt missing)"
    return 0
  fi
  sha=$(printf '%s\n' "$out" | sed -n 's/^SHA=//p' | tail -n 1)
  [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || { say "could not read the VM checksum"; return 1; }
  mkdir -p "$dir" || return 1
  # latest.pt: download to .part, verify, then rename.
  retry 3 colab_cli 1800 download -s "$name" /content/pull/latest.pt "$dir/latest.pt.part" >/dev/null \
    || { rm -f "$dir/latest.pt.part"; return 1; }
  loc_sha=$(shasum -a 256 "$dir/latest.pt.part" | awk '{print $1}')
  if [ "$loc_sha" != "$sha" ]; then
    say "checksum mismatch after download; keeping the previous latest.pt"
    rm -f "$dir/latest.pt.part"
    return 1
  fi
  mv -f "$dir/latest.pt.part" "$dir/latest.pt" || return 1
  # Small files: log.jsonl and optional DONE/FAIL markers.
  for file in log.jsonl $(printf '%s\n' "$out" | sed -n 's/^EXTRA=//p'); do
    retry 3 colab_cli 300 download -s "$name" "/content/pull/$file" "$dir/$file.part" >/dev/null \
      || { rm -f "$dir/$file.part"; return 1; }
    mv -f "$dir/$file.part" "$dir/$file" || return 1
  done
  step=$(python3 -c '
import json, sys
last = None
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if line:
        try:
            last = json.loads(line)
        except ValueError:
            pass
print(last.get("step", "?") if isinstance(last, dict) else "none")
' "$dir/log.jsonl" 2>/dev/null) || step=unknown
  say "pulled latest.pt (step $step, sha256 ok) into $dir; VM sentinel: $PULL_SENTINEL"
}

cmd_pull() {
  local name=$1 ckpt=$2 dir=$3
  check_remote "$ckpt"
  pull_once "$name" "" "$ckpt" "$dir" || die "pull failed"
}

cmd_sync() {
  local name=$1 stage=$2 ckpt=$3 dir=$4 interval=$5 deadline=$6 stop_flag=${7:-}
  local end fails=0 reason code now left nap
  check_remote "$ckpt"
  check_number "$interval"
  check_number "$deadline"
  end=$(( $(date +%s) + deadline * 60 ))
  while :; do
    if pull_once "$name" "$stage" "$ckpt" "$dir"; then
      fails=0
      case "$PULL_SENTINEL" in
        done) reason="$stage finished (DONE)"; code=0; break ;;
        fail) reason="$stage failed (FAIL)"; code=4; break ;;
      esac
    else
      fails=$((fails + 1))
      say "poll failed ($fails/5)"
      if [ "$fails" -ge 5 ]; then reason="5 consecutive failed polls"; code=2; break; fi
    fi
    now=$(date +%s)
    if [ "$now" -ge "$end" ]; then reason="deadline reached"; code=3; break; fi
    left=$((end - now))
    nap=$((interval * 60))
    [ "$nap" -gt "$left" ] && nap=$left
    /bin/sleep "$nap"
  done
  say "sync ended: $reason"
  if [ "$stop_flag" = stop ]; then
    cmd_stop "$name" || say "stop failed; check the session by hand"
  fi
  exit "$code"
}

cmd_stop() {
  local name=$1 rc
  colab_cli 180 stop -s "$name"
  rc=$?
  colab_cli 120 usage || true
  return $rc
}

need_tools
case "${1:-}" in
  new)
    [ $# -eq 3 ] || usage
    check_name "$2"; cmd_new "$2" "$3" ;;
  push-code)
    [ $# -eq 2 ] || usage
    check_name "$2"; cmd_push_code "$2" ;;
  push-dir)
    [ $# -eq 4 ] || usage
    check_name "$2"; cmd_push_dir "$2" "$3" "$4" ;;
  start)
    [ $# -ge 3 ] || usage
    check_name "$2"; cmd_start "$2" "$3" "${@:4}" ;;
  status)
    [ $# -eq 4 ] || usage
    check_name "$2"; cmd_status "$2" "$3" "$4" ;;
  pull)
    [ $# -eq 4 ] || usage
    check_name "$2"; cmd_pull "$2" "$3" "$4" ;;
  sync)
    [ $# -ge 7 ] && [ $# -le 8 ] || usage
    check_name "$2"; cmd_sync "$2" "$3" "$4" "$5" "$6" "$7" "${8:-}" ;;
  stop)
    [ $# -eq 2 ] || usage
    check_name "$2"; cmd_stop "$2" ;;
  *) usage ;;
esac
