#!/usr/bin/env bash
set -euo pipefail
sha=${1:?Pass a tested commit SHA}
[[ $sha =~ ^[0-9a-f]{40}$ ]]
stack=${STACK_NAME:-steam-review}
output() {
  aws cloudformation describe-stacks --stack-name "$stack" --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}
id=$(output InstanceId)
url=$(output Dashboard)
[[ $id == i-* && $url == http://* ]]
for attempt in {1..60}; do
  state=$(aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$id" --query 'InstanceInformationList[0].PingStatus' --output text)
  [[ $state == Online ]] && break
  sleep 10
done
[[ $state == Online ]]
params=$(python3 - "$sha" <<'PY'
import json, sys
print(json.dumps({"commands": ["""set -eu
cloud-init status --wait
mkdir -p /opt/steam
cd /opt/steam
git init -q
git fetch --depth=1 https://github.com/MemoryerTheOne/STEAM-DevOpsLab.git %s
git checkout --detach FETCH_HEAD
printf 'UI_BIND=0.0.0.0:80\\n' > .env
docker compose up -d --build --wait --wait-timeout 180
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml
python3 tests/http_check.py http://127.0.0.1/api/ --model
""" % sys.argv[1]]}))
PY
)
cmd=$(aws ssm send-command --document-name AWS-RunShellScript --instance-ids "$id" --parameters "$params" --query Command.CommandId --output text)
for attempt in {1..180}; do
  sleep 10
  state=$(aws ssm get-command-invocation --command-id "$cmd" --instance-id "$id" --query Status --output text)
  case "$state" in
    Success) curl -fsS "${url}api/health"; echo "$url"; exit 0 ;;
    Pending|InProgress|Delayed) continue ;;
    *) aws ssm get-command-invocation --command-id "$cmd" --instance-id "$id"; exit 1 ;;
  esac
done
exit 1
