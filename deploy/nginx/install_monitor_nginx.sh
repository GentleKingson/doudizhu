#!/usr/bin/env bash
# Install and configure Nginx for the DouDiZhu static training monitor.
#
# Usage:
#   # Preview rendered Nginx config without modifying the host:
#   bash deploy/nginx/install_monitor_nginx.sh --dry-run
#
#   # Full installation on Ubuntu/Debian (listens on 0.0.0.0:8080):
#   bash deploy/nginx/install_monitor_nginx.sh \
#       --port 8080 \
#       --web-root /var/www/doudizhu-monitor
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TEMPLATE_FILE="${SCRIPT_DIR}/doudizhu-monitor.conf.template"

PORT="8080"
WEB_ROOT="/var/www/doudizhu-monitor"
RUNS_DIR="${REPO_ROOT}/runs/drive_stage"
SITE_NAME="doudizhu-monitor"
DRY_RUN="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --web-root) WEB_ROOT="$2"; shift 2 ;;
        --runs-dir) RUNS_DIR="$2"; shift 2 ;;
        --site-name) SITE_NAME="$2"; shift 2 ;;
        --dry-run) DRY_RUN="1"; shift ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

render_config() {
    "${PYTHON_BIN}" -c "
from pathlib import Path
import sys
tpl = Path(sys.argv[1]).read_text(encoding='utf-8')
rendered = (
    tpl.replace('__PORT__', sys.argv[2])
       .replace('__WEB_ROOT__', sys.argv[3])
)
sys.stdout.write(rendered)
" "${TEMPLATE_FILE}" "${PORT}" "${WEB_ROOT}"
}

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "# [Dry-Run] Rendered /etc/nginx/sites-available/${SITE_NAME}:"
    render_config
    exit 0
fi

echo "[1/4] Installing nginx..."
sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nginx

echo "[2/4] Preparing static web root: ${WEB_ROOT}"
sudo mkdir -p "${WEB_ROOT}"
sudo chown -R "$(id -un):www-data" "${WEB_ROOT}"
sudo chmod -R 755 "${WEB_ROOT}"

PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/scripts/build_monitor_site.py" \
    --runs-dir "${RUNS_DIR}" \
    --output-dir "${WEB_ROOT}"

echo "[3/4] Writing Nginx site configuration..."
CONF_AVAIL="/etc/nginx/sites-available/${SITE_NAME}"
CONF_ENABLED="/etc/nginx/sites-enabled/${SITE_NAME}"
render_config | sudo tee "${CONF_AVAIL}" > /dev/null
sudo ln -sf "${CONF_AVAIL}" "${CONF_ENABLED}"
sudo nginx -t
sudo systemctl enable nginx
sudo systemctl reload nginx || sudo systemctl restart nginx

echo "[4/4] Verifying Nginx HTTP response..."
CODE="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/data/index.json")"
if [[ "${CODE}" != "200" ]]; then
    echo "Verification failed: HTTP ${CODE} (expected 200)" >&2
    exit 1
fi

echo ""
echo "=================================================================="
echo "DouDiZhu Monitor is live on http://<SERVER_IP>:${PORT}/"
echo "  Web Root : ${WEB_ROOT}"
echo ""
echo "Pass --monitor-dir ${WEB_ROOT} to scripts/launch_tpu_vrpo.sh during training:"
echo "  bash scripts/launch_tpu_vrpo.sh --monitor-dir ${WEB_ROOT} ..."
echo "=================================================================="
