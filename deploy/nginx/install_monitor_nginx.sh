#!/usr/bin/env bash
# Install and configure Nginx + HTTP Basic Auth for the DouDiZhu static training monitor.
#
# Usage:
#   # Preview rendered Nginx config without modifying the host:
#   bash deploy/nginx/install_monitor_nginx.sh --dry-run
#
#   # Full installation on Ubuntu/Debian (listens on 0.0.0.0:8080 with Basic Auth):
#   bash deploy/nginx/install_monitor_nginx.sh \
#       --port 8080 \
#       --web-root /var/www/doudizhu-monitor \
#       --user monitor
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TEMPLATE_FILE="${SCRIPT_DIR}/doudizhu-monitor.conf.template"

PORT="8080"
WEB_ROOT="/var/www/doudizhu-monitor"
RUNS_DIR="${REPO_ROOT}/runs/drive_stage"
SITE_NAME="doudizhu-monitor"
AUTH_USER="monitor"
AUTH_PASS=""
HTPASSWD_FILE="/etc/nginx/.htpasswd_${SITE_NAME}"
DRY_RUN="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) PORT="$2"; shift 2 ;;
        --web-root) WEB_ROOT="$2"; shift 2 ;;
        --runs-dir) RUNS_DIR="$2"; shift 2 ;;
        --site-name) SITE_NAME="$2"; HTPASSWD_FILE="/etc/nginx/.htpasswd_${SITE_NAME}"; shift 2 ;;
        --user) AUTH_USER="$2"; shift 2 ;;
        --password) AUTH_PASS="$2"; shift 2 ;;
        --htpasswd-file) HTPASSWD_FILE="$2"; shift 2 ;;
        --dry-run) DRY_RUN="1"; shift ;;
        -h|--help)
            sed -n '2,13p' "$0"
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
       .replace('__HTPASSWD_FILE__', sys.argv[4])
)
sys.stdout.write(rendered)
" "${TEMPLATE_FILE}" "${PORT}" "${WEB_ROOT}" "${HTPASSWD_FILE}"
}

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "# [Dry-Run] Rendered /etc/nginx/sites-available/${SITE_NAME}:"
    render_config
    exit 0
fi

echo "[1/5] Installing nginx and apache2-utils..."
sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nginx apache2-utils

echo "[2/5] Preparing static web root: ${WEB_ROOT}"
sudo mkdir -p "${WEB_ROOT}"
sudo chown -R "$(id -un):www-data" "${WEB_ROOT}"
sudo chmod -R 755 "${WEB_ROOT}"

PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${REPO_ROOT}/scripts/build_monitor_site.py" \
    --runs-dir "${RUNS_DIR}" \
    --output-dir "${WEB_ROOT}"

echo "[3/5] Configuring HTTP Basic Auth (${HTPASSWD_FILE})..."
GENERATED_PASS="0"
if [[ -z "${AUTH_PASS}" ]]; then
    AUTH_PASS="$("${PYTHON_BIN}" -c 'import secrets, string; a=string.ascii_letters+string.digits; print("".join(secrets.choice(a) for _ in range(20)))')"
    GENERATED_PASS="1"
fi
sudo htpasswd -b -c "${HTPASSWD_FILE}" "${AUTH_USER}" "${AUTH_PASS}"
sudo chown root:www-data "${HTPASSWD_FILE}"
sudo chmod 640 "${HTPASSWD_FILE}"

echo "[4/5] Writing Nginx site configuration..."
CONF_AVAIL="/etc/nginx/sites-available/${SITE_NAME}"
CONF_ENABLED="/etc/nginx/sites-enabled/${SITE_NAME}"
render_config | sudo tee "${CONF_AVAIL}" > /dev/null
sudo ln -sf "${CONF_AVAIL}" "${CONF_ENABLED}"
sudo nginx -t
sudo systemctl enable nginx
sudo systemctl reload nginx || sudo systemctl restart nginx

echo "[5/5] Verifying Nginx HTTP responses..."
CODE_UNAUTH="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/data/index.json")"
CODE_AUTH="$(curl -s -u "${AUTH_USER}:${AUTH_PASS}" -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/data/index.json")"
if [[ "${CODE_UNAUTH}" != "401" || "${CODE_AUTH}" != "200" ]]; then
    echo "Verification failed: unauth=${CODE_UNAUTH} (expected 401), auth=${CODE_AUTH} (expected 200)" >&2
    exit 1
fi

echo ""
echo "=================================================================="
echo "DouDiZhu Monitor is live on http://<SERVER_IP>:${PORT}/"
echo "  Web Root  : ${WEB_ROOT}"
echo "  Username  : ${AUTH_USER}"
if [[ "${GENERATED_PASS}" == "1" ]]; then
    echo "  Password  : ${AUTH_PASS}  (save this now; not stored in Git)"
fi
echo ""
echo "Pass --monitor-dir ${WEB_ROOT} to scripts/launch_tpu_vrpo.sh during training:"
echo "  bash scripts/launch_tpu_vrpo.sh --monitor-dir ${WEB_ROOT} ..."
echo "=================================================================="
