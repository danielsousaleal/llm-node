#!/usr/bin/env bash
# =============================================================================
# llm-node.sh  —  Ubuntu 24.04+ / Debian 12+ (x86_64, ARM64)  |  Cloud TPU VM (Ubuntu 22.04)
#
#  1ª execução : apt update/upgrade, Node.js LTS, Tailscale (login com auth key),
#                teste da GPU e, SE você quiser, sobe um modelo do Hugging Face.
#  Execuções seguintes : detecta que o base já foi feito e vai direto pro modelo
#                (use --base para refazer apt/node/tailscale).
#
#  Modelo:
#    repo safetensors + GPU NVIDIA  -> vLLM
#    repo GGUF (qualquer máquina)   -> llama.cpp (CUDA NVIDIA, Vulkan AMD/Intel, ou CPU)
#  Na frente fica o gateway LiteLLM com API key, expondo:
#    API OpenAI    : http://HOST:4000/v1/chat/completions
#    API Anthropic : http://HOST:4000/v1/messages   (é isso que o Claude Code usa)
#  Contexto máximo é detectado sozinho (reduz automaticamente se não couber na memória).
#
#  Uso:
#    curl -fsSL https://raw.githubusercontent.com/USER/REPO/main/llm-node.sh | sudo bash
#    curl -fsSL .../llm-node.sh | sudo TS_AUTHKEY=tskey-auth-xxx bash
#    curl -fsSL .../llm-node.sh | sudo bash -s -- --model Qwen/Qwen3-8B
#    sudo bash llm-node.sh [--base] [--model ORG/REPO[:QUANT]] [--gateway] [--info] [--stop] [--help]
#      --gateway : reinstala/reconfigura só o LiteLLM (+ Postgres), sem mexer no modelo
#
#  Google Colab / container sem systemd (nunca pede reboot nem instala driver):
#    via SSH (tem TTY, então ele pergunta key/modelo normalmente; use tmux p/ sobreviver a queda):
#      tmux new -s llm 'curl -fsSL https://raw.githubusercontent.com/USER/REPO/main/llm-node.sh | bash'
#    via célula (sem TTY, tudo por variável):
#      %env TS_AUTHKEY=tskey-auth-xxx
#      %env HF_MODEL=unsloth/Qwen3-8B-GGUF:Q4_K_M    (opcional; sem ele só faz o base)
#      !curl -fsSL https://raw.githubusercontent.com/USER/REPO/main/llm-node.sh | bash
#
#  Variáveis opcionais:
#    UPGRADE=1 (força apt full-upgrade em container; em host normal já é padrão)
#    TPU_BACKEND=vllm-tpu|vllm-torchtpu (Cloud TPU; padrão vllm-tpu)
#    TS_AUTHKEY  TS_HOSTNAME  HF_MODEL  HF_TOKEN  ENGINE=auto|vllm|llamacpp
#    MAX_CTX (força contexto)  TOOL_PARSER  REASONING_PARSER (vLLM)  NGL (llama.cpp)
#    GATEWAY_PORT=4000  BIND_ADDR=0.0.0.0  BACKEND_PORT=18080  GPU_MEM_UTIL=0.90
#    ASSUME_YES=1 (responde "sim" pra tudo)
#    LLAMA_INSTALL=auto|prebuilt|source  LLAMA_REINSTALL=1  LLAMA_UPDATE_SOURCE=1
#    LLAMA_CUDA_VERSION=12.8 (força versão do pacote; ainda valida GPU)
#    LLAMA_TRY_NEWER_CUDA=1 (permite runtime mais novo que o reportado pelo driver)
#    LLAMA_CUDA_ARCH=80-real  LLAMA_BUILD_JOBS=4  LLAMA_RESUME_BUILD=1
#    LLAMA_CUDA_FA_QUANTS=f16-f16 (build; combinações K-V separadas por ;)
#    LLAMA_FA=auto|on|off  LLAMA_CACHE_K=f16  LLAMA_CACHE_V=f16
#    LLAMA_BATCH=4096  LLAMA_UBATCH=1024  LLAMA_PARALLEL=1
#    LLAMA_MTP=1  LLAMA_MTP_DRAFT=3  LLAMA_ALLOW_CPU_FALLBACK=1
# =============================================================================
set -Eeuo pipefail

SCRIPT_VERSION="1.7.0"

GATEWAY_PORT="${GATEWAY_PORT:-}"
BIND_ADDR="${BIND_ADDR:-0.0.0.0}"
BACKEND_PORT="${BACKEND_PORT:-18080}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
ENGINE="${ENGINE:-auto}"
MAX_CTX="${MAX_CTX:-}"
TOOL_PARSER="${TOOL_PARSER:-}"
REASONING_PARSER="${REASONING_PARSER:-}"
NGL="${NGL:-999}"
ASSUME_YES="${ASSUME_YES:-0}"

STATE_DIR=/etc/llm-node
STATE_FILE=$STATE_DIR/state.env
HF_ENV=$STATE_DIR/hf.env
GW_ENV=$STATE_DIR/gateway.env
GW_CONF=$STATE_DIR/litellm.yaml
CONNECT_FILE=$STATE_DIR/connect.txt
APP_DIR=/opt/llm-node
MODELS_DIR=$APP_DIR/models
HF_HOME_DIR=$APP_DIR/hf
VLLM_VENV=$APP_DIR/vllm-venv
HF_VENV=$APP_DIR/hf-venv
GW_VENV=$APP_DIR/gateway-venv
LLAMA_DIR=$APP_DIR/llama.cpp
LAUNCHER=$APP_DIR/run-backend.sh
LOG_DIR=/var/log/llm-node
BACKEND_LOG=$LOG_DIR/backend.log
GATEWAY_LOG=$LOG_DIR/gateway.log

GW_LAUNCHER=$APP_DIR/run-gateway.sh
PID_DIR=/run/llm-node
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a NEEDRESTART_SUSPEND=1

# Colab/containers não têm systemd como PID 1: aí os serviços rodam via setsid/nohup.
HAS_SYSTEMD=0; [[ -d /run/systemd/system ]] && HAS_SYSTEMD=1
IN_COLAB=0; [[ -n ${COLAB_RELEASE_TAG:-} || -d /content ]] && IN_COLAB=1
UPGRADE="${UPGRADE:-$HAS_SYSTEMD}"

# ----------------------------------------------------------------------------- saída
if [[ -t 1 ]]; then C_G=$'\e[32m'; C_Y=$'\e[33m'; C_R=$'\e[31m'; C_B=$'\e[1;36m'; C_0=$'\e[0m'
else C_G=; C_Y=; C_R=; C_B=; C_0=; fi
log()  { printf '%s[+]%s %s\n' "$C_G" "$C_0" "$*"; }
warn() { printf '%s[!]%s %s\n' "$C_Y" "$C_0" "$*" >&2; }
die()  { printf '%s[x]%s %s\n' "$C_R" "$C_0" "$*" >&2; exit 1; }
step() { printf '\n%s==> %s%s\n' "$C_B" "$*" "$C_0"; }
trap 'printf "%s[x]%s falhou na linha %s: %s\n" "$C_R" "$C_0" "$LINENO" "$BASH_COMMAND" >&2' ERR
RUN_LOG=/var/log/llm-node/run.log
on_exit() {
  local rc=$?
  (( rc == 0 )) && return 0
  printf '\n%s[x]%s Saiu com código %s. Log completo: %s\n' "$C_R" "$C_0" "$rc" "$RUN_LOG" >&2
  if (( HAS_TTY )) && [[ -n ${TMUX:-}${STY:-} ]]; then
    printf 'Enter para fechar (senão o tmux some com a mensagem)... ' >/dev/tty
    read -r _ <&3 || true
  fi
}

# ----------------------------------------------------------------------------- entrada (funciona com curl | bash)
HAS_TTY=0
if [[ -r /dev/tty ]] && ( : </dev/tty ) 2>/dev/null; then exec 3</dev/tty; HAS_TTY=1; fi

ask() {            # ask "pergunta" [padrão]
  local prompt=$1 def=${2-} ans=
  if (( HAS_TTY )); then printf '%s' "$prompt" >/dev/tty; IFS= read -r ans <&3 || ans=; fi
  printf '%s' "${ans:-$def}"
}
ask_secret() {     # não ecoa
  local prompt=$1 ans=
  if (( HAS_TTY )); then printf '%s' "$prompt" >/dev/tty; IFS= read -rs ans <&3 || ans=; printf '\n' >/dev/tty; fi
  printf '%s' "$ans"
}
confirm() {        # confirm "pergunta" [s|n]
  local def=${2:-n} hint a
  [[ $ASSUME_YES == 1 ]] && return 0
  [[ $def == s ]] && hint="S/n" || hint="s/N"
  a=$(ask "$1 [$hint] " "$def")
  [[ $a =~ ^[sSyY] ]]
}

# ----------------------------------------------------------------------------- estado
state_get() { [[ -f $STATE_FILE ]] && grep -E "^$1=" "$STATE_FILE" | tail -n1 | cut -d= -f2- || true; }
state_set() {
  mkdir -p "$STATE_DIR"; touch "$STATE_FILE"; chmod 600 "$STATE_FILE"
  sed -i "/^$1=/d" "$STATE_FILE"; printf '%s=%s\n' "$1" "$2" >>"$STATE_FILE"
}

# ----------------------------------------------------------------------------- utilidades
human_mb() { awk -v m="$1" 'BEGIN{ if (m>=1024) printf "%.1f GB", m/1024; else printf "%d MB", m }'; }
check_disk() {     # check_disk MB_necessários caminho
  local need=$1 path=$2 free
  mkdir -p "$path"
  free=$(df -Pm "$path" | awk 'NR==2{print $4}')
  (( free > need + 2048 )) || die "Espaço insuficiente em $path: livre $(human_mb "$free"), precisa ~$(human_mb $((need + 2048)))."
}
install_uv() {
  command -v uv >/dev/null 2>&1 && return 0
  log "Instalando uv"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL=/usr/local/bin sh
}
TS_SOCKET="${TS_SOCKET:-}"
ts() { if [[ -n $TS_SOCKET ]]; then tailscale --socket="$TS_SOCKET" "$@"; else tailscale "$@"; fi; }
ts_reachable() { command -v tailscale >/dev/null 2>&1 && ts status --json >/dev/null 2>&1; }
ts_state()   { ts status --json 2>/dev/null | jq -r '.BackendState // "?"' 2>/dev/null || echo "?"; }
ts_running() { command -v tailscale >/dev/null 2>&1 && [[ $(ts_state) == Running ]]; }
ts_ip()  { ts_running && ts ip -4 2>/dev/null | head -n1 || true; }
ts_dns() { ts_running && ts status --json 2>/dev/null | jq -r '.Self.DNSName // empty' | sed 's/\.$//' || true; }
detect_ts_socket() {     # tailscaled já rodando com --socket fora do padrão (ex.: túnel SSH do Colab)
  [[ -n $TS_SOCKET ]] && return 0
  local line re='-{1,2}socket[= ]([^ ]+)'
  line=$(pgrep -a tailscaled 2>/dev/null | head -n1 || true)
  [[ $line =~ $re ]] && TS_SOCKET=${BASH_REMATCH[1]}
  [[ -z $TS_SOCKET ]] && TS_SOCKET=$(state_get TS_SOCKET)
  return 0
}

usage() { sed -n '2,36p' "$0" 2>/dev/null | sed 's/^# \{0,1\}//' || echo "veja o cabeçalho do script"; }

# ----------------------------------------------------------------------------- pré-checagens
require_root() {
  [[ $EUID -eq 0 ]] || die "Rode como root:  curl -fsSL <url-raw> | sudo bash   ou   sudo bash llm-node.sh"
}
ARCH=x64
check_os() {
  [[ -f /etc/os-release ]] || die "Sem /etc/os-release."
  # shellcheck disable=SC1091
  . /etc/os-release
  local id=${ID:-?} ver=${VERSION_ID:-} like=" ${ID_LIKE:-} " min
  case $id in
    ubuntu) if (( HAS_SYSTEMD )) && ! detect_tpu; then min=24.04; else min=22.04; fi ;;
    debian) min=12 ;;
    *)
      if [[ $like == *" ubuntu "* || $like == *" debian "* ]]; then
        warn "Distro derivada ($id, base:${ID_LIKE}). Seguindo como Debian/Ubuntu, sem garantia."; min=0
      else
        die "Feito para Ubuntu/Debian (detectado: $id)."
      fi ;;
  esac
  if [[ -z $ver ]]; then
    warn "Sem VERSION_ID (Debian testing/sid?). Seguindo sem checar versão."
  elif [[ $min != 0 ]]; then
    dpkg --compare-versions "$ver" ge "$min" || die "Precisa $id $min+ (detectado: $ver)."
  fi
  case $(uname -m) in
    x86_64|amd64)  ARCH=x64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    *) die "Arquitetura $(uname -m) não suportada (só x86_64 e ARM64)." ;;
  esac
  log "Sistema: ${PRETTY_NAME:-$id $ver}  |  arch: $ARCH"
  if (( ! HAS_SYSTEMD )); then
    log "Modo container (sem systemd$( (( IN_COLAB )) && echo ', Colab')): serviços em background (setsid, sobrevivem ao fim do SSH), Tailscale userspace."
    [[ -n ${SSH_CONNECTION:-} && -z ${TMUX:-}${STY:-} ]] && warn "Rodando direto no SSH: se a conexão cair no meio da instalação, o script morre. Prefira rodar dentro do tmux."
  fi
  return 0
}

# =============================================================================
# BASE
# =============================================================================
apt_base() {
  apt-get update
  if [[ $UPGRADE == 1 ]]; then
    apt-get -y -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold full-upgrade
  else
    log "Container: full-upgrade pulado (não mexer no CUDA/Python da imagem). UPGRADE=1 para forçar."
  fi
  apt-get install -y curl ca-certificates gnupg jq git pciutils unzip tar openssl \
    python3 python3-venv build-essential libgomp1 lsb-release
  apt-get -y autoremove
}

install_node() {
  curl -fsSL https://deb.nodesource.com/setup_lts.x -o /tmp/nodesource_setup.sh
  bash /tmp/nodesource_setup.sh
  apt-get install -y nodejs
  log "node $(node -v)  |  npm $(npm -v)"
}

ts_start_daemon() {
  if (( HAS_SYSTEMD )); then systemctl enable --now tailscaled; sleep 2; return 0; fi
  detect_ts_socket
  if ts_reachable; then
    log "tailscaled já rodando${TS_SOCKET:+ (socket $TS_SOCKET)} — estado: $(ts_state)"
    return 0
  fi
  local sock=/var/run/tailscale/tailscaled.sock state=/var/lib/tailscale port=41641
  if pgrep -x tailscaled >/dev/null 2>&1; then
    # existe outro tailscaled (que eu não consigo controlar): sobe um separado sem conflitar
    warn "Há um tailscaled rodando cujo socket não encontrei; subindo uma instância separada."
    sock=/var/run/llm-node-ts/tailscaled.sock; state=/var/lib/llm-node-ts; port=0
  fi
  mkdir -p "$state" "$(dirname "$sock")" "$LOG_DIR"
  # sem /dev/net/tun: netstack userspace; conexões que chegam pela tailnet vão pro localhost
  setsid nohup tailscaled --tun=userspace-networking --port="$port" \
    --state="$state/tailscaled.state" --socket="$sock" \
    >>"$LOG_DIR/tailscaled.log" 2>&1 </dev/null &
  TS_SOCKET=$sock
  local i; for i in {1..30}; do ts_reachable && break; sleep 1; done
  ts_reachable || { tail -n 20 "$LOG_DIR/tailscaled.log" >&2; die "tailscaled não respondeu (log: $LOG_DIR/tailscaled.log)."; }
  state_set TS_SOCKET "$TS_SOCKET"
  log "tailscaled userspace no ar (socket $TS_SOCKET)"
}

install_tailscale() {
  if ! command -v tailscale >/dev/null 2>&1; then
    curl -fsSL https://tailscale.com/install.sh | sh || warn "install.sh retornou erro; conferindo binários..."
    command -v tailscale >/dev/null 2>&1 && command -v tailscaled >/dev/null 2>&1 \
      || die "Tailscale não instalou (sem binário tailscale/tailscaled)."
  fi
  ts_start_daemon
  if ts_running; then
    log "Tailscale já conectado: $(ts_dns) ($(ts_ip))"
    return 0
  fi
  local key=${TS_AUTHKEY:-} try out i
  for try in 1 2 3; do
    [[ -z $key ]] && key=$(ask_secret "Tailscale auth key (tskey-auth-...), Enter para pular: ")
    key=$(tr -d '[:space:]' <<<"$key")
    if [[ -z $key ]]; then
      warn "Sem auth key: login do Tailscale pulado. Depois rode: tailscale${TS_SOCKET:+ --socket=$TS_SOCKET} up --authkey=..."
      return 0
    fi
    if [[ $key != tskey-* ]]; then
      warn "Isso não parece uma auth key (precisa começar com 'tskey-'). Tente de novo."
      key=; continue
    fi
    local -a args=(--authkey="$key" --reset)
    [[ -n ${TS_HOSTNAME:-} ]] && args+=(--hostname="$TS_HOSTNAME")
    (( HAS_SYSTEMD )) || args+=(--accept-dns=false)
    log "tailscale up (tentativa $try/3)..."
    if out=$(timeout 90 tailscale ${TS_SOCKET:+--socket="$TS_SOCKET"} up "${args[@]}" 2>&1); then
      for i in {1..15}; do ts_running && break; sleep 1; done
    fi
    if ts_running; then
      log "Conectado na tailnet: $(ts_dns) ($(ts_ip))"
      return 0
    fi
    warn "tailscale up falhou. Saída do tailscale:"
    printf '%s\n' "${out:-<vazia / timeout de 90s>}" | sed 's/^/      /' >&2
    warn "Estado do daemon: $(ts_state). Log do daemon: $LOG_DIR/tailscaled.log"
    key=; TS_AUTHKEY=
  done
  warn "Seguindo SEM Tailscale (o resto continua). Corrija a key e rode o script com --base."
  return 0
}

# ----------------------------------------------------------------------------- GPU
GPU_VENDOR=none; GPU_OK=0; GPU_COUNT=0; GPU_VRAM_MB=0; VULKAN_OK=0

TPU_TYPE=""; TPU_CHIPS=0; TPU_HBM_MB=0; TPU_OK=0
detect_tpu() {         # Cloud TPU VM: metadata do GCE informa accelerator-type (ex.: v5litepod-4)
  TPU_TYPE=""; TPU_CHIPS=0; TPU_HBM_MB=0
  local t n=0
  t=$(curl -fsS -m 2 -H 'Metadata-Flavor: Google' \
      http://metadata.google.internal/computeMetadata/v1/instance/attributes/accelerator-type 2>/dev/null || true)
  [[ $t =~ ^v[0-9] ]] || return 1
  TPU_TYPE=$t
  [[ $t =~ -([0-9]+)$ ]] && n=${BASH_REMATCH[1]}
  case $t in            # número do tipo = chips (v5e/v6e/v7x) ou TensorCores (v2..v5p, 2 por chip)
    v5litepod*|v5e*|v6e*|v7*) TPU_CHIPS=$n ;;
    *)                        TPU_CHIPS=$(( n / 2 )) ;;
  esac
  case $t in            # HBM por chip
    v5litepod*|v5e*) TPU_HBM_MB=16384 ;;
    v6e*|v4*)        TPU_HBM_MB=32768 ;;
    v5p*)            TPU_HBM_MB=97280 ;;
    v7*)             TPU_HBM_MB=196608 ;;
  esac
  if (( TPU_CHIPS > 8 )); then warn "Slice $t é multi-host; este script usa só os chips deste host."; TPU_CHIPS=8; fi
  return 0
}

ensure_nvidia_driver() {   # só verifica: nunca instala driver nem pede reboot
  nvidia-smi >/dev/null 2>&1 && return 0
  warn "GPU NVIDIA visível, mas nvidia-smi falhou (sem driver no host/imagem). Seguindo sem CUDA."
  return 1
}

test_gpu() {
  GPU_VENDOR=none; GPU_OK=0; GPU_COUNT=0; GPU_VRAM_MB=0; VULKAN_OK=0; TPU_OK=0
  if detect_tpu; then
    GPU_VENDOR=tpu; TPU_OK=1; GPU_COUNT=$TPU_CHIPS
    GPU_VRAM_MB=$(( TPU_CHIPS * TPU_HBM_MB ))
    log "Cloud TPU detectada: $TPU_TYPE  |  $TPU_CHIPS chip(s)  |  HBM total: $( (( GPU_VRAM_MB )) && human_mb "$GPU_VRAM_MB" || echo '?')"
    ls -d /dev/accel* /dev/vfio/[0-9]* 2>/dev/null | sed 's/^/    dispositivo: /' || true
    return 0
  fi
  local pci
  pci=$(lspci 2>/dev/null | grep -Ei 'vga|3d controller|display controller' || true)
  if   nvidia-smi -L >/dev/null 2>&1 || grep -qi nvidia <<<"$pci"; then GPU_VENDOR=nvidia
  elif grep -Eqi 'amd/ati|advanced micro' <<<"$pci"; then GPU_VENDOR=amd
  elif grep -qi intel <<<"$pci"; then GPU_VENDOR=intel
  fi
  [[ -n $pci ]] && sed 's/^/    /' <<<"$pci"
  log "Fabricante detectado: $GPU_VENDOR"

  case $GPU_VENDOR in
    nvidia)
      if ensure_nvidia_driver; then
        GPU_OK=1
        nvidia-smi --query-gpu=index,name,memory.total,driver_version,temperature.gpu --format=csv,noheader | sed 's/^/    GPU /'
        GPU_COUNT=$(nvidia-smi -L | wc -l)
        GPU_VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
      fi ;;
    amd)
      local f
      for f in /sys/class/drm/card*/device/mem_info_vram_total; do
        [[ -r $f ]] && GPU_VRAM_MB=$(( GPU_VRAM_MB + $(cat "$f") / 1048576 ))
      done
      GPU_COUNT=1 ;;
    intel) GPU_COUNT=1 ;;
  esac

  if [[ $GPU_VENDOR != none ]]; then
    apt-get install -y -qq mesa-vulkan-drivers vulkan-tools libvulkan1 >/dev/null 2>&1 || warn "Falha ao instalar pacotes Vulkan."
    local vk
    vk=$(vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|deviceType' || true)
    if grep -Eq 'PHYSICAL_DEVICE_TYPE_(DISCRETE|INTEGRATED)_GPU' <<<"$vk"; then
      VULKAN_OK=1
      grep deviceName <<<"$vk" | sed 's/^ */    Vulkan: /'
    else
      warn "Vulkan não enxerga a GPU (só CPU/llvmpipe)."
    fi
  fi
  (( GPU_VRAM_MB > 0 )) && log "VRAM total: $(human_mb "$GPU_VRAM_MB")  |  CUDA ok: $GPU_OK  |  Vulkan ok: $VULKAN_OK"
  [[ $GPU_VENDOR == none ]] && log "Sem GPU dedicada: modelos GGUF rodam na CPU (RAM: $(free -m | awk '/Mem:/{print $2}') MB)."
  return 0
}

base_phase() {
  step "1/4  Atualizando pacotes";  apt_base
  step "2/4  Node.js LTS";          install_node
  step "3/4  Tailscale";            install_tailscale
  step "4/4  GPU";                  test_gpu
  state_set BASE_DONE 1
  state_set BASE_DATE "$(date -Is)"
  return 0
}

# =============================================================================
# MODELO
# =============================================================================
load_hf_token() {
  if [[ -z ${HF_TOKEN:-} && -f $HF_ENV ]]; then
    HF_TOKEN=$(grep -E '^HF_TOKEN=' "$HF_ENV" | cut -d= -f2- || true)
  fi
}
save_hf_token() {
  mkdir -p "$STATE_DIR"
  printf 'HF_TOKEN=%s\n' "$HF_TOKEN" >"$HF_ENV"; chmod 600 "$HF_ENV"
}
hf_auth_args() { [[ -n ${HF_TOKEN:-} ]] && printf '%s\n' -H "Authorization: Bearer $HF_TOKEN"; return 0; }

hf_api() {         # hf_api repo arquivo_saida -> imprime http code
  local -a h; mapfile -t h < <(hf_auth_args)
  curl -sS -o "$2" -w '%{http_code}' "${h[@]}" "https://huggingface.co/api/models/$1?blobs=true" || echo 000
}
meta_size_mb() {   # meta regex -> MB
  jq -r --arg re "$2" '[.siblings[] | select(.rfilename|test($re)) | (.lfs.size // .size // 0)] | add // 0 | ./1048576 | floor' "$1"
}
meta_file_size() { jq -r --arg f "$2" '.siblings[] | select(.rfilename==$f) | (.lfs.size // .size // 0)' "$1"; }

ensure_hf_cli() {      # hf CLI (huggingface_hub + hf_xet) em venv próprio
  if [[ -x $HF_VENV/bin/hf ]]; then return 0; fi
  install_uv
  log "Instalando CLI do Hugging Face (hf + hf_xet)"
  uv venv --python 3.12 "$HF_VENV" >/dev/null
  uv pip install --python "$HF_VENV/bin/python" -U 'huggingface_hub[hf_xet]' >/dev/null
  [[ -x $HF_VENV/bin/hf ]] || { warn "CLI 'hf' não instalou; vou usar curl."; return 1; }
  log "$("$HF_VENV/bin/hf" version 2>/dev/null | head -n1 || echo 'hf instalado')"
}
hf_cli() {             # roda o hf com cache/token/turbo do xet
  local -a e=(HF_HOME="$HF_HOME_DIR" HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1)
  [[ -n ${HF_TOKEN:-} ]] && e+=(HF_TOKEN="$HF_TOKEN")
  env "${e[@]}" "$HF_VENV/bin/hf" "$@"
}

download_hf_file() {   # fallback: curl com resume — repo arquivo destino tamanho_esperado
  local repo=$1 f=$2 dest=$3 exp=${4:-0}
  if [[ -f $dest ]] && (( exp > 0 )) && [[ $(stat -c %s "$dest") == "$exp" ]]; then
    log "Já baixado: $f"; return 0
  fi
  mkdir -p "$(dirname "$dest")"
  local -a h; mapfile -t h < <(hf_auth_args)
  log "Baixando $f"
  curl -fL --retry 5 --retry-delay 5 -C - --progress-bar "${h[@]}" -o "$dest.part" \
    "https://huggingface.co/$repo/resolve/main/$f"
  mv -f "$dest.part" "$dest"
}

guess_tool_parser() {  # heurística por nome; sobrescreva com TOOL_PARSER=...
  local m=${1,,}
  case $m in
    *qwen3-coder*|*qwen3coder*)                       echo qwen3_coder ;;
    *qwen*|*qwq*)                                     echo hermes ;;
    *llama-4*|*llama4*)                               echo llama4_pythonic ;;
    *llama*)                                          echo llama3_json ;;
    *mistral*|*devstral*|*magistral*|*ministral*)     echo mistral ;;
    *deepseek-v3.1*)                                  echo deepseek_v31 ;;
    *deepseek*)                                       echo deepseek_v3 ;;
    *kimi-k2*)                                        echo kimi_k2 ;;
    *glm-4.5*|*glm-4.6*)                              echo glm45 ;;
    *gpt-oss*)                                        echo openai ;;
    *)                                                echo hermes ;;
  esac
}
guess_reasoning_parser() {
  local m=${1,,}
  case $m in
    *qwen3-coder*|*instruct-2507*|*qwen3*instruct*)   echo "" ;;
    *qwen3*|*qwq*)                                    echo qwen3 ;;
    *deepseek-r1*)                                    echo deepseek_r1 ;;
    *)                                                echo "" ;;
  esac
}

write_launcher() {     # write_launcher "linha extra de env" cmd args...
  local extra=$1; shift
  {
    echo '#!/usr/bin/env bash'
    echo '# gerado por llm-node.sh — não editar à mão'
    printf 'export HF_HOME=%q\n' "$HF_HOME_DIR"
    printf '[ -f %q ] && { set -a; . %q; set +a; }\n' "$HF_ENV" "$HF_ENV"
    [[ -n $extra ]] && echo "$extra"
    printf 'exec'; printf ' %q' "$@"; echo
  } >"$LAUNCHER"
  chmod 755 "$LAUNCHER"
}

# ---- serviços: systemd quando existe, senão setsid/nohup com pidfile ----
svc_launcher() { [[ $1 == llm-backend ]] && echo "$LAUNCHER" || echo "$GW_LAUNCHER"; }
svc_log()      { [[ $1 == llm-backend ]] && echo "$BACKEND_LOG" || echo "$GATEWAY_LOG"; }
svc_stop() {
  local u=$1 pid i
  if (( HAS_SYSTEMD )); then systemctl stop "$u.service" >/dev/null 2>&1 || true; return 0; fi
  pid=$(cat "$PID_DIR/$u.pid" 2>/dev/null || true)
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for i in {1..20}; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_DIR/$u.pid"
}
svc_start() {          # (re)inicia
  local u=$1
  if (( HAS_SYSTEMD )); then
    systemctl enable "$u.service" >/dev/null 2>&1; systemctl restart "$u.service"; return 0
  fi
  svc_stop "$u"; mkdir -p "$PID_DIR"
  # shellcheck disable=SC2016
  setsid nohup bash -c '"$1"; echo "[llm-node] exit=$?"' _ "$(svc_launcher "$u")" >>"$(svc_log "$u")" 2>&1 </dev/null &
  echo $! >"$PID_DIR/$u.pid"
}
svc_alive() {
  local u=$1 pid
  if (( HAS_SYSTEMD )); then systemctl is-active --quiet "$u.service"; return; fi
  pid=$(cat "$PID_DIR/$u.pid" 2>/dev/null || true)
  [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null
}
svc_restarts()   { if (( HAS_SYSTEMD )); then systemctl show -p NRestarts --value "$1.service"; else echo 0; fi; }
svc_killed_oom() {
  if (( HAS_SYSTEMD )); then [[ $(systemctl show -p ExecMainStatus --value "$1.service") == 9 ]]; return; fi
  grep -q '\[llm-node\] exit=137' "$(svc_log "$1")" 2>/dev/null
}
svc_disable() {
  if (( HAS_SYSTEMD )); then systemctl disable --now "$1.service" >/dev/null 2>&1 || true; else svc_stop "$1"; fi
}

write_units() {
  mkdir -p "$LOG_DIR"
  (( HAS_SYSTEMD )) || return 0
  cat >/etc/systemd/system/llm-backend.service <<EOF
[Unit]
Description=LLM backend (vLLM / llama.cpp) - llm-node
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
EnvironmentFile=-$HF_ENV
ExecStart=$LAUNCHER
Restart=on-failure
RestartSec=15
LimitNOFILE=65535
StandardOutput=append:$BACKEND_LOG
StandardError=append:$BACKEND_LOG

[Install]
WantedBy=multi-user.target
EOF
  cat >/etc/systemd/system/llm-gateway.service <<EOF
[Unit]
Description=LLM gateway (LiteLLM: API OpenAI + Anthropic) - llm-node
After=network-online.target llm-backend.service tailscaled.service
Wants=network-online.target llm-backend.service

[Service]
Type=simple
ExecStart=$GW_LAUNCHER
Restart=always
RestartSec=5
StandardOutput=append:$GATEWAY_LOG
StandardError=append:$GATEWAY_LOG

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
}

wait_up() {            # wait_up url timeout_s unit log [header]
  local url=$1 to=$2 unit=$3 lg=$4 hdr=${5:-} t=0 r0
  local -a h=(); [[ -n $hdr ]] && h=(-H "$hdr")
  r0=$(svc_restarts "$unit")
  while (( t < to )); do
    curl -fsS -m 5 "${h[@]}" "$url" >/dev/null 2>&1 && return 0
    if [[ $(svc_restarts "$unit") != "$r0" ]] || ! svc_alive "$unit"; then
      return 1
    fi
    sleep 5; t=$(( t + 5 ))
    (( t % 30 == 0 )) && printf '    ... %4ss | %s\n' "$t" "$(tail -n1 "$lg" 2>/dev/null | tr -d '\r' | cut -c1-110)"
  done
  return 2
}

stop_model() {
  svc_disable llm-gateway
  svc_disable llm-backend
  state_set MODEL_ACTIVE 0
  log "Modelo e gateway parados."
}

# ----------------------------------------------------------------------------- vLLM
deploy_vllm() {        # repo meta alias  -> define CTX
  local repo=$1 meta=$2 alias=$3
  (( GPU_OK || TPU_OK )) || die "vLLM precisa de GPU NVIDIA (driver ok) ou Cloud TPU."
  local accel=cuda; (( TPU_OK )) && accel=tpu

  local size_mb; size_mb=$(meta_size_mb "$meta" '\.safetensors$')
  log "Pesos safetensors: $(human_mb "$size_mb")  |  memória do acelerador: $(human_mb "$GPU_VRAM_MB")"
  if (( GPU_VRAM_MB > 0 && size_mb * 100 > GPU_VRAM_MB * 90 )); then
    warn "Os pesos ($(human_mb "$size_mb")) não cabem em ~90% da VRAM. Use uma versão quantizada (AWQ/GPTQ/FP8) ou um repo GGUF."
    confirm "Tentar mesmo assim?" n || return 1
  fi
  check_disk $(( size_mb + 12000 )) "$APP_DIR"

  install_uv
  if [[ -x $VLLM_VENV/bin/vllm && $(cat "$VLLM_VENV/.accel" 2>/dev/null) != "$accel" ]]; then
    rm -rf "$VLLM_VENV"     # venv feito para outro acelerador
  fi
  if [[ ! -x $VLLM_VENV/bin/vllm ]]; then
    step "Instalando vLLM para $accel (demora alguns minutos)"
    uv venv --python 3.12 "$VLLM_VENV"
    if [[ $accel == tpu ]]; then
      # vllm-tpu = plugin tpu-inference; vllm-torchtpu = backend PyTorch (alternativa)
      local pkg=${TPU_BACKEND:-vllm-tpu}
      uv pip install --python "$VLLM_VENV/bin/python" "$pkg" \
        || { warn "$pkg não instalou; tentando vllm-torchtpu."; uv pip install --python "$VLLM_VENV/bin/python" vllm-torchtpu; } \
        || { rm -rf "$VLLM_VENV"; die "vLLM para TPU não instalou (vllm-tpu e vllm-torchtpu)."; }
    else
      uv pip install --python "$VLLM_VENV/bin/python" vllm --torch-backend=auto \
        || { rm -rf "$VLLM_VENV"; die "vLLM não instalou em $ARCH. Use um repo GGUF (ou ENGINE=llamacpp)."; }
    fi
    echo "$accel" >"$VLLM_VENV/.accel"
  fi
  log "vLLM $("$VLLM_VENV/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo '?')"

  if [[ $accel == tpu ]]; then
    step "Teste da TPU"
    "$VLLM_VENV/bin/python" - <<'PY' || warn "Teste da TPU falhou (veja acima); o vLLM vai tentar mesmo assim."
from vllm.platforms import current_platform
print(f"    vllm platform: {type(current_platform).__name__}")
try:
    import time, jax, jax.numpy as jnp
    print(f"    jax devices: {jax.devices()}")
    a = jnp.ones((4096, 4096), dtype=jnp.bfloat16); (a @ a).block_until_ready()
    t = time.time()
    for _ in range(20): b = a @ a
    b.block_until_ready(); dt = time.time() - t
    print(f"    matmul bf16 4096x4096 (1 chip): {20*2*4096**3/dt/1e12:.1f} TFLOPS")
except ImportError:
    print("    (jax ausente neste backend; pulando matmul)")
PY
  else
  step "Teste de compute na GPU (PyTorch)"
  "$VLLM_VENV/bin/python" - <<'PY' || die "PyTorch não conseguiu usar a GPU."
import time, torch
assert torch.cuda.is_available(), "torch.cuda.is_available() == False"
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"    cuda:{i} {p.name}  {p.total_memory/2**30:.1f} GiB  sm_{p.major}{p.minor}")
n = 4096
a = torch.randn(n, n, device="cuda", dtype=torch.float16)
for _ in range(3): a @ a
torch.cuda.synchronize(); t = time.time()
for _ in range(20): a @ a
torch.cuda.synchronize(); dt = time.time() - t
print(f"    matmul fp16 {n}x{n}: {20*2*n**3/dt/1e12:.1f} TFLOPS")
PY
  fi

  step "Baixando $repo com hf download"
  ensure_hf_cli || die "vLLM precisa do CLI hf para baixar os pesos."
  local -a inc=() pat
  for pat in "*.json" "*.safetensors" "*.model" "*.txt" "*.jinja" "*.tiktoken" "*.py" "tokenizer*"; do inc+=(--include "$pat"); done
  hf_cli download "$repo" "${inc[@]}" --max-workers 16 >/dev/null || die "hf download falhou (token/termos do modelo?)."
  log "Pesos no cache: $HF_HOME_DIR"

  local tp=1
  case $GPU_COUNT in 2|4|8) tp=$GPU_COUNT ;; esac
  local tparser=${TOOL_PARSER:-$(guess_tool_parser "$repo")}
  local rparser=${REASONING_PARSER:-$(guess_reasoning_parser "$repo")}
  log "tensor-parallel=$tp  tool-parser=$tparser  reasoning-parser=${rparser:-nenhum} (heurística por nome)"

  local ctx=$MAX_CTX attempt est
  for attempt in 1 2 3 4 5; do
    local -a cmd=("$VLLM_VENV/bin/vllm" serve "$repo"
      --served-model-name "$alias" --host 127.0.0.1 --port "$BACKEND_PORT"
      --gpu-memory-utilization "$GPU_MEM_UTIL" --tensor-parallel-size "$tp"
      --enable-auto-tool-choice --tool-call-parser "$tparser")
    [[ -n $rparser ]] && cmd+=(--reasoning-parser "$rparser")
    [[ -n $ctx ]] && cmd+=(--max-model-len "$ctx")
    write_launcher "" "${cmd[@]}"
    : >"$BACKEND_LOG"
    svc_start llm-backend
    log "Subindo vLLM (tentativa $attempt, contexto: ${ctx:-máximo do modelo})"
    if wait_up "http://127.0.0.1:$BACKEND_PORT/health" 2400 llm-backend "$BACKEND_LOG"; then
      CTX=$(curl -fsS "http://127.0.0.1:$BACKEND_PORT/v1/models" | jq -r '.data[0].max_model_len // empty')
      CTX=${CTX:-${ctx:-0}}
      log "vLLM no ar. Contexto efetivo: $CTX tokens"
      return 0
    fi
    svc_stop llm-backend
    est=$(grep -oP 'estimated maximum model length is \K[0-9]+' "$BACKEND_LOG" | tail -n1 || true)
    [[ -z $est ]] && est=$(grep -oP 'stored in KV cache \(\K[0-9]+' "$BACKEND_LOG" | tail -n1 || true)
    if [[ -n $est ]]; then
      ctx=$(( est / 1024 * 1024 ))
      (( ctx >= 2048 )) || die "Sobra VRAM para menos de 2048 tokens de contexto. Modelo grande demais para esta GPU."
      warn "Contexto máximo não cabe no KV cache; refazendo com $ctx tokens."
      continue
    fi
    tail -n 40 "$BACKEND_LOG" >&2
    if grep -qiE 'out of memory|OutOfMemoryError' "$BACKEND_LOG"; then
      die "Sem VRAM para os pesos. Use versão quantizada (AWQ/GPTQ/FP8) ou GGUF."
    fi
    die "vLLM falhou ao subir (log completo: $BACKEND_LOG)."
  done
  die "vLLM não subiu após várias reduções de contexto."
}

# ----------------------------------------------------------------------------- llama.cpp
# Não esconda a falha real do carregador CUDA. Não aceite apenas "loaded CUDA backend".
llama_env() {
  local dir=$1; shift
  env LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$dir/llama-server" "$@"
}
llama_ok() {
  local flavor=$1 dir=${2:-$LLAMA_DIR} out
  if ! out=$(llama_env "$dir" --version 2>&1); then
    warn "llama-server --version falhou ($dir):"; printf '%s\n' "$out" >&2
    ldd "$dir/llama-server" 2>/dev/null | grep -E 'not found' >&2 || true
    return 1
  fi
  [[ $flavor == cpu ]] && return 0
  if ! out=$(llama_env "$dir" --list-devices 2>&1); then
    warn "--list-devices falhou ($flavor):"; printf '%s\n' "$out" >&2; return 1
  fi
  printf '%s\n' "$out"
  case $flavor in
    cuda)   grep -Eiq '^[[:space:]]*CUDA[0-9]+[[:space:]]*:' <<<"$out" ;;
    vulkan) grep -Eiq '^[[:space:]]*Vulkan[0-9]+[[:space:]]*:' <<<"$out" ;;
    *) return 1 ;;
  esac && return 0
  warn "Nenhum dispositivo $flavor utilizável listado. Verifique libcuda, driver e CUDA_VISIBLE_DEVICES."
  if [[ $flavor == cuda ]]; then
    nvidia-smi >&2 || true
    local lib
    for lib in "$dir"/libggml-cuda.so*; do
      [[ -f $lib ]] || continue
      ldd "$lib" 2>/dev/null | grep -E 'not found|libcuda|libcublas' >&2 || true
      break
    done
  fi
  return 1
}

llama_publish() { # staging validado -> instalação; não apaga a anterior antes de validar
  local stage=$1 flavor=$2 label=$3 backup="${LLAMA_DIR}.previous"
  llama_ok "$flavor" "$stage" || return 1
  printf '%s\n' "$label" >"$stage/.build" || return 1
  rm -rf "$backup" || return 1
  if [[ -e $LLAMA_DIR ]]; then mv "$LLAMA_DIR" "$backup" || return 1; fi
  if ! mv "$stage" "$LLAMA_DIR"; then
    [[ ! -e $backup ]] || mv "$backup" "$LLAMA_DIR"
    return 1
  fi
  rm -rf "$backup"
}

llama_unpack() {
  local archive=$1 url=$2 dest=$3
  case $url in *.zip) unzip -q "$archive" -d "$dest" ;; *) tar -xzf "$archive" -C "$dest" ;; esac
}

llama_try_asset() (
  # Subshell: limpa temporários inclusive após falhas; preserva instalação anterior.
  local flavor=$1 tag=$2 url=$3 runtime=${4:-} tmp stage bin
  tmp=$(mktemp -d "$APP_DIR/.llama-download.XXXXXX") || exit 1
  trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$tmp/x" "$tmp/c" "$tmp/stage" || exit 1
  stage=$tmp/stage
  log "Release $tag: $(basename "$url")"
  curl -fL --retry 3 --progress-bar -o "$tmp/pkg" "$url" || exit 1
  llama_unpack "$tmp/pkg" "$url" "$tmp/x" || exit 1
  if [[ -n $runtime ]]; then
    curl -fL --retry 3 --progress-bar -o "$tmp/runtime" "$runtime" || exit 1
    llama_unpack "$tmp/runtime" "$runtime" "$tmp/c" || exit 1
  fi
  bin=$(find "$tmp/x" -type f -name llama-server -print -quit)
  [[ -n $bin ]] || { warn "Pacote sem llama-server."; exit 1; }
  cp -a "$(dirname "$bin")"/. "$stage/" || exit 1
  # Alguns pacotes separam bin/ e lib/. Preserve symlinks e não instale stubs do driver.
  find "$tmp/x" "$tmp/c" \( -type f -o -type l \) -name '*.so*' ! -name 'libcuda.so*' \
    -exec cp -a -t "$stage" {} + || exit 1
  chmod +x "$stage/llama-server" || exit 1
  llama_publish "$stage" "$flavor" "$flavor $tag prebuilt ($(basename "$url"))"
)

install_llamacpp_prebuilt() {
  local flavor=$1 pat rels candidates tag url runtime drv="" drvnum=0 force=${LLAMA_CUDA_VERSION:-} force_num=0
  case $flavor in
    cpu)    pat="^llama-.*-bin-ubuntu-${ARCH}\\.(zip|tar\\.gz)\$" ;;
    vulkan) pat="^llama-.*-bin-ubuntu-vulkan-${ARCH}\\.(zip|tar\\.gz)\$" ;;
    cuda)
      drv=$(nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA Version: *([0-9]+\.[0-9]+).*/\1/p' | head -n1 || true)
      if [[ $drv =~ ^([0-9]+)\.([0-9]+)$ ]]; then
        drvnum=$((10#${BASH_REMATCH[1]} * 1000 + 10#${BASH_REMATCH[2]}))
      fi
      if [[ -n $force ]]; then
        [[ $force =~ ^([0-9]+)\.([0-9]+)$ ]] || { warn "LLAMA_CUDA_VERSION inválida (ex.: 12.8)."; return 1; }
        force_num=$((10#${BASH_REMATCH[1]} * 1000 + 10#${BASH_REMATCH[2]}))
      fi
      log "CUDA reportado pelo driver: ${drv:-desconhecido}; versão solicitada: ${force:-auto}"
      pat="^llama-.*-bin-ubuntu-cuda-[0-9]+\\.[0-9]+-${ARCH}\\.(zip|tar\\.gz)\$" ;;
    *) return 1 ;;
  esac
  rels=$(curl -fsSL --retry 2 "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30") \
    || { warn "GitHub API indisponível."; return 1; }
  candidates=$(jq -r --arg p "$pat" --arg f "$flavor" --argjson drv "$drvnum" \
    --argjson force "$force_num" --arg newer "${LLAMA_TRY_NEWER_CUDA:-0}" '
    [ .[] | select(.draft | not) | . as $r
      | [ .assets[] | select(.name | test($p)) | . as $a
          | if $f == "cuda" then
              (.name | capture("cuda-(?<major>[0-9]+)\\.(?<minor>[0-9]+)-")) as $v
              | (($v.major|tonumber)*1000+($v.minor|tonumber)) as $n
              | select(($force == 0 and ($drv == 0 or $n <= $drv or $newer == "1")) or ($force != 0 and $n == $force))
              | {tag:$r.tag_name,url:$a.browser_download_url,n:$n,
                 runtime: ([$r.assets[] | select(.name == ("cudart-" + $a.name)) | .browser_download_url][0] // "")}
            else {tag:$r.tag_name,url:$a.browser_download_url,n:0,runtime:""} end ]
      | sort_by(.n) | reverse | .[] ]
    | .[:4][] | [.tag,.url,.runtime] | @tsv' <<<"$rels") || return 1
  [[ -n $candidates ]] || { warn "Nenhum pacote compatível ($pat)."; return 1; }
  while IFS=$'\t' read -r tag url runtime; do
    [[ -n $url ]] || continue
    if llama_try_asset "$flavor" "$tag" "$url" "$runtime"; then return 0; fi
    warn "Pacote $tag $(basename "$url") não passou na validação."
  done <<<"$candidates"
  return 1
}

build_llamacpp() {
  local flavor=$1 nvcc="" cc="" src=$APP_DIR/llama.cpp-src jobs stage build
  local -a opts=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DGGML_NATIVE=ON
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF)
  apt-get install -y -qq cmake git build-essential ccache >/dev/null || return 1
  jobs=${LLAMA_BUILD_JOBS:-$(nproc)}
  [[ $jobs =~ ^[1-9][0-9]*$ ]] || { warn "LLAMA_BUILD_JOBS inválido."; return 1; }
  case $flavor in
    cuda)
      nvcc=${LLAMA_NVCC:-$(command -v nvcc || true)}
      [[ -z $nvcc && -x /usr/local/cuda/bin/nvcc ]] && nvcc=/usr/local/cuda/bin/nvcc
      [[ -n $nvcc && -x $nvcc ]] || { warn "nvcc não encontrado; instale toolkit compatível ou use pacote pré-compilado."; return 1; }
      cc=${LLAMA_CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | sort -u | sed -E '/^[0-9]+$/!d;s/$/-real/' | paste -sd ';' - || true)}
      opts+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_COMPILER=$nvcc" -DGGML_CUDA_FA=ON
        -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_GRAPHS=ON)
      [[ -n $cc ]] && opts+=("-DCMAKE_CUDA_ARCHITECTURES=$cc")
      if (( GPU_COUNT <= 1 )); then opts+=(-DGGML_CUDA_NCCL=OFF); else opts+=(-DGGML_CUDA_NCCL=ON); fi
      log "nvcc: $nvcc | SM: ${cc:-auto} | jobs: $jobs"
      "$nvcc" --version || return 1 ;;
    vulkan)
      apt-get install -y -qq libvulkan-dev glslc >/dev/null || return 1
      opts+=(-DGGML_VULKAN=ON) ;;
    cpu) ;;
    *) return 1 ;;
  esac
  if [[ ! -d $src/.git ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$src" || return 1
  elif [[ ${LLAMA_UPDATE_SOURCE:-0} == 1 ]]; then
    git -C "$src" pull --ff-only || return 1
  fi
  build=$src/build
  # O build legado pode ser retomado sem alterar flags, quando solicitado.
  if [[ ${LLAMA_RESUME_BUILD:-0} == 1 && -f $build/CMakeCache.txt ]]; then
    if [[ $flavor == cuda ]] && ! grep -q '^GGML_CUDA:BOOL=ON$' "$build/CMakeCache.txt"; then
      warn "Cache existente não é CUDA; reconfigure sem LLAMA_RESUME_BUILD."; return 1
    elif [[ $flavor == vulkan ]] && ! grep -q '^GGML_VULKAN:BOOL=ON$' "$build/CMakeCache.txt"; then
      warn "Cache existente não é Vulkan; reconfigure sem LLAMA_RESUME_BUILD."; return 1
    elif [[ $flavor == cpu ]] && grep -Eq '^GGML_(CUDA|VULKAN):BOOL=ON$' "$build/CMakeCache.txt"; then
      warn "Cache existente não é CPU; reconfigure sem LLAMA_RESUME_BUILD."; return 1
    fi
    log "Retomando build existente sem alterar CMakeCache."
  else
    if [[ $flavor == cuda ]] && grep -q 'GGML_CUDA_FA_QUANTS' "$src/ggml/CMakeLists.txt"; then
      opts+=("-DGGML_CUDA_FA_QUANTS=${LLAMA_CUDA_FA_QUANTS:-${LLAMA_CACHE_K:-f16}-${LLAMA_CACHE_V:-f16}}")
    fi
    cmake -S "$src" -B "$build" "${opts[@]}" || return 1
  fi
  step "Compilando llama.cpp ($flavor) — cache e fontes preservados"
  cmake --build "$build" --config Release -j"$jobs" --target llama-server || return 1
  [[ -x $build/bin/llama-server ]] || return 1
  stage=$(mktemp -d "$APP_DIR/.llama-build.XXXXXX") || return 1
  if ! cp -a "$build/bin/." "$stage/" || ! llama_publish "$stage" "$flavor" "$flavor $(git -C "$src" rev-parse --short HEAD) source"; then
    rm -rf "$stage"; return 1
  fi
}

LLAMA_ACTIVE_FLAVOR=cpu
install_llamacpp() {
  local flavor=$1 mode=${LLAMA_INSTALL:-auto}
  case $mode in auto|prebuilt|source) ;; *) die "LLAMA_INSTALL inválido: $mode" ;; esac
  if [[ ${LLAMA_REINSTALL:-0} != 1 && -x $LLAMA_DIR/llama-server && $(cut -d' ' -f1 "$LLAMA_DIR/.build" 2>/dev/null) == "$flavor" ]] && llama_ok "$flavor"; then
    LLAMA_ACTIVE_FLAVOR=$flavor
    log "llama.cpp já instalado ($(cat "$LLAMA_DIR/.build"))"; return 0
  fi
  step "Instalando llama.cpp ($flavor; $mode)"
  if { [[ $mode != source ]] && install_llamacpp_prebuilt "$flavor"; } || { [[ $mode != prebuilt ]] && build_llamacpp "$flavor"; }; then
    LLAMA_ACTIVE_FLAVOR=$flavor
    log "llama.cpp pronto: $(cat "$LLAMA_DIR/.build")"; return 0
  fi
  if [[ $flavor != cpu && ${LLAMA_ALLOW_CPU_FALLBACK:-0} == 1 ]]; then
    warn "Backend $flavor falhou; fallback CPU explicitamente autorizado."
    install_llamacpp cpu; return
  fi
  die "Não consegui instalar llama.cpp ($flavor). Sem fallback silencioso para CPU. Log: $RUN_LOG"
}

GGUF_MAIN=; GGUF_FILES=()
pick_gguf() {          # meta quant
  local meta=$1 quant=$2 e q i sel
  local -a all entries=() cand=()
  mapfile -t all < <(jq -r '.siblings[].rfilename | select(test("\\.gguf$")) | select(test("mmproj";"i")|not)' "$meta")
  (( ${#all[@]} )) || die "Repo sem arquivos .gguf utilizáveis."
  local sub=${GGUF_SUB:-}
  if [[ -n $sub ]]; then
    local -a keep=()
    if [[ $sub == *.gguf ]]; then
      local base=$sub
      [[ $sub =~ ^(.*)-[0-9]{5}-of-([0-9]{5})\.gguf$ ]] && base="${BASH_REMATCH[1]}-00001-of-${BASH_REMATCH[2]}.gguf"
      for e in "${all[@]}"; do [[ $e == "$base" ]] && keep+=("$e"); done
      if (( ! ${#keep[@]} )); then
        warn "Arquivo '$sub' não existe no repo. GGUFs disponíveis:"; printf '    %s\n' "${all[@]}" >&2; exit 1
      fi
      GGUF_MAIN=$base
    else
      for e in "${all[@]}"; do [[ $e == "$sub"/* ]] && keep+=("$e"); done
      if (( ! ${#keep[@]} )); then
        warn "Nenhum .gguf em '$sub/'. GGUFs disponíveis:"; printf '    %s\n' "${all[@]}" >&2; exit 1
      fi
      all=("${keep[@]}")
    fi
  fi
  for e in "${all[@]}"; do
    if [[ $e =~ -[0-9]{5}-of-[0-9]{5}\.gguf$ ]]; then
      [[ $e =~ -00001-of-[0-9]{5}\.gguf$ ]] && entries+=("$e")
    else entries+=("$e"); fi
  done
  if [[ ${sub:-} == *.gguf ]]; then
    cand=("$GGUF_MAIN")
  elif [[ -n $quant ]]; then
    for e in "${entries[@]}"; do [[ ${e^^} == *"${quant^^}"* ]] && cand+=("$e"); done
    if (( ! ${#cand[@]} )); then
      warn "Quant '$quant' não encontrado. Disponíveis:"; printf '    %s\n' "${entries[@]}" >&2; exit 1
    fi
  else
    for q in Q4_K_M Q4_K_S Q5_K_M IQ4_XS Q4_0 Q6_K Q8_0; do
      for e in "${entries[@]}"; do [[ ${e^^} == *"$q"* ]] && cand+=("$e"); done
      (( ${#cand[@]} )) && break
    done
    (( ${#cand[@]} )) || cand=("${entries[@]}")
  fi
  GGUF_MAIN=${cand[0]}
  if (( ${#cand[@]} > 1 && HAS_TTY )); then
    echo "Vários arquivos GGUF compatíveis:" >/dev/tty
    for i in "${!cand[@]}"; do
      printf '  %d) %s (%s)\n' $(( i + 1 )) "${cand[i]}" "$(human_mb $(( $(meta_file_size "$meta" "${cand[i]}") / 1048576 )))" >/dev/tty
    done
    sel=$(ask "Escolha [1]: " 1)
    [[ $sel =~ ^[0-9]+$ ]] && (( sel >= 1 && sel <= ${#cand[@]} )) && GGUF_MAIN=${cand[sel-1]}
  fi
  GGUF_FILES=()
  if [[ $GGUF_MAIN =~ ^(.*)-00001-of-([0-9]{5})\.gguf$ ]]; then
    local pre=${BASH_REMATCH[1]} n=${BASH_REMATCH[2]}
    for e in "${all[@]}"; do [[ $e == "$pre"-?????-of-"$n".gguf ]] && GGUF_FILES+=("$e"); done
  else
    GGUF_FILES=("$GGUF_MAIN")
  fi
}

deploy_llamacpp() {    # repo quant meta alias -> define CTX
  local repo=$1 quant=$2 meta=$3 alias=$4
  local flavor=cpu
  if (( GPU_OK )); then flavor=cuda; elif (( VULKAN_OK )); then flavor=vulkan; fi
  if [[ $GPU_VENDOR == nvidia && $GPU_OK == 0 && ${LLAMA_ALLOW_CPU_FALLBACK:-0} != 1 ]]; then
    die "NVIDIA detectada, mas driver indisponível. Corrija nvidia-smi ou autorize LLAMA_ALLOW_CPU_FALLBACK=1."
  fi
  install_llamacpp "$flavor"
  flavor=$LLAMA_ACTIVE_FLAVOR

  pick_gguf "$meta" "$quant"
  local total=0 f sz
  for f in "${GGUF_FILES[@]}"; do total=$(( total + $(meta_file_size "$meta" "$f") )); done
  local total_mb=$(( total / 1048576 ))
  log "Arquivo: $GGUF_MAIN (${#GGUF_FILES[@]} parte(s), $(human_mb "$total_mb"))"
  if [[ $flavor != cpu ]] && (( GPU_VRAM_MB > 0 && total_mb * 100 > GPU_VRAM_MB * 92 )); then
    warn "Modelo ($(human_mb "$total_mb")) maior que a VRAM ($(human_mb "$GPU_VRAM_MB")). Escolha um quant menor ou use NGL=<camadas> pra offload parcial."
    confirm "Continuar mesmo assim?" n || return 1
  fi
  check_disk "$total_mb" "$MODELS_DIR"
  step "Baixando ${#GGUF_FILES[@]} arquivo(s) com hf download"
  if ensure_hf_cli && hf_cli download "$repo" "${GGUF_FILES[@]}" --local-dir "$MODELS_DIR/$repo" --max-workers 16; then
    log "Download concluído (hf)."
  else
    warn "hf download falhou; usando curl."
    for f in "${GGUF_FILES[@]}"; do
      sz=$(meta_file_size "$meta" "$f")
      download_hf_file "$repo" "$f" "$MODELS_DIR/$repo/$f" "$sz"
    done
  fi
  for f in "${GGUF_FILES[@]}"; do
    sz=$(meta_file_size "$meta" "$f")
    [[ -f $MODELS_DIR/$repo/$f ]] || die "Arquivo não baixou: $f"
    (( sz > 0 )) && [[ $(stat -c %s "$MODELS_DIR/$repo/$f") != "$sz" ]] && die "Tamanho errado em $f (esperado $sz bytes). Rode de novo pra retomar."
  done
  local model_path="$MODELS_DIR/$repo/$GGUF_MAIN"

  local ctx=${MAX_CTX:-0} ngl=$NGL attempt train got
  local fa=${LLAMA_FA:-auto} cache_k=${LLAMA_CACHE_K:-f16} cache_v=${LLAMA_CACHE_V:-f16}
  local batch=${LLAMA_BATCH:-2048} ubatch=${LLAMA_UBATCH:-512} parallel=${LLAMA_PARALLEL:-1}
  local mtp=${LLAMA_MTP:-0} draft=${LLAMA_MTP_DRAFT:-3}
  local -a extra=()
  [[ $flavor != cpu ]] || ngl=0
  if [[ $flavor == cuda && $GPU_COUNT == 1 && $GPU_VRAM_MB -ge 75000 ]]; then
    # Ponto de partida para A100 80 GB, H100 etc.; valores explícitos têm prioridade.
    ctx=${MAX_CTX:-131072}; fa=${LLAMA_FA:-on}
    batch=${LLAMA_BATCH:-4096}; ubatch=${LLAMA_UBATCH:-1024}
  fi
  for f in "$ctx" "$ngl" "$batch" "$ubatch" "$parallel" "$draft"; do
    [[ $f =~ ^(0|[1-9][0-9]*)$ ]] || die "Parâmetro numérico llama.cpp inválido: $f"
  done
  (( batch > 0 && ubatch > 0 && ubatch <= batch && parallel > 0 && draft > 0 )) || die "Batch, microbatch, slots ou draft inválidos."
  [[ $fa =~ ^(auto|on|off)$ ]] || die "LLAMA_FA deve ser auto, on ou off."
  if [[ $mtp == 1 ]]; then
    extra+=(--spec-type draft-mtp --spec-draft-n-max "$draft")
  fi
  for attempt in 1 2 3 4 5 6 7; do
    write_launcher "export LD_LIBRARY_PATH=$(printf '%q' "$LLAMA_DIR")\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" \
      "$LLAMA_DIR/llama-server" -m "$model_path" --alias "$alias" \
      --host 127.0.0.1 --port "$BACKEND_PORT" --jinja -ngl "$ngl" -c "$ctx" -np "$parallel" \
      -fa "$fa" -ctk "$cache_k" -ctv "$cache_v" -b "$batch" -ub "$ubatch" "${extra[@]}"
    : >"$BACKEND_LOG"
    svc_start llm-backend
    log "Subindo llama.cpp (tentativa $attempt, ctx=$([[ $ctx == 0 ]] && echo 'máximo do modelo' || echo "$ctx"), ngl=$ngl)"
    if wait_up "http://127.0.0.1:$BACKEND_PORT/health" 1800 llm-backend "$BACKEND_LOG"; then
      got=$(curl -fsS "http://127.0.0.1:$BACKEND_PORT/props" 2>/dev/null | jq -r '.default_generation_settings.n_ctx // empty' || true)
      [[ -z $got ]] && got=$(grep -oP '\bn_ctx_per_seq\s*=\s*\K[0-9]+' "$BACKEND_LOG" | tail -n1 || true)
      [[ -z $got ]] && got=$(grep -oP '\bn_ctx\s*=\s*\K[0-9]+' "$BACKEND_LOG" | tail -n1 || true)
      CTX=${got:-$ctx}
      log "llama.cpp no ar. Contexto efetivo: $CTX tokens"
      return 0
    fi
    svc_stop llm-backend
    if grep -qiE 'unknown model architecture|invalid magic|failed to read' "$BACKEND_LOG"; then
      tail -n 30 "$BACKEND_LOG" >&2
      die "Esse GGUF não é suportado por este llama.cpp."
    fi
    if grep -qiE 'alloc|out of memory|OutOfDeviceMemory|failed to create context|failed to initialize the context' "$BACKEND_LOG" || svc_killed_oom llm-backend; then
      train=$(grep -oP 'n_ctx_train\s*=\s*\K[0-9]+' "$BACKEND_LOG" | head -n1 || true)
      [[ $ctx == 0 ]] && ctx=${train:-32768}
      if (( ctx > 4096 )); then
        ctx=$(( ctx / 2 / 1024 * 1024 ))
        warn "Não coube na memória; reduzindo contexto para $ctx."
        continue
      fi
      if (( ubatch > 128 )); then
        ubatch=$((ubatch / 2)); warn "Reduzindo microbatch para $ubatch."; continue
      fi
      if [[ $ngl != 0 && ${LLAMA_ALLOW_CPU_FALLBACK:-0} == 1 ]]; then
        warn "Fallback CPU explicitamente autorizado (ngl=0)."
        ngl=0; ctx=8192; continue
      fi
    fi
    tail -n 40 "$BACKEND_LOG" >&2
    die "llama.cpp falhou ao subir (log completo: $BACKEND_LOG)."
  done
  die "llama.cpp não subiu após várias reduções de contexto."
}

# ----------------------------------------------------------------------------- gateway
# ----------------------------------------------------------------------------- Postgres p/ o painel do LiteLLM
DB_URL=""
pg_start() {
  if (( HAS_SYSTEMD )); then systemctl enable --now postgresql >/dev/null 2>&1 || true; return 0; fi
  local ver name _rest
  while read -r ver name _rest; do
    [[ -n $ver ]] && pg_ctlcluster "$ver" "$name" start >/dev/null 2>&1 || true
  done < <(pg_lsclusters --no-header 2>/dev/null)
}
pg_sql() { runuser -u postgres -- psql -v ON_ERROR_STOP=1 -tAq "$@"; }
setup_gateway_db() {   # GATEWAY_DB=0 desliga
  DB_URL=""
  [[ ${GATEWAY_DB:-1} == 1 ]] || { log "GATEWAY_DB=0: painel sem banco."; return 0; }
  step "Postgres local para o LiteLLM (keys, usuários, gastos no painel)"
  if ! command -v pg_lsclusters >/dev/null 2>&1; then
    apt-get install -y -qq postgresql >/dev/null || { warn "Não instalou o postgresql; seguindo sem banco."; return 0; }
  fi
  pg_start
  local port i pass
  port=$(pg_lsclusters --no-header 2>/dev/null | awk '$4=="online"{print $3; exit}')
  [[ -n $port ]] || port=5432
  for i in {1..30}; do pg_isready -q -h 127.0.0.1 -p "$port" && break; sleep 1; done
  pg_isready -q -h 127.0.0.1 -p "$port" || { warn "Postgres não respondeu na porta $port; seguindo sem banco."; return 0; }
  pass=$(state_get DB_PASS)
  if [[ -z $pass ]]; then pass=$(openssl rand -hex 24); state_set DB_PASS "$pass"; fi
  if [[ $(pg_sql -c "SELECT 1 FROM pg_roles WHERE rolname='litellm'") == 1 ]]; then
    pg_sql -c "ALTER ROLE litellm WITH LOGIN PASSWORD '$pass'"
  else
    pg_sql -c "CREATE ROLE litellm WITH LOGIN PASSWORD '$pass'"
  fi
  [[ $(pg_sql -c "SELECT 1 FROM pg_database WHERE datname='litellm'") == 1 ]] \
    || pg_sql -c "CREATE DATABASE litellm OWNER litellm"
  DB_URL="postgresql://litellm:$pass@127.0.0.1:$port/litellm"
  log "Banco pronto: postgresql://litellm@127.0.0.1:$port/litellm"
}

deploy_gateway() {     # alias ctx maxout
  local alias=$1 ctx=$2 maxout=$3 key
  install_uv
  if [[ ! -x $GW_VENV/bin/litellm ]]; then
    step "Instalando gateway LiteLLM"
    uv venv --python 3.12 "$GW_VENV"
    uv pip install --python "$GW_VENV/bin/python" 'litellm[proxy]'
  fi
  setup_gateway_db
  if [[ -n $DB_URL ]] && ! "$GW_VENV/bin/python" -c 'import prisma' >/dev/null 2>&1; then
    uv pip install --python "$GW_VENV/bin/python" prisma
  fi
  key=$(state_get API_KEY)
  if [[ -z $key ]]; then key="sk-local-$(openssl rand -hex 24)"; state_set API_KEY "$key"; fi
  {
    printf 'LITELLM_MASTER_KEY=%s\n' "$key"
    printf 'UI_USERNAME=%s\n' "${UI_USERNAME:-admin}"
    printf 'UI_PASSWORD=%s\n' "${UI_PASSWORD:-$key}"
    if [[ -n $DB_URL ]]; then
      printf 'DATABASE_URL=%s\n' "$DB_URL"
      printf 'STORE_MODEL_IN_DB=True\n'
      printf 'PATH=%s\n' "$GW_VENV/bin:/usr/local/bin:/usr/bin:/bin"   # prisma CLI do venv
    fi
  } >"$GW_ENV"; chmod 600 "$GW_ENV"
  {
    echo '#!/usr/bin/env bash'
    printf 'set -a; . %q; set +a\n' "$GW_ENV"
    printf 'exec %q --config %q --host %q --port %q\n' "$GW_VENV/bin/litellm" "$GW_CONF" "$BIND_ADDR" "$GATEWAY_PORT"
  } >"$GW_LAUNCHER"
  chmod 755 "$GW_LAUNCHER"

  item() {
    cat <<EOF
  - model_name: "$1"
    litellm_params:
      model: "openai/$alias"
      api_base: "http://127.0.0.1:$BACKEND_PORT/v1"
      api_key: "none"
    model_info:
      max_input_tokens: $ctx
      max_output_tokens: $maxout
EOF
  }
  {
    echo "model_list:"
    item "$alias"
    item "*"          # qualquer nome de modelo (ex.: claude-*) cai no modelo local
    cat <<'EOF'
litellm_settings:
  drop_params: true
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
EOF
  } >"$GW_CONF"
  chmod 600 "$GW_CONF"

  write_units
  : >"$GATEWAY_LOG"
  svc_start llm-gateway
  log "Subindo gateway na porta $GATEWAY_PORT"
  wait_up "http://127.0.0.1:$GATEWAY_PORT/v1/models" 600 llm-gateway "$GATEWAY_LOG" "Authorization: Bearer $key" \
    || { tail -n 30 "$GATEWAY_LOG" >&2; die "Gateway LiteLLM não subiu (log: $GATEWAY_LOG)."; }

  step "Testando as duas APIs pelo gateway"
  local r
  r=$(curl -sS -m 600 "http://127.0.0.1:$GATEWAY_PORT/v1/chat/completions" \
      -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
      -d "$(jq -nc --arg m "$alias" '{model:$m,max_tokens:64,messages:[{role:"user",content:"Responda apenas: ok"}]}')" || true)
  if jq -e '.choices[0].message' <<<"$r" >/dev/null 2>&1; then
    log "OpenAI    /v1/chat/completions: OK -> $(jq -r '.choices[0].message.content // "" | gsub("\n";" ")' <<<"$r" | cut -c1-60)"
  else warn "OpenAI    /v1/chat/completions falhou: ${r:0:300}"; fi
  r=$(curl -sS -m 600 "http://127.0.0.1:$GATEWAY_PORT/v1/messages" \
      -H "Authorization: Bearer $key" -H 'anthropic-version: 2023-06-01' -H 'Content-Type: application/json' \
      -d "$(jq -nc --arg m "$alias" '{model:$m,max_tokens:64,messages:[{role:"user",content:"Responda apenas: ok"}]}')" || true)
  if jq -e '.content' <<<"$r" >/dev/null 2>&1; then
    log "Anthropic /v1/messages        : OK"
  else warn "Anthropic /v1/messages falhou (Claude Code depende dele): ${r:0:300}"; fi
}

# ----------------------------------------------------------------------------- deploy
deploy_model() {       # ORG/REPO | ORG/REPO:QUANT | ORG/REPO/pasta/arquivo.gguf | URL do HF (tree/blob/resolve)
  local id=$1 repo quant='' sub='' rev=main
  id=${id#https://}; id=${id#http://}; id=${id#huggingface.co/}; id=${id#hf.co/}
  id=${id%%\?*}; id=${id%/}
  local re_url='^([^/]+/[^/:]+)/(tree|blob|resolve)/([^/]+)/?(.*)$' re_path='^([^/]+/[^/:]+)/(.+)$'
  if [[ $id =~ $re_url ]]; then
    repo=${BASH_REMATCH[1]}; rev=${BASH_REMATCH[3]}; sub=${BASH_REMATCH[4]}
  elif [[ $id =~ $re_path ]]; then
    repo=${BASH_REMATCH[1]}; sub=${BASH_REMATCH[2]}
  else
    repo=${id%%:*}; [[ $id == *:* ]] && quant=${id#*:}
  fi
  sub=${sub%/}
  [[ $rev != main ]] && warn "Revisão '$rev' ignorada: baixo da main."
  [[ $repo =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
    || die "Identifier inválido: '$id' (ORG/REPO, ORG/REPO:QUANT, ORG/REPO/pasta/arquivo.gguf ou URL do HF)"
  step "Modelo: $repo${sub:+  [$sub]}${quant:+  [$quant]}"

  load_hf_token
  local meta code gated
  meta=$(mktemp)
  code=$(hf_api "$repo" "$meta")
  if [[ $code == 401 || $code == 403 ]] && [[ -z ${HF_TOKEN:-} ]]; then
    HF_TOKEN=$(ask_secret "Repo privado. HF token (hf_...): ")
    code=$(hf_api "$repo" "$meta")
  fi
  case $code in
    200) ;;
    404) die "Repo '$repo' não existe no Hugging Face." ;;
    401|403) die "Sem acesso a '$repo' (token inválido ou sem permissão)." ;;
    *) die "Hugging Face API respondeu HTTP $code." ;;
  esac
  gated=$(jq -r '.gated // false' "$meta")
  if [[ $gated != false && -z ${HF_TOKEN:-} ]]; then
    HF_TOKEN=$(ask_secret "Modelo gated ($gated): HF token de uma conta que aceitou os termos (hf_...): ")
    [[ -n $HF_TOKEN ]] || die "Modelo gated precisa de token."
  fi
  if [[ -n ${HF_TOKEN:-} ]]; then
    local probe; local -a h; mapfile -t h < <(hf_auth_args)
    probe=$(jq -r '.siblings[] | select(.rfilename|test("\\.(json|gguf|safetensors)$")) | .rfilename' "$meta" | head -n1)
    code=$(curl -sS -o /dev/null -w '%{http_code}' -I "${h[@]}" "https://huggingface.co/$repo/resolve/main/$probe" || echo 000)
    [[ $code =~ ^[23] ]] || die "Token sem acesso aos arquivos (HTTP $code). Aceite os termos em https://huggingface.co/$repo"
    save_hf_token
  fi

  local n_gguf n_st
  n_gguf=$(jq '[.siblings[] | select(.rfilename|test("\\.gguf$"))] | length' "$meta")
  n_st=$(jq '[.siblings[] | select(.rfilename|test("\\.safetensors$"))] | length' "$meta")

  step "Checando GPU"
  test_gpu

  local engine=$ENGINE
  if [[ $engine == auto && ( -n $sub || -n $quant ) ]] && (( n_gguf > 0 )); then
    engine=llamacpp
    log "Você apontou um GGUF específico: usando llama.cpp mesmo com safetensors no repo."
    (( TPU_OK )) && warn "TPU não roda GGUF: vai rodar na CPU do host."
  fi
  if [[ $engine == auto ]]; then
    if   (( n_st > 0 && (GPU_OK || TPU_OK) )); then engine=vllm
    elif (( n_gguf > 0 ));         then engine=llamacpp
      (( TPU_OK )) && warn "TPU não roda GGUF: vai rodar na CPU do host. Pra usar a TPU, cole um repo safetensors."
    elif (( n_st > 0 ));           then die "Repo safetensors exige GPU NVIDIA ou TPU (vLLM). Nesta máquina use um repo GGUF (procure '$(basename "$repo") GGUF' no HF)."
    else die "Repo sem .safetensors nem .gguf."
    fi
  fi
  log "Engine: $engine"

  local alias
  alias=$(basename "$repo" | tr '[:upper:]' '[:lower:]' | sed -E 's/[-_.]gguf$//')

  local old oldrepo_saved; old=$(state_get MODEL_ID); oldrepo_saved=$(state_get MODEL_REPO)
  if [[ -n $old ]]; then svc_stop llm-gateway; svc_stop llm-backend; fi

  : "${GATEWAY_PORT:=$(state_get GATEWAY_PORT)}"; : "${GATEWAY_PORT:=4000}"
  state_set GATEWAY_PORT "$GATEWAY_PORT"
  mkdir -p "$APP_DIR" "$MODELS_DIR" "$HF_HOME_DIR" "$LOG_DIR"
  write_units

  CTX=0
  case $engine in
    vllm)     deploy_vllm "$repo" "$meta" "$alias" || die "Cancelado." ;;
    llamacpp) GGUF_SUB=$sub deploy_llamacpp "$repo" "$quant" "$meta" "$alias" || die "Cancelado." ;;
    *) die "ENGINE inválido: $engine" ;;
  esac
  rm -f "$meta"

  local maxout=$(( CTX / 4 ))
  (( maxout > 32000 )) && maxout=32000
  (( maxout < 1024 )) && maxout=1024
  (( CTX < 32768 )) && warn "Contexto de $CTX tokens é pequeno pro Claude Code (o prompt de sistema + ferramentas dele já consome bastante)."

  deploy_gateway "$alias" "$CTX" "$maxout"

  state_set MODEL_ID "$id"
  state_set MODEL_REPO "$repo"
  state_set MODEL_ENGINE "$engine"
  state_set MODEL_ALIAS "$alias"
  state_set MODEL_CTX "$CTX"
  state_set MODEL_MAXOUT "$maxout"
  state_set MODEL_ACTIVE 1

  if [[ -n $old && $old != "$id" ]] && confirm "Apagar arquivos do modelo anterior ($old)?" n; then
    local oldrepo=${oldrepo_saved:-${old%%:*}}
    if [[ $oldrepo == "$repo" ]]; then
      warn "Mesmo repositório: preservando arquivos para não apagar o modelo atual."
    else
      rm -rf "${MODELS_DIR:?}/$oldrepo" "${HF_HOME_DIR:?}/hub/models--${oldrepo/\//--}" 2>/dev/null || true
    fi
  fi
  print_info
}

# ----------------------------------------------------------------------------- comandos de conexão
print_info() {
  local key alias ctx maxout model engine ip host base port
  key=$(state_get API_KEY); alias=$(state_get MODEL_ALIAS); ctx=$(state_get MODEL_CTX)
  maxout=$(state_get MODEL_MAXOUT); model=$(state_get MODEL_ID); engine=$(state_get MODEL_ENGINE)
  port=$(state_get GATEWAY_PORT); port=${port:-4000}
  ip=$(ts_ip); host=$(ts_dns)
  [[ -z $host ]] && host=$ip
  [[ -z $host ]] && host=$(hostname -I | awk '{print $1}')
  if [[ -z $alias || -z $key ]]; then
    log "Nenhum modelo configurado. Tailscale: ${host:-desconectado}${ip:+ ($ip)}"
    return 0
  fi
  base="http://$host:$port"

  local -a K=(ANTHROPIC_BASE_URL ANTHROPIC_AUTH_TOKEN ANTHROPIC_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL
              ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL ANTHROPIC_SMALL_FAST_MODEL
              CLAUDE_CODE_MAX_OUTPUT_TOKENS CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC)
  local -a V=("$base" "$key" "$alias" "$alias" "$alias" "$alias" "$alias" "$maxout" "1")
  local i jqargs=()
  for i in "${!K[@]}"; do jqargs+=(--arg "${K[i]}" "${V[i]}"); done

  {
    echo "=================================================================="
    echo " Modelo HF     : $model   (engine: $engine)"
    echo " Nome (model)  : $alias"
    echo " Contexto máx. : $ctx tokens   |   saída máx. p/ Claude Code: $maxout"
    echo " Base URL      : $base   ${ip:+(Tailscale IP: $ip)}"
    echo " API key       : $key"
    echo "=================================================================="
    echo
    echo "--- Claude Code · Linux/macOS (bash/zsh) ---"
    for i in "${!K[@]}"; do printf 'export %s="%s"\n' "${K[i]}" "${V[i]}"; done
    echo "claude"
    echo
    echo "--- Claude Code · Windows CMD (só esta janela) ---"
    for i in "${!K[@]}"; do printf 'set "%s=%s"\n' "${K[i]}" "${V[i]}"; done
    echo "claude"
    echo
    echo "--- Windows CMD (permanente; abra um terminal novo depois) ---"
    for i in "${!K[@]}"; do printf 'setx %s "%s"\n' "${K[i]}" "${V[i]}"; done
    echo
    echo "--- Claude Code · PowerShell (só esta janela) ---"
    for i in "${!K[@]}"; do printf '$env:%s="%s"\n' "${K[i]}" "${V[i]}"; done
    echo "claude"
    echo
    echo "--- PowerShell (permanente) ---"
    for i in "${!K[@]}"; do printf '[Environment]::SetEnvironmentVariable("%s","%s","User")\n' "${K[i]}" "${V[i]}"; done
    echo
    echo "--- Claude Code · settings.json (CLI, IDE e aba Code do app desktop) ---"
    echo "Linux/macOS: ~/.claude/settings.json   |   Windows: %USERPROFILE%\\.claude\\settings.json"
    jq -n '{env: $ARGS.named}' "${jqargs[@]}"
    echo
    echo "--- API OpenAI (qualquer cliente) ---"
    echo "base_url = $base/v1"
    echo "api_key  = $key"
    echo "model    = $alias"
    echo "curl $base/v1/chat/completions -H \"Authorization: Bearer $key\" -H \"Content-Type: application/json\" -d '{\"model\":\"$alias\",\"messages\":[{\"role\":\"user\",\"content\":\"oi\"}]}'"
    echo
    echo "--- API Anthropic (/v1/messages) ---"
    echo "curl $base/v1/messages -H \"Authorization: Bearer $key\" -H \"anthropic-version: 2023-06-01\" -H \"Content-Type: application/json\" -d '{\"model\":\"$alias\",\"max_tokens\":128,\"messages\":[{\"role\":\"user\",\"content\":\"oi\"}]}'"
    echo
    echo "Logs: $BACKEND_LOG  |  $GATEWAY_LOG     Serviços: llm-backend, llm-gateway"
    echo "Rever isto depois: sudo bash llm-node.sh --info   (salvo em $CONNECT_FILE)"
  } | tee "$CONNECT_FILE"
  chmod 600 "$CONNECT_FILE"
}

# ----------------------------------------------------------------------------- menu
model_menu() {
  local preset=${1:-}
  if [[ -n $preset ]]; then deploy_model "$preset"; return; fi

  local cur active
  cur=$(state_get MODEL_ID); active="parado"
  svc_alive llm-gateway && active="ativo"
  if [[ -n $cur ]]; then
    echo
    echo "Modelo atual: $cur ($(state_get MODEL_ENGINE), $active)"
    echo "  1) Subir / trocar modelo"
    echo "  2) Mostrar comandos de conexão"
    echo "  3) Parar modelo"
    echo "  4) Refazer setup base (apt / node / tailscale)"
    echo "  0) Sair"
    case $(ask "Opção [0]: " 0) in
      1) ;;
      2) print_info; return ;;
      3) stop_model; return ;;
      4) base_phase; model_menu; return ;;
      *) return ;;
    esac
  fi
  local id
  id=$(ask "Identifier do Hugging Face (ex: Qwen/Qwen3-8B  ou  unsloth/Qwen3-8B-GGUF:Q4_K_M). Enter = pular: " "")
  if [[ -z $id ]]; then log "Sem modelo desta vez."; return 0; fi
  deploy_model "$id"
}

# =============================================================================
main() {
  local mode=auto arg_model=${HF_MODEL:-} force_base=0
  while (( $# )); do
    case $1 in
      --base)    force_base=1 ;;
      --model)   [[ $# -ge 2 ]] || die "--model exige um identificador."; arg_model=$2; shift ;;
      --model=*) arg_model=${1#*=} ;;
      --info)    mode=info ;;
      --stop)    mode=stop ;;
      --gateway) mode=gateway ;;
      -h|--help) usage; exit 0 ;;
      *) die "Opção desconhecida: $1 (veja --help)" ;;
    esac
    shift
  done
  [[ -t 0 ]] || exec 0</dev/null   # curl|bash: nenhum filho consome o resto do script

  require_root
  check_os
  mkdir -p "$STATE_DIR" "$APP_DIR" "$LOG_DIR"; chmod 700 "$STATE_DIR"
  exec > >(tee -a "$RUN_LOG") 2>&1     # tudo também vai pro log (keys digitadas não passam por aqui)
  trap on_exit EXIT
  log "llm-node $SCRIPT_VERSION  ($(date -Is))  log: $RUN_LOG"
  detect_ts_socket

  case $mode in
    info) print_info; exit 0 ;;
    stop) stop_model; exit 0 ;;
    gateway)
      [[ -n $(state_get MODEL_ALIAS) ]] || die "Nenhum modelo configurado ainda."
      : "${GATEWAY_PORT:=$(state_get GATEWAY_PORT)}"; : "${GATEWAY_PORT:=4000}"
      deploy_gateway "$(state_get MODEL_ALIAS)" "$(state_get MODEL_CTX)" "$(state_get MODEL_MAXOUT)"
      print_info; exit 0 ;;
  esac

  if [[ $force_base == 1 || $(state_get BASE_DONE) != 1 ]]; then
    base_phase
    if [[ -z $arg_model && -z $(state_get MODEL_ID) ]]; then
      if ! confirm "Base pronto. Quer subir um modelo do Hugging Face agora?" n; then
        log "Pronto. Tailscale: $(ts_dns) ($(ts_ip)). Rode o comando de novo quando quiser subir um modelo."
        exit 0
      fi
    fi
  else
    log "Setup base já feito em $(state_get BASE_DATE) — indo direto pro modelo (--base pra refazer)."
    if ! ts_running; then
      warn "Tailscale não está conectado."
      install_tailscale
    fi
  fi

  model_menu "$arg_model"
}

main "$@"
