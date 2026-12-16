#!/bin/sh
# コンテナの起動スクリプト。ROLE が未指定なら、イメージの種類に合わせた既定値を使います。
#
# root で起動された場合は、データ置き場(DATA_DIR)の所有者を整えてから、一般ユーザー(PUID / PGID、既定 1000)に
# 切り替えてアプリを動かします。アプリに脆弱性があった場合の被害を、コンテナ内の root より狭くするためです。
#   - PUID=0 を指定すると、従来どおり root のまま動かします(録画ファイルが root しか読めない場合など)。
#   - docker run --user で起動した場合は、その利用者のまま動かします(所有者の調整は行いません)。
set -e

: "${ROLE:=$(cat /etc/mediasearch_role)}"
export ROLE

if [ -f /etc/mediasearch_onnx_dir ] && [ -z "${ONNX_MODEL_DIR+x}" ]; then
  ONNX_MODEL_DIR="$(cat /etc/mediasearch_onnx_dir)"
  export ONNX_MODEL_DIR
fi

# DEVICE の既定は auto。GPU を渡していなければ CPU で動きます
echo "[mediasearch] VARIANT=${VARIANT:-?} ROLE=${ROLE} DEVICE=${DEVICE:-auto} DATA_DIR=${DATA_DIR}"

# PyTorch(Inductor / FX Graph / Triton)のコンパイルキャッシュを永続ディレクトリ(DATA_DIR 配下)へ逃がす。
# コンテナ再作成後もキャッシュを再利用でき、コールドスタート時の遅延を抑えられる(環境変数で上書き可能)。
export TORCH_CACHE_DIR="${TORCH_CACHE_DIR:-${DATA_DIR}/cache/torch}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${TORCH_CACHE_DIR}/inductor}"
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TORCH_CACHE_DIR}/triton}"

# AMD の GPU を Windows の WSL2(Docker Desktop)から使う場合: /dev/kfd が無く、/dev/dxg 経由になる(docs/gpu.md)。
#   - HSA_ENABLE_DXG_DETECTION=1: ROCm 7.2 の実行環境に、librocdxg(イメージに同梱)で GPU を探させる
#   - ROCPROFILER_REGISTER_ENABLED=0: PyTorch に同梱の rocprofiler-sdk が、WSL2 に無い KFD の情報(/sys/class/kfd)を読もうとして
#     プロセスごと異常終了するのを防ぐ(実測)。プロファイラを使わないため、推論には影響しない
#   - libdxcore.so は Windows 側のドライバの一部のため同梱できない。-v /usr/lib/wsl:/usr/lib/wsl:ro で渡してもらう
if [ "${VARIANT:-}" = "rocm" ] && [ -e /dev/dxg ] && [ ! -e /dev/kfd ]; then
  export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
  export ROCPROFILER_REGISTER_ENABLED="${ROCPROFILER_REGISTER_ENABLED:-0}"
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  if [ -e /usr/lib/wsl/lib/libdxcore.so ]; then
    echo "[mediasearch] WSL2 の GPU(/dev/dxg)を使います"
  else
    echo "[mediasearch] 警告: /dev/dxg はありますが /usr/lib/wsl/lib/libdxcore.so がありません。-v /usr/lib/wsl:/usr/lib/wsl:ro を付けて起動してください(docs/gpu.md)"
  fi
fi

# AMD の GPU では、PyTorch の高速な注意機構(Flash / Mem Efficient。AOTriton)が、Radeon(RDNA3 / RDNA4)では「実験的」として
# 無効になっており、遅い標準の計算に切り替わる。画像エンコーダの注意機構が 1 窓の時間の大半を占めていた(RX 9060 XT で
# 1 窓 1.03 秒 → 有効にすると 0.26 秒。CPU 版との類似度 0.9999 以上で変わらず。docs/gpu.md)。無効にする場合は 0 を指定する
if [ "${VARIANT:-}" = "rocm" ]; then
  export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
fi

# GPU 版で同時に取り込む(INGEST_WORKERS が 2 以上)場合は、C のメモリ管理(glibc)がスレッドごとに作る領域(アリーナ)を
# 2 つまでにする。既定では CPU の数の 8 倍まで作り、ファイルごとのスレッド(復号・前処理・推論)が返したメモリが各領域に残って、
# 同時数に比例して増えていた(RTX 3060・6 秒窓・8 本同時で、上限 8GB のコンテナが 3 回中 2 回止まった → 最大 4.6GB。#26)。
# 1 本ずつ(既定)では、取り込みが約 2.5% 遅くなり(47.3 → 48.5 秒)、メモリも少ないため変えない。
# CPU 版は、CPU の推論への影響を確かめていないため変えない。環境変数 MALLOC_ARENA_MAX を指定すれば、その値を使う
case "${VARIANT:-}" in
  cuda|rocm|intel)
    if [ "${INGEST_WORKERS:-1}" -ge 2 ] 2>/dev/null; then
      export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
    fi
    ;;
esac

set -- uvicorn --factory mediasearch.main:create_app \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --log-level "$(echo "${LOG_LEVEL:-info}" | tr 'A-Z' 'a-z')"

PUID="${PUID:-1000}"
PGID="${PGID:-$PUID}"
if [ "$(id -u)" != "0" ] || [ "$PUID" = "0" ]; then
  [ "$(id -u)" = "0" ] && echo "[mediasearch] PUID=0 のため root のまま動かします"
  exec "$@"
fi

# データ置き場: 所有者が違うものだけを変更する(以前の版で root が作ったファイルの引き継ぎ。2 回目以降はほぼ何もしない)
mkdir -p "$DATA_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
if ! find "$DATA_DIR" \( ! -user "$PUID" -o ! -group "$PGID" \) -exec chown "$PUID:$PGID" {} + 2>/dev/null; then
  echo "[mediasearch] 警告: ${DATA_DIR} の所有者を変更できないファイルがあります(読み取り専用のマウントなど)"
fi
chown "$PUID:$PGID" "$TORCH_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" 2>/dev/null || true

# GPU のデバイスファイル(Intel / AMD の /dev/dri、AMD の /dev/kfd)のグループを引き継ぐ。
# ホストのグループ番号はコンテナ内の video / render と一致しないことがあるため、実際のファイルから調べる。
# --group-add で渡されたグループ(root のときの補助グループ)も引き継ぐ
groups=""
for g in $(id -G) $(stat -c %g /dev/dri/* /dev/kfd 2>/dev/null); do
  [ "$g" = "0" ] && continue
  case ",$groups," in *",$g,"*) ;; *) groups="${groups:+$groups,}$g" ;; esac
done

# PyTorch などが作業用のキャッシュを書き込むホーム
export HOME=/home/mediasearch
mkdir -p "$HOME" && chown "$PUID:$PGID" "$HOME"

echo "[mediasearch] 一般ユーザー(uid=${PUID} gid=${PGID}${groups:+ 補助グループ=${groups}})に切り替えて起動します"
# --no-new-privs: 切り替えた後に、setuid のプログラムなどで権限を取り戻せないようにする
if [ -n "$groups" ]; then
  exec setpriv --reuid="$PUID" --regid="$PGID" --groups="$groups" --no-new-privs -- "$@"
fi
exec setpriv --reuid="$PUID" --regid="$PGID" --clear-groups --no-new-privs -- "$@"
