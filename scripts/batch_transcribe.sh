#!/usr/bin/env bash
# =============================================================================
# 批量转录脚本：逐集独立进程循环
#
# 规则更新 2026-12-22（纯 ONNX + Qwen3-ASR 0.6B INT8）：
#   1. 批量多集转录 = bash 循环逐集独立进程，每集退出即彻底释放内存。
#   2. 集前检查可用内存 ≥ MIN_MEM_GB（默认 2），不足则等待回收。
#   3. handoff 缓存命中自动跳过 → 幂等可断点续跑。
#   4. rc=$? 紧跟命令捕获退出码（勿用 $(date) 等命令替换吞掉）。
#
# 用法:
#   bash scripts/batch_transcribe.sh <url1> <url2> ...        # 直接给链接
#   bash scripts/batch_transcribe.sh -f urls.txt              # 每行一个链接
#   bash scripts/batch_transcribe.sh -l <logfile> -f urls.txt # 自定义日志
#   XIESHENG_PYTHON=python bash scripts/batch_transcribe.sh ...  # 覆盖解释器
# 环境变量: MIN_MEM_GB（默认 2）、WAIT_SECS（集间等待秒数，默认 5）、XIESHENG_EXTRA_ARGS（透传给 src.main 的额外参数）
# =============================================================================
set -u

# ---- 默认解释器：项目唯一正确环境（系统 Python 3.11，见 README）------------
PY="${XIESHENG_PYTHON:-D:/Python311/python.exe}"
# 纯 ONNX 栈峰值内存远低于旧 PyTorch 栈；默认门槛 2GB 保障安全
MIN_MEM_GB="${MIN_MEM_GB:-2}"
WAIT_SECS="${WAIT_SECS:-5}"
XIESHENG_EXTRA_ARGS="${XIESHENG_EXTRA_ARGS:-}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

# ---- 收集 URLs（-f 文件每行一个；其余为位置参数）---------------------------
URLS=()
LOG=""
while [ $# -gt 0 ]; do
    case "$1" in
        -f|--file) [ $# -ge 2 ] || usage; shift
            while IFS= read -r line; do
                line="${line%%[[:space:]]*}"
                [ -n "$line" ] && URLS+=("$line")
            done < "$1" ;;
        -l|--log) [ $# -ge 2 ] || usage; shift; LOG="$1" ;;
        -h|--help) usage ;;
        *) URLS+=("$1") ;;
    esac
    shift
done
[ ${#URLS[@]} -ge 1 ] || usage

# 去重保序
declare -A seen
UNIQ=()
for u in "${URLS[@]}"; do
    if [ -z "${seen[$u]:-}" ]; then seen[$u]=1; UNIQ+=("$u"); fi
done

[ -n "$LOG" ] || LOG="$ROOT/output/_batch_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$LOG")"

# ---- 批次留档：本批 URL 写进 manifest，校订范围以此为准（见 AGENTS.md §批次范围）----
BATCH_ID="$(basename "$LOG" .log | sed 's/^_batch_//')"
"$PY" scripts/oneoff/batch_manifest.py --new "${UNIQ[@]}" --id "$BATCH_ID" --log "$LOG" \
    || echo "[WARN] 批次清单建档失败（不影响转录，但校订范围请手动 --from-log 补录）"

# ---- 可用物理内存（GB，整数）------------------------------------------------
mem_gb() {
    "$PY" -c "
import ctypes
class M(ctypes.Structure):
    _fields_=[('l',ctypes.c_ulong),('load',ctypes.c_ulong),('tp',ctypes.c_ulonglong),
              ('ap',ctypes.c_ulonglong),('tpf',ctypes.c_ulonglong),('apf',ctypes.c_ulonglong),
              ('tv',ctypes.c_ulonglong),('av',ctypes.c_ulonglong),('aev',ctypes.c_ulonglong)]
m=M(); m.l=ctypes.sizeof(M)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
print(max(0, int(m.ap/2**30)))
" 2>/dev/null || echo 99
}

wait_mem() {
    local waited=0
    while [ "$(mem_gb)" -lt "$MIN_MEM_GB" ]; do
        if [ "$waited" -ge 600 ]; then
            echo "[WARN] 等内存回收超 600s 仍 <${MIN_MEM_GB}GB，继续（风险自担）" | tee -a "$LOG"
            return
        fi
        echo "[INFO] $(date +%H:%M:%S) 可用内存 <${MIN_MEM_GB}GB（现 $(mem_gb)GB），等 30s..." | tee -a "$LOG"
        sleep 30; waited=$((waited+30))
    done
}

# ---- 逐集独立进程循环 --------------------------------------------------------
echo "==== $(date '+%F %T') 批量转录启动：${#UNIQ[@]} 集（逐集独立进程，jobs 1/集）====" | tee -a "$LOG"
echo "==== 日志: $LOG ====" | tee -a "$LOG"
echo "==== 解释器: $PY ====" | tee -a "$LOG"

OK=0; FAILED=0
declare -a FAIL_LIST

for u in "${UNIQ[@]}"; do
    eid="${u##*/}"
    echo "########## $(date +%H:%M:%S) 开始: $eid ##########" >> "$LOG"
    wait_mem
    # shellcheck disable=SC2086
    ( cd "$ROOT" && "$PY" -m src.main --llm-mode session --jobs 1 $XIESHENG_EXTRA_ARGS "$u" ) >> "$LOG" 2>&1
    rc=$?
    echo "########## $(date +%H:%M:%S) 结束 exit=${rc} ##########" >> "$LOG"
    if [ "$rc" -eq 0 ]; then
        OK=$((OK+1))
    else
        FAILED=$((FAILED+1)); FAIL_LIST+=("$u")
        echo "[FAIL] exit=${rc} $eid （$(date +%H:%M:%S)）" | tee -a "$LOG"
    fi
    # 进程退出后等内存归还再跑下一集
    sleep "$WAIT_SECS"
done

# ---- 回填产物路径到 manifest，校订时即可按批次取集 --------------------------
"$PY" scripts/oneoff/batch_manifest.py --finalize --id "$BATCH_ID" --log "$LOG" \
    || echo "[WARN] 批次清单回填失败" | tee -a "$LOG"

echo "==== $(date '+%F %T') 结束：成功 $OK / 失败 $FAILED / 共 ${#UNIQ[@]} ====" | tee -a "$LOG"
if [ "$FAILED" -gt 0 ]; then
    echo "-- 失败清单（重跑本脚本同命令即自动续跑失败集）--" | tee -a "$LOG"
    for u in "${FAIL_LIST[@]}"; do printf '%s\n' "$u" | tee -a "$LOG"; done
    exit 1
fi
echo "-- 全部成功。后续：python -m src.processor.finish_phase_b --all --"
exit 0
