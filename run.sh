#!/usr/bin/env bash
# run.sh — Process all CCTV clips and ingest into the Store Intelligence API
#
# Supports 4 camera types:
#   --entry-clip    Entry/exit camera (CAM_ENTRY_01)
#   --zone-clips    Zone cameras (CAM_FLOOR_02, CAM_FLOOR_02B) — space separated
#   --billing-clip  Billing area camera (CAM_BILLING_03)
#
# Usage:
#   ./run.sh \
#     --entry-clip  clips/CAM_1_-_entry.mp4 \
#     --zone-clips  clips/CAM_2_-_zone.mp4 clips/CAM_3_-_zone.mp4 \
#     --billing-clip clips/CAM_4_-_billing.mp4
#
#   ./run.sh --demo     # Replay sample_events.jsonl (no clips needed)
#   ./run.sh --dry-run  # Generate events, don't ingest

set -euo pipefail

STORE_ID="${STORE_ID:-ST1008}"
API_URL="${API_URL:-http://localhost:8000}"
CLIP_START="${CLIP_START:-2026-04-10T14:00:00Z}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
LAYOUT="${LAYOUT:-configs/store_layout.json}"
FRAME_SKIP="${FRAME_SKIP:-2}"
ENTRY_CLIP=""
BILLING_CLIP=""
ZONE_CLIPS=()
DRY_RUN=false
DEMO=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --entry-clip)   ENTRY_CLIP="$2"; shift 2 ;;
        --billing-clip) BILLING_CLIP="$2"; shift 2 ;;
        --zone-clips)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                ZONE_CLIPS+=("$1"); shift
            done ;;
        --store-id)    STORE_ID="$2"; shift 2 ;;
        --api-url)     API_URL="$2"; shift 2 ;;
        --clip-start)  CLIP_START="$2"; shift 2 ;;
        --output-dir)  OUTPUT_DIR="$2"; shift 2 ;;
        --frame-skip)  FRAME_SKIP="$2"; shift 2 ;;
        --dry-run)     DRY_RUN=true; shift ;;
        --demo)        DEMO=true; shift ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

echo "════════════════════════════════════════════════════"
echo " Purplle Store Intelligence — CCTV Pipeline"
echo "════════════════════════════════════════════════════"
echo " Store   : $STORE_ID"
echo " API     : $API_URL"
echo " Start   : $CLIP_START"
echo " Output  : $OUTPUT_DIR"
echo " Dry run : $DRY_RUN"
echo "════════════════════════════════════════════════════"

# ── Demo mode (replay sample events) ─────────────────────────────────────────
if [[ "$DEMO" == "true" ]]; then
    echo "[DEMO] Replaying sample events into $API_URL ..."
    python pipeline/replay_sample.py --api-url "$API_URL"
    echo "[DEMO] Done. Open: $API_URL/dashboard"
    exit 0
fi

# ── Check API is up ───────────────────────────────────────────────────────────
if [[ "$DRY_RUN" == "false" ]]; then
    echo "[1/3] Checking API at $API_URL/health ..."
    for i in {1..12}; do
        if curl -sf "$API_URL/health" > /dev/null 2>&1; then
            echo "      ✓ API is up"
            break
        fi
        if [[ $i -eq 12 ]]; then
            echo "      ✗ API unreachable. Run: docker compose up -d api"
            exit 1
        fi
        echo "      Waiting... ($i/12)"
        sleep 5
    done
fi

# ── Build python command ──────────────────────────────────────────────────────
echo "[2/3] Running detection pipeline ..."
mkdir -p "$OUTPUT_DIR"

CMD=(python pipeline/run_all_cameras.py
    --store-id    "$STORE_ID"
    --layout      "$LAYOUT"
    --clip-start  "$CLIP_START"
    --output-dir  "$OUTPUT_DIR"
    --frame-skip  "$FRAME_SKIP"
)

[[ -n "$ENTRY_CLIP" ]]   && CMD+=(--entry-clip   "$ENTRY_CLIP")
[[ -n "$BILLING_CLIP" ]] && CMD+=(--billing-clip "$BILLING_CLIP")
[[ ${#ZONE_CLIPS[@]} -gt 0 ]] && CMD+=(--zone-clips "${ZONE_CLIPS[@]}")

if [[ "$DRY_RUN" == "true" ]]; then
    CMD+=(--dry-run)
else
    CMD+=(--api-url "$API_URL")
fi

"${CMD[@]}"

# ── Summary ───────────────────────────────────────────────────────────────────
echo "[3/3] Complete"
MERGED=$(find "$OUTPUT_DIR" -name "*_all_events_merged.jsonl" 2>/dev/null | head -1)
if [[ -n "$MERGED" ]]; then
    COUNT=$(wc -l < "$MERGED")
    echo "      Merged events: $COUNT in $MERGED"
fi

if [[ "$DRY_RUN" == "false" ]]; then
    echo ""
    echo "      Metrics:   $API_URL/stores/$STORE_ID/metrics"
    echo "      Funnel:    $API_URL/stores/$STORE_ID/funnel"
    echo "      Heatmap:   $API_URL/stores/$STORE_ID/heatmap"
    echo "      Dashboard: $API_URL/dashboard"
fi
echo "Done ✓"
