#!/bin/bash
# ===============================================================
# Hermès Invest — Autonomous Daily Trading Script
# ===============================================================
# Runs via macOS system crontab (NOT Hermès cron).
# No agent interaction. Fully autonomous.
#
# HK Market Hours (HKT = UTC+8):
#   Pre-market:  09:00-09:30  (analysis)
#   Market open: 09:30-16:00  (trading)
#   Post-market: 16:00-17:00  (P&L report)
#
# Usage:
#   # Manual run
#   bash scripts/auto_trade.sh
#
#   # Cron entries (HKT = UTC+8):
#   # Pre-market 09:30 HKT = 01:30 UTC
#   30 1 * * 1-5 /path/to/scripts/auto_trade.sh pre
#   # Intraday every 30m, 09:30-16:00 HKT = 01:30-08:00 UTC
#   */30 2-7 * * 1-5 /path/to/scripts/auto_trade.sh intraday
#   0 8 * * 1-5 /path/to/scripts/auto_trade.sh intraday  # 16:00 HKT
#   # Post-market 16:30 HKT = 08:30 UTC
#   30 8 * * 1-5 /path/to/scripts/auto_trade.sh post
# ===============================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="/usr/bin/python3"
PIPELINE="$PROJECT_DIR/pipeline.py"
REPORT_DIR="$PROJECT_DIR/reports/daily"
LOG_DIR="$PROJECT_DIR/logs/daily"
TIMESTAMP=$(date '+%Y-%m-%d_%H%M%S')

mkdir -p "$REPORT_DIR" "$LOG_DIR"

MODE="${1:-full}"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

case "$MODE" in
    pre)
        # ── Pre-market 09:30 HKT — Signal Analysis ──
        log "📊 PRE-MARKET: Running signal analysis..."
        cd "$PROJECT_DIR"
        $PYTHON "$PIPELINE" --step analyze > "$LOG_DIR/analyze_$TIMESTAMP.log" 2>&1
        cp "$LOG_DIR/analyze_$TIMESTAMP.log" "$REPORT_DIR/analyze_latest.log"
        log "✅ Pre-market analysis done → $REPORT_DIR/analyze_latest.log"
        ;;

    intraday)
        # ── Intraday every 30m — Signal Check + Backtest ──
        log "🔄 INTRADAY: Running backtest signals..."
        cd "$PROJECT_DIR"
        $PYTHON "$PIPELINE" --step backtest > "$LOG_DIR/backtest_$TIMESTAMP.log" 2>&1
        cp "$LOG_DIR/backtest_$TIMESTAMP.log" "$REPORT_DIR/backtest_latest.log"
        log "✅ Intraday backtest done → $REPORT_DIR/backtest_latest.log"
        ;;

    post)
        # ── Post-market 16:30 HKT — Full Pipeline + Report ──
        log "📈 POST-MARKET: Running full report..."
        cd "$PROJECT_DIR"
        $PYTHON "$PIPELINE" --step report > "$LOG_DIR/report_$TIMESTAMP.log" 2>&1
        cp "$LOG_DIR/report_$TIMESTAMP.log" "$REPORT_DIR/report_latest.log"

        # Also run collection if possible
        $PYTHON "$PIPELINE" --step collect >> "$LOG_DIR/collect_$TIMESTAMP.log" 2>&1 || true
        log "✅ Post-market report done → $REPORT_DIR/report_latest.log"

        # Generate summary for Hermès to read
        {
            echo "=== Hermès Invest Daily Summary ==="
            echo "Date: $(date '+%Y-%m-%d')"
            echo "Mode: post-market"
            echo "Last report: $REPORT_DIR/report_latest.log"
            echo "=== End ==="
        } > "$REPORT_DIR/summary_$(date '+%Y-%m-%d').txt"
        ;;

    full)
        # ── Full run (manual use) ──
        log "🚀 Running full pipeline (all steps)..."
        cd "$PROJECT_DIR"
        $PYTHON "$PIPELINE" > "$LOG_DIR/full_$TIMESTAMP.log" 2>&1
        cp "$LOG_DIR/full_$TIMESTAMP.log" "$REPORT_DIR/full_latest.log"
        log "✅ Full pipeline done → $REPORT_DIR/full_latest.log"
        ;;
esac
