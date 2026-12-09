#!/bin/bash
# SessionStart hook：開工時自動跟 origin/main 同步。
#
# 背景：GitHub Actions 每天往 main 推「更新SOP訊號狀態（自動）」這類資料
# commit（只動 data/），而本地做的是規則/程式改動，兩邊幾乎不重疊，所以
# rebase 通常是乾淨的。連續幾天沒拉就會分岔（2026-12-09曾分岔到 origin
# 領先15、本地領先9）。
#
# 安全設計：
#   - 只在 main 分支上動作，其他分支一律略過。
#   - --autostash 讓未提交的改動自動收起再放回。
#   - 真的衝突就 git rebase --abort 整段還原，不留 mid-rebase 狀態。
#   - 任何情況都 exit 0，不讓同步失敗擋住 session 開始。
#   - 不 push。推上去永遠是手動決定。
set -uo pipefail

REPO="/Users/rick/Documents/股票"
cd "$REPO" 2>/dev/null || exit 0

emit() {
  python3 -c 'import json,sys; m=sys.argv[1]; print(json.dumps({"systemMessage":m,"hookSpecificOutput":{"hookEventName":"SessionStart","additionalContext":m}}))' "$1"
  exit 0
}

branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || exit 0
[ "$branch" = "main" ] || emit "git：目前在 $branch 分支（不是 main），略過自動同步。"

before=$(git rev-parse --short HEAD)

if ! out=$(git fetch -q origin 2>&1); then
  emit "git fetch 失敗（離線？），略過同步：${out:-無錯誤訊息}"
fi

if ! out=$(git pull -q --rebase --autostash origin main 2>&1); then
  git rebase --abort 2>/dev/null
  emit "⚠️ git pull --rebase 失敗，已自動 abort 還原到 $before。原因：${out:-無錯誤訊息}"
fi

after=$(git rev-parse --short HEAD)
ahead=$(git rev-list --count origin/main..HEAD)
if [ "$before" = "$after" ]; then
  emit "git：已與 origin/main 同步，無變化（HEAD $after，本地領先 $ahead 個未推送 commit）。"
fi
emit "git：已 rebase 到 origin/main（$before → $after，本地領先 $ahead 個未推送 commit，尚未 push）。"
