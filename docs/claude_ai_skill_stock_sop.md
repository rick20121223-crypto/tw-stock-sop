# claude.ai 帳號端 skill「stock-sop-analyzer」的正式內容

這份檔案是**給 claude.ai 帳號端 skill 用的文字**，不是 Claude Code 會載入的
skill（Code 用的是 `.claude/skills/stock-sop-analyzer/SKILL.md`）。

## 為什麼要兩份

兩邊能力不同，不是版本新舊的問題：

| 執行環境 | 能跑引擎？ |
|---|---|
| Claude Code（在本 repo 目錄） | ✅ 可直接跑 `multi_timeframe_check.py`，與每日通知信同一組程式 |
| claude.ai chat（網頁/手機） | ❌ 沒有 repo、沒有 Python、沒有 FinMind/Fugle 金鑰 |

所以帳號端那份不能刪（刪掉 chat 就完全沒有覆蓋），也不能叫它去讀本機
`sop_rules.yaml`（它讀不到檔案系統）。折衷是讓它去抓本 repo 的 public raw
URL，門檻仍然只有一份真相。

## 維護方式

門檻**只**存在 `sop_rules.yaml` 與 `sop_decision.py`。這份檔案與帳號端 skill
都不得複寫任何門檻數值。改規則時只改 yaml，兩邊自動跟上（帳號端靠抓取、
Code 端靠執行）。

改動這份檔案後，要手動把 claude.ai 帳號端 `stock-sop-analyzer` 的內容換成
下面 ==== 以下的全文，**含開頭的 `---` YAML frontmatter 圍欄**——缺了它
skill 不一定會報錯，只會安靜地不觸發。沒有任何機制會自動同步，這是已知的
手動步驟，操作步驟見下節。

## 怎麼更新帳號端那份（Claude in Chrome 操作步驟）

2026-12-03 實際跑過一次（v5 → v6）的流程與踩到的坑。前提：使用者的 Chrome
開著且擴充功能已連線；先讀 `anthropic-skills:chrome-browser` skill。

1. `tabs_context_mcp` → `tabs_create_mcp` 開新分頁，導到
   `https://claude.ai/settings/capabilities`（會被導向 `/new#settings/...`，
   設定對話框會開起來）。
2. 在設定的搜尋框輸入 **`Skills`**（英文）。搜「技能」會回「沒有符合的設定」
   ——這個項目沒有中文索引。結果會出現「外掛程式 › Skills」。
3. 進「外掛程式」頁 → 右上切到 **Skills** 分頁 → 點 `Stock sop analyzer`。
4. 切到 **檔案** 分頁。結構是 plugin 形狀的兩個檔：
   `.claude-plugin/plugin.json` 與 `skills/stock-sop-analyzer/SKILL.md`。
5. 按 **編輯**（不要用「⋯」選單的「上傳新版本」）。就地編輯只動 SKILL.md，
   不必重製 plugin.json，風險低很多。
6. 點左側檔案樹的 `SKILL.md`，再 `find` 出編輯器元素，`cmd+a` 全選後輸入。

   **坑一**：編輯器是 CodeMirror 的 contenteditable DIV，`form_input` 會失敗
   （`Element type "DIV" is not a supported form input`），只能用 `computer`
   的 `type`。

   **坑二**：清單（`1.` `2.` `-`）後面的換行會自動繼承縮排，下一行若是 `##`
   標題會變成清單內容。輸入標題前先 `shift+Home` 再 `Backspace` 清掉。

   實測 `「」`、`（）`、`**粗體**`、`"$FINMIND_TOKEN"` 的引號都不會被自動
   補字元破壞，但存檔前仍要驗。
7. 用 `read_page` 帶編輯器的 `ref_id` 讀回全文驗證（整份都會 render，不是
   只有可視行）。重點看 frontmatter 四行、四個粗體並排那行、含引號的指令行。
8. 按 **儲存版本** → 確認視窗會列出變更檔案與增刪行數。
   **確認只有 `skills/stock-sop-analyzer/SKILL.md`**，plugin.json 不該出現。
9. 存檔後切到 **總覽** 分頁，確認描述已換成新的——這代表 YAML frontmatter
   被正確解析。沒換就是 frontmatter 壞了。
10. `tabs_close_mcp` 關掉自己開的分頁。

安全網：舊版本保留在版本下拉選單（例：存成 v6 後 v5 仍在），可回滾。新版本
要先通過 claude.ai 的安全性掃描才會啟用，存完不會立刻生效。

====

---
name: stock-sop-analyzer
description: 判讀個股「買進／加碼／賣出減碼／觀望」時使用。使用者貼K線截圖、手打指標數值、問「2330能不能買」「這檔要不要加碼」「該不該賣」「幫我看一下這張圖」，或要你套但丁老師四關價／均線／MACD／OBV-BBI多週期協同分析法時觸發。
---

# 個股 SOP 判讀（chat 版，無引擎）

## 判讀前必做

先抓這份規則檔，依它的門檻判讀：

https://raw.githubusercontent.com/rick20121223-crypto/tw-stock-sop/main/sop_rules.yaml

**不要憑記憶中的門檻判讀。** 這個 repo 的門檻一直在調（CCI confirm bars、
triple dead cross veto、volume bear confirm MA gate、kd365 等），記憶必然
過期。抓不到檔案就直接說抓不到，不要自己補。

## 輸出

結論限這四類，與線上引擎的 `classify_final` 對齊：

**買進** ／ **加碼** ／ **賣出減碼** ／ **觀望**

附上依據的週期與指標。

## 必須聲明的限制

每次回答都要講明這三點，不可省略：

1. **這是手判，未經引擎驗算。** 權威結論來自 repo 的
   `multi_timeframe_check.py`（每日通知信用的同一組程式），chat 環境跑不了。
2. **只到日／週級別。** 60分／5分需要 Fugle 金鑰與歷史分K，chat 拿不到；
   線上判讀含這兩個週期，可能因此與手判結論不同方向。
3. **信與 chat 的資料基準不同。** 通知信釘在「最後一個已收完的盤」，截圖
   則是使用者截圖當下的狀態。

## 要權威結論時

叫使用者改用下列任一方式，不要用手判結果代替：

- 看當天那封通知信（標頭有「資料基準 ⋯｜執行 ⋯」可核對是哪個盤）
- 在 repo 目錄用 Claude Code 跑：
  `python3 multi_timeframe_check.py <代碼> TW "$FINMIND_TOKEN" "$FUGLE_API_KEY"`
