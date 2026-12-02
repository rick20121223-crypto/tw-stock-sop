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

改動這份檔案後，要手動到 claude.ai → Settings → Capabilities/Skills 把
`stock-sop-analyzer` 的內容換成下面分隔線以下的全文。沒有任何機制會自動
同步，這是已知的手動步驟。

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
