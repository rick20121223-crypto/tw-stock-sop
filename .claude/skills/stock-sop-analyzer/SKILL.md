---
name: stock-sop-analyzer
description: 在本 repo 判讀個股「買進／加碼／賣出減碼／觀望」時使用。使用者貼K線截圖、手打指標數值、問「2330能不能買」「這檔要不要加碼」「該不該賣」「幫我看一下這張圖」，或要你套但丁老師四關價／均線／MACD／OBV-BBI多週期協同分析法時觸發。本技能的職責是把判讀導回 repo 既有引擎，而不是憑記憶中的門檻自己判。
---

# 個股 SOP 判讀（以 repo 引擎為準）

## 唯一真實來源

判讀邏輯與門檻只存在兩個地方，不存在第三份：

- [sop_rules.yaml](../../../sop_rules.yaml) — 所有條件與門檻值
- [sop_decision.py](../../../sop_decision.py) — 規則實作（`evaluate_timeframe` / `combine_timeframes` / `classify_final`）

**不要在這份檔案裡複寫任何門檻數值。** 一旦複寫，它就成為第二份真相，調完 yaml 後這裡會悄悄過期——那正是本技能要消滅的問題。

claude.ai 帳號端另有一份同名 skill（chat 環境沒有 repo、跑不了引擎，不能刪），它的正式內容與維護方式見 [docs/claude_ai_skill_stock_sop.md](../../../docs/claude_ai_skill_stock_sop.md)。那份靠抓本 repo 的 public raw URL 取得門檻，同樣不複寫數值。

## 首選：直接跑引擎

```bash
python3 multi_timeframe_check.py <股票代碼> TW "$FINMIND_TOKEN" "$FUGLE_API_KEY"
```

市場參數可為 `TW` / `INDEX` / `US`。輸出為「最終建議」＋各週期（日／週／60分／5分）的結論、信心、理由、但書。

這條路徑與每天台灣時間 06:00 由 [.github/workflows/notify.yml](../../../.github/workflows/notify.yml) 觸發的 `notify_email.py` 走同一組 `full_check` + `classify_final`。**只要能跑，就跑它，不要手動判讀。**

### 本機 token 與週期殘缺（必讀）

token 是 GitHub Actions 的 secrets，本機通常沒有（`.streamlit/secrets.toml` 裡那兩個值是空的）。沒 token 時引擎**不會報錯，但會安靜降級**：

- 日線／週線 — 照樣跑得出來（FinMind 免費額度）
- 60分／5分 — 整段跳過（Fugle 需要 key，`full_check` 內 `except Exception: pass`）

所以本機跑出來的「最終建議」是**只看日＋週**的結論，與每天那封信（四週期整合）可能不同方向。拿本機結果回答時必須講明跑到哪些週期、缺哪些。要完整對齊就先設好 `FINMIND_TOKEN` / `FUGLE_API_KEY`，或直接看當天那封信／該次 Actions run 的輸出。

一次要篩一整份候選名單時改用 `python3 watchlist_sop_check.py`（讀 `FINMIND_TOKEN` / `FUGLE_API_KEY` 環境變數）。

## 退路：拿不到資料時

使用者只貼截圖、或 API token 不可用而跑不了引擎時：

1. 先 `grep` [sop_rules.yaml](../../../sop_rules.yaml) 把相關指標區塊的**當前**門檻讀出來（例如 `grep -n "cci" -A 20 sop_rules.yaml`），依它判讀。
2. 回答時必須註明：**門檻取自 sop_rules.yaml，未經引擎驗算**——這是手動判讀，信心層級低於引擎輸出。
3. 不要用記憶中的門檻。這個 repo 的門檻一直在調（CCI confirm bars、triple dead cross veto、volume bear confirm MA gate 等），記憶必然過期。

## 輸出

結論限這四類，對齊 `sop_decision.classify_final`：

**買進** ／ **加碼** ／ **賣出減碼** ／ **觀望**

並附上依據的週期與指標。引擎跑得出來時，直接引用它的「理由」與「但書」，不要改寫或加油添醋。
