# 要問但丁老師的參數清單

> 這份檔案由 `export_pending_questions.py` 從 `sop_rules.yaml` 的 `entry_rules` 區塊自動生成，**不要手改**——老師回答後請填進 `sop_rules.yaml`（把該參數的 `value` 填上、移除 `status: pending` 與 `todo`），再重跑一次這支程式。

規則來源是老師說明的整理，**尚待逐條對原文**。只要底下還有任何一個
參數沒填，對應規則就不產生試單/加碼訊號（Dashboard 會顯示缺哪幾個）。

## 試單（第一次進場）（還缺 7 項）

- **crash_definition**
  - 「急殺超跌」怎麼判定？自近期高點回落幾%＋觀察期間幾個交易日，還是用別的條件（連續長黑根數／跌破N日新低／乖離率超過門檻）？

- **flatten_slope_threshold**
  - 均線「由陡降轉為平緩」的斜率門檻是多少？（要可量化：角度，或每根K棒的均線變化率%）

- **flatten_slope_lookback_bars**
  - 判斷轉平緩要比較幾根K棒前的均線值？（既有 indicators.ma_slope.lookback = 3，可能沿用，但老師沒確認）

- **stand_above_20ma**
  - 「開始嘗試站穩20MA」的認定標準？要幾根收盤在20MA之上，還是「收上去之後回測不破」？回測不破的容忍度是多少%？

- **timeframes.short_term_account**
  - 短線帳戶的試單要看哪些週期？（中長天期看哪一條、短週期看哪一條）

- **timeframes.swing_account**
  - 波段帳戶的試單要看哪些週期？

- **failure_exit**
  - 打底失敗、再度破低時，試單部位怎麼出場？停損價設在哪（前低下方幾%／跌破哪條均線／固定虧損%）？是一次全出還是分批？

## 加碼（還缺 6 項）

- **first_gen_ma**
  - 「第一代均線」指的是哪一條？各週期分別是哪一條（日線是35MA嗎？60分是60MA還是240MA？）

- **slope_up_threshold**
  - 「斜率明確向上」的門檻是多少？（跟 trial.flatten_slope_threshold 同一個問題的另一端：現有 ma_slope() 只有上揚/下彎/走平三態，沒有「明確」的程度判斷）

- **slope_up_lookback_bars**
  - 判斷斜率向上要比較幾根K棒前的均線值？（既有 indicators.ma_slope.lookback = 3，可能沿用，未確認）

- **pullback_tolerance**
  - 價格離均線多近才算「拉回測試」？用百分比（例如最低價在均線±X%以內）還是要求實際觸及/跌破後收回？

- **pullback_ma_list**
  - 拉回測試的均線清單「5MA、20MA、35MA、60MA」在各週期分別對應哪幾條？（60分線目前沒有35MA、5分線目前沒有5MA/35MA/60MA，見 stock_core.TIMEFRAME_MA_PERIODS；要套用就得先確認是改週期還是改均線清單）

- **re_strengthen**
  - 「再度轉強」怎麼認定？收紅K／站回5MA／指標配合（哪個指標、什麼條件）／還是要突破拉回前的高點？

## 部位比例（還缺 3 項）

- **trial_pct**
  - 試單進多少部位？（佔帳戶淨值的%）

- **add_pct**
  - 每次加碼加多少部位？（佔帳戶淨值的%）

- **max_adds**
  - 最多加碼幾次？（要能讓 trial_pct + add_pct × max_adds ≤ 帳戶單檔上限20%）

## 均線命名對應（還缺 1 項）

- **teacher_label_to_program**
  - 圖上的均線名稱跟本程式均線的對應關係。老師軟體顯示35T、使用者軟體顯示60T，兩者是不是同一條、怎麼換算待確認。

---

**合計還缺 17 項。**

## 另外要一起確認的：平台優先 vs 均線裁決權

老師的加碼說明是「均線還往下壓就一律不加碼」，而 SOP 的左側平台
是「底不破不能砍單」。這兩句在「價格守住平台、但均線斜率向下」的
日子會打架。目前程式照老師這段說明讓**均線否決加碼**，並把每個
打架的案例記進 `data/sop_rule_conflicts.csv`，不自行決定優先順序。

目前還沒有紀錄（排程每天收盤後才會寫入，見 sop_rule_conflicts.py）。

要問的是：這類情況應該以平台為準（底不破就可以加碼）還是以均線為準
（均線沒轉向就不加碼）？

