# 加碼否決的跨週期重構（Phase 1：偵測＋彙整，caveat-only）— 設計文件

日期：2026-12-12
來源：使用者指定（「做加碼否決的跨週期重構」）。規則內容來自
`sop_rules.yaml` 的 `entry_rules.add_position.first_gen_ma`，其中 (a)(b)
是 2026-12-10 老師說明整理、(c) 仍 pending。本輪的四個範圍決定全部由
使用者在 brainstorming 階段拍板，見下方「使用者決定」。

## 背景

`sop_rules.yaml` 第 1399-1407 行留了一條 ⚠️⚠️ 註記，指出這不是參數問題
而是結構問題：

> 這是結構性問題，不是參數：`sop_decision.evaluate_timeframe()` 一次只吃
> 一個週期的 df，根本看不到別的週期。要實作跨週期掃描，加碼否決就不能住
> 在 `evaluate_timeframe` 裡，得往上搬到 `combine_timeframes` 或
> `multi_timeframe_check` 那一層（它們才同時拿到各週期的結果）。

老師 (a) 的核心要求（⭐⭐ 標記那條）是**跨週期、由小往大掃**：現在在看
5分或60分準備進場／搶反彈時，不能只掃當下週期，還要往上掃 60分
（60/120/240MA）與日線（20/35/60/120MA）有沒有下彎均線壓在頭上。

(b) 的判定條件：必須「均線數值 > 收盤價」**且**「斜率下彎」兩者同時成立
才構成實質壓制；判定用**收盤**，不是盤中最高價（盤中一度衝上去又收回來
仍算被壓制）。

### 目前的加碼否決（都是單週期）

| 機制 | 位置 | 行為 |
|---|---|---|
| `ma_step.key_down_penalty` (-2) | `_step2_ma()`，`sop_decision.py:428` | 生死線下彎就重扣 `ma_bias`，讓 `addon_ma_bias: 4` 的門檻過不了 |
| `watch_rules.bear_regime_fake_rally_guard` | `sop_decision.py:2366` 附近 | 生死線下彎時把加碼降級成買進，或直接降成觀望 |

兩者都只看自己那一個週期的生死線，看不到上層週期。

### 相關但不同的既有欄位

`Verdict.ma_add_conflict`（2026-12-06 新增）記錄的是「平台守住 vs 均線否決
加碼」的**衝突案例**，刻意不做優先順序判斷、只蒐集案例問老師。本次新增的
是**壓制事實的跨週期快照**，兩者性質不同，不合併。

### 技術前提已經備齊

要掃的均線欄位全部都已經算出來了（`stock_core.TIMEFRAME_MA_PERIODS`）：
日線 (5,10,20,35,60,120,240)、60分 (20,60,120,240)。日線 60MA 與 5分 60MA
是 2026-12-10 補算的，當時就是為了這類規則做前置。

## 使用者決定（brainstorming 階段拍板）

1. **行為範圍：純前置／caveat-only。** 預設不改任何結論，只掛 caveat 與
   記錄，跟 `ma_slope_state_series`、`ma_add_conflict` 同一個性質。等 (c)
   答完＋回測過再考慮開否決。
2. **掃描階層：寫成 yaml 階層表，老師沒講的留 pending。** 老師沒講到的
   三塊（週線是否進掃描範圍、看日線進場時往上掃什麼、5分自己那層掃哪些）
   一律留 pending，掃描直接略過，不自己推。
   ⚠️ 2026-12-13修正：原本只有前兩塊進了 `scan_ladder` 的 pending entry
   （"日"、"週"），第三塊「5分自己那層掃哪些」當時漏了——`scan_ladder."5分"`
   直接寫成 `status: resolved` 且 ladder 不含"5分"自己，等於把這題悄悄答成
   「不掃」，而且是悄悄答成**少掛但書**的方向，跟決定1的誠實降級精神相反。
   現在在 `overhead_ma_pressure.scan_own_timeframe_pending` 補回一條獨立的
   pending 記錄這題，不改 `scan_ladder."5分"` 的既有行為。

   > **2026-12-13 更新**：三塊裡有兩塊已由老師答掉（使用者提供說明）。
   > 「日線進場往上掃什麼」＝日線自身 20→35→60→120MA（10MA剔除、不設240MA）
   > ＋ 週線 5/20/35MA；「週線是不是最上層」＝是，**月線不用掃**（「日線其實
   > 就是決定的線」）。`scan_ladder` 四個 rung 因此全部 resolved。
   > 仍未答的是「5分進場要不要掃自己週期」，另外新增一題
   > 「5分/60分 進場要不要一路掃到週線」——老師兩次說明都沒把週線列進盤中
   > 進場的範圍，「由小往大掃」是否一路通到頂屬推論，不自己填。
   > ⚠️ 老師日線同週期那段還包含「往左掃平台／頸線／缺口」。**不在本規則
   > 實作**：repo 已於 Step6 用 `indicators.left_side_platform` 與 `gap_levels`
   > 偵測同一批價位且有回測，這裡只做均線，避免同一個壓力報兩遍。
3. **實作方案：方案 A。** `Verdict` 新增壓制快照欄位，combine 層做跨週期
   彙整。`evaluate_timeframe` 與 `combine_timeframes` 的簽名都不動。
4. **缺上層資料：先誠實降級，不補抓。** 不替短線進場頁加抓日線。

### 方案 A 的選擇理由（以及為什麼不選 B/C）

全 repo 約 40 個檔案呼叫 `evaluate_timeframe` / `combine_timeframes`
（含 tests、backtest 腳本、`pages/`、`notify_email.py`、diagnose 腳本），
改簽名的成本極高。

- **方案 B**（`combine_timeframes(verdicts, dataframes=None)` 收 df 自己
  重算）被否決：那 40 個呼叫檔都要評估，而且跟
  `multi_timeframe_check.full_check(include_dataframes=False)` 刻意的記憶體
  考量直接衝突——跑整份清單 40 幾檔時不想把各週期 DataFrame 全帶在記憶體。
- **方案 C**（獨立 `add_veto.py`，由 full_check／頁面層在 combine 之後
  補掛）被否決：判讀邏輯會散到兩個檔案，而且之後要升級成真正的否決時還得
  再搬一次家進 combine——等於 yaml 那條 ⚠️⚠️ 根本沒解掉。
- **方案 A** 簽名不動（40 個呼叫檔零改動）、沿用「Verdict 帶結構化欄位 →
  combine 彙整」已經建立的模式（`ma_add_conflict`、`suggested_exposure`），
  而且邏輯一開始就住在 combine 裡，升級時不用搬家。

方案 A 的已知限制：**只看得到被丟進 `verdicts` 的週期。**
`pages/1_短線進場.py` 只抓 60分/5分（`pages/1_短線進場.py:106-115`），
完全沒有日線——而那正是老師這條規則最適用的情境。依決定 4，這一輪用誠實
降級處理（明寫無法驗證），不補抓。

## 範圍

### ① yaml：`entry_rules.add_position.overhead_ma_pressure`

放在 `add_position` 底下，因為這就是 `first_gen_ma` 條件②的實作。

```yaml
overhead_ma_pressure:
  enabled: true              # caveat-only 偵測的獨立開關
  veto_mode: "caveat_only"   # caveat_only ／ downgrade（downgrade 本輪不實作）
  require_above_close: true  # (b)：均線值 > 收盤
  require_slope_down: true   # (b)：且斜率下彎
  scan_ladder:
    "5分":  {value: {"60分": [60,120,240], "日": [20,35,60,120]}, status: resolved}
    "60分": {value: {"60分": [60,120,240], "日": [20,35,60,120]}, status: resolved}
    "日":
      value: null
      status: pending
      todo: "問老師：看日線進場時要往上掃哪個週期／哪些均線？週線 MA20/35？
             (a) 只講了「看5分或60分準備進場」的情形，沒講日線。"
    "週":
      value: null
      status: pending
      todo: "問老師：週線是不是最上層（沒有更上層可掃）？(a) 完全沒提到週線。"
```

均線清單直接取 2026-12-10 老師說明整理 ⭐⭐ 那段跨週期的敘述。兩個差異照抄
那段敘述、不自己調和，但要在 yaml 註解裡記明：

- (a) 的通用清單裡 60分 另含 20MA（「60分 掃 20／60／120／240MA」），而
  ⭐⭐ 那句跨週期的版本沒有 20MA。本實作取 ⭐⭐ 的版本，因為這條規則就是
  跨週期掃描。
- 60分 的 ladder 裡含 60分自己。對 60分進場而言那是**同週期**掃描、不是
  跨週期，但老師那句把 60分 與日線並列為兩個掃描目標，所以照列。
- 老師明確排除的不要加回去：60分**不設 35MA**、日線**不設 240MA**。

pending 的 ladder 項目會被 `collect_pending_entry_params("add_position")`
遞迴掃到、進 Dashboard 的「缺參數」清單——這是正確的，它們確實是
add_position 還缺的參數。因為 `first_gen_ma` 本來就已經 pending、
`add_position` 整條規則早就不觸發，所以不會有行為變化。

⚠️ caveat-only 的偵測**不可以**被 `entry_rule_ready("add_position")` 擋住，
否則永遠不會執行。它走自己的 `enabled` 開關，這是 repo 既有慣例
（獨立開關）。

### ② 偵測層：`_detect_overhead_ma_pressure()`

```python
def _detect_overhead_ma_pressure(df, tf, latest, cfg) -> Optional[List[dict]]
```

掃該週期**所有已計算**的均線（`TIMEFRAME_MA_PERIODS[tf]`），挑出同時滿足
「均線值 > 收盤」與「斜率下彎」的，每筆回
`{ma_col, ma_value, close, gap_pct, slope}`。

`gap_pct` 定義為 `(均線值 - 收盤) / 收盤 * 100`，**正值代表均線壓在收盤
上方幾 %**。老師 (b)② 明確說沒有固定 % 門檻，所以這個數字只用來呈現
「貼近天花板」vs「均線還很遠」的差別，不拿來當判定門檻。

刻意**不在這層套 ladder**：偵測保持笨而可重用，規則住在 ladder 裡，由
combine 層過濾。斜率沿用 `ma_slope()` 與 `indicators.ma_slope.lookback`，
跟既有判斷一致。

回傳值存進 `Verdict.overhead_ma_pressure`，並且**區分 `None` 與 `[]`**：

- `None` = 沒偵測（`enabled: false`／資料不足）
- `[]` = 偵測過，確認沒有壓制

誠實降級完全靠這個區分，不能把兩者混成一個空 list。

呼叫點放在 `_detect_ma_add_conflict()` 旁邊（`sop_decision.py:2507` 附近），
conclusion 當時已經定案，不碰它。

### ③ combine 層彙整：`_cross_tf_add_pressure()`

```python
def _cross_tf_add_pressure(verdicts, cfg) -> Optional[dict]
```

這是 yaml ⚠️⚠️ 指定的落點。對每個有 ladder 設定的進場週期，往上查其他
週期的快照，依 ladder 的均線清單過濾。三種結果**分開記**，不混成一個
bool：

| 欄位 | 意義 |
|---|---|
| `pressure` | 命中的壓制均線（哪個週期、哪條線、距收盤幾%） |
| `unverified_tfs` | ladder 要掃但 `verdicts` 裡沒有的週期 → 誠實降級，明寫無法驗證 |
| `pending_tfs` | ladder 還是 pending 的週期 → 規則未定，略過 |

輸出接在 `combine_timeframes()` 結果的**新 top-level key**「跨週期加碼壓制」，
與 `各週期明細` 平行；另外把白話字串補進 `各週期明細[tf]["但書"]`。

三種情形的處理不同：

- `pressure` 非空 → 生成白話字串：「上方還有 X 條下彎均線壓著（日線 35MA
  在收盤上方 3.2%…），依但丁老師規則不加碼」
- `unverified_tfs` 非空 → **也要**生成白話字串：「本次判讀沒有 Y 週期資料，
  無法驗證上層是否有下彎均線壓制」。絕對不可以靜默當成沒壓制——靜默放行
  才是危險的那個方向。
- `pending_tfs` → 不生成使用者可見字串（那是規則未定，不是資料問題），
  只留在結構化欄位裡供日後追蹤。

**不限定結論**：即使該週期結論是觀望或賣出減碼也照記。這一輪的目的是蒐集
與透明，不是否決；等升級成 `downgrade` 時才需要限定
`conclusion in ("買進", "加碼")`。

兩個硬性約束：

- **只動 combine 自己 build 的 `detail` dict，不 mutate `Verdict.caveats`。**
  Verdict 是上游物件，從 combine 回頭改它會造成呼叫端看到的 Verdict 跟
  自己算出來的不一致。
- **`最終建議` 字串一個字都不改。** `classify_final()`
  （`sop_decision.py:2720` 附近）是純字串比對，動了它就會改變
  `signal_log.csv` 的分類。

兩個 combine 模式（`legacy` 與預設的 `day_60m_primary`）都要接到，接法
相同：在 `combine_timeframes()` 這個外層函式統一掛，不在兩個
`_combine_timeframes_*()` 內部各寫一份。

## 驗證（成功條件）

1. 新增 `test_cross_tf_add_pressure.py`：
   - 偵測矩陣：均線在收盤之上/之下 × 上揚/下彎/走平 → 只有「在上且下彎」
     才算壓制
   - 判定用收盤不用盤中高：盤中最高穿過均線、收盤仍在下方 → 仍算壓制
   - ladder 過濾：60分進場時只看 ladder 列的那幾條，老師排除的
     （60分 35MA、日線 240MA）不得出現
   - 缺上層資料 → 進 `unverified_tfs`，且**不得**被當成「沒有壓制」
   - ladder 為 pending → 進 `pending_tfs`、略過
   - `None` vs `[]` 的語意區分
2. **行為不變 regression**：同一組 verdicts 在 `enabled: true` 與 `false`
   之下，`最終建議` 必須完全相同
3. **既有測試全套通過且零修改**——這是「caveat-only」唯一站得住腳的證據
4. 拿兩三檔真實股票跑 `multi_timeframe_check.py` 目視輸出合理

## 明確不在本輪範圍

- **`veto_mode: "downgrade"` 的實際降級邏輯**：(c) 還 pending，且沒有任何
  回測證據。本輪只留開關位置與 yaml 註解，不寫實作。
- **`first_gen_ma` 條件①**（各週期的多空線是哪一條）：(c) pending，
  60分已定 20MA，日/週/5分不自己推。
- **替 `pages/1_短線進場.py` 補抓日線，以及讓那個頁面渲染這條規則的但書**：
  依決定 4，補抓日線是獨立範圍；讓頁面顯示但書也一樣不在本輪範圍——該頁
  目前只讀 `最終建議`，完全不碰 `但書`/`理由`，這條規則算出來的但書字串
  進得到 `result`，但不會出現在畫面上（見「已知風險」1）。
- **`add_position.require_existing_trial_position`** 需要的持倉耦合
  （判讀層查 `ledger_store.list_positions()`）：另一條獨立的結構問題。
- 既有兩個單週期否決機制（`key_down_penalty`、
  `bear_regime_fake_rally_guard`）**完全不動**。

## 已知風險

1. ⚠️ 2026-12-13修正：原文在這裡寫的是「會改變 `signal_log.csv` 的內容」，
   這是錯的——`data/signal_log.csv` 的欄位固定是
   `date,name,code,market,horizon,close,signal`（見 `notify_email.py` 寫入
   的欄位），**沒有「但書」欄位**，這條規則對它完全沒有影響。
   真正會多出這條規則但書字串的使用者可見介面是
   `multi_timeframe_check.print_result()`（CLI 輸出）與
   `pages/3_多週期整合分析.py`（會渲染但書）。
   ⚠️ `pages/1_短線進場.py` 則是另一種情況：它只讀 `最終建議`，完全不
   渲染 `但書`/`理由`，所以這條規則算出來的但書**不會顯示在那個頁面**——
   不要誤以為決定4「先誠實降級」的但書字串在那個頁面是即時可見的；補那
   個頁面的渲染是本輪刻意排除的範圍（見「明確不在本輪範圍」）。
2. ladder 的均線清單來自 2026-12-10 老師說明整理，**尚待逐條對原文**，跟
   `sop_rules.yaml` 其他「依課程錄音/筆記」的區塊可信度不同。對原文之前
   不要把 yaml 裡的文字當老師原話引用。
3. 60分 ladder 含 60分自己這件事（同週期掃描）是本 repo 對老師那句列舉的
   讀法，不是老師明講的結構。
