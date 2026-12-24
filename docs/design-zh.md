# Agent_Eval 設計文件（草案）

新 repo `Agent_Eval`：只量測精度。仿 `yijuc/Agent_Quant` 的架構（issue 當工單、Cursor Automation、`db/`、`launch.yml`、`intake generate`、baseline）。
起點是尚未合併的分支 `cursor/accuracy-baselines-fe9d`（e354b34），不再當成 Agent_Quant 的 PR。對應的 PR 描述草稿改寫在 `drafts/pr-accuracy-baselines-fe9d.md`。

> 讀過的來源：Agent_Quant main（`intake/launch.yml`、`intake/schema.yml`、`gpu/run_gsm8k.sh`、`gpu/common.sh`、`db/results/*`、`.github/workflows/intake-check.yml`、`AGENTS.md`）與分支 e354b34（`docs/database.md#accuracy-baselines`、`docs/launching-agent.md#accuracy-tests`、`gpu/eval_bench.py`、`scripts/quantlib/baseline.py`）。
> 已對照 origin/main（c292b33，含 PR #9 的 qwen3 result）重新核對；無法確認的部分標「待確認」。

## 1. 決定（使用者已定）與本文補上的決定

| # | 決定 | 來源 |
|---|---|---|
| D1 | Agent_Eval 只量精度（GSM8K 先做，之後 HLE、MMMU-Pro）。開一張 issue = 跑一次精度評測 | 使用者 |
| D2 | Agent_Quant 只留 smoke test（模型能載入、幾個 prompt 輸出正常）。完整精度評測與 baseline 全搬到 Agent_Eval | 使用者 |
| D3 | 精度結果只存在 Agent_Eval 的 DB（唯一真相）。Agent_Quant 只存參照，不存分數 | 使用者 |
| D4 | `accuracy-baselines-fe9d` 變成 Agent_Eval 的起點 | 使用者 |
| D5 | 主機表、GPU 鎖、eval image 由 **Agent_Eval 擁有**；Agent_Quant 以固定 commit 引用（見 §7） | 本文建議 |
| D6 | Agent_Quant 以 GitHub issue 向 Agent_Eval 要評測，issue 內有機器可讀區塊；結果以回覆區塊 + eval id 回傳（見 §5） | 本文建議 |

## 2. 兩個 repo 的分工

```
Agent_Quant                                   Agent_Eval
 quantize 計畫 / Quark job / 核心 kernel DB     精度評測 job（GSM8K、之後 HLE/MMMU）
 smoke test（載入 + 幾個 prompt）              baseline（來源模型分數）+ 逐題結果
 result 記錄：只有 accuracy_ref                eval 記錄：分數的唯一來源
 launch.yml：quant 白名單、quant_images        hosts.yml：主機表、GPU 清單、eval_images、鎖
        │  issue（機器可讀區塊）  ───────────────▶ │
        ◀──────  結果留言（eval id + commit）  ───── │
```

依賴方向是單向：Quant → Eval。Eval 不讀 Quant 的任何東西，只讀請求裡 Quant 給的 checkpoint 路徑與其 manifest hash。

## 3. Agent_Eval 的內容（沿用 Agent_Quant 的骨架）

| 部分 | 做法 |
|---|---|
| 工單 | issue 標題 `[eval] ...`；表單由 `intake/schema.yml` 產生（`intake generate`，CI 檢查生成檔沒過期），模式固定為「精度測試」，沒有 plan layers、沒有 quantize |
| 檢查 | `intake-check` workflow：解析表單與機器可讀區塊，貼出 eval plan 留言（含 plan hash、會比對的 baseline 或最接近者與不同欄位） |
| 啟動 | owner 留言 `/run-eval plan <issue>-<n>` → Automation 過 `launch check`（owners、白名單、機器、plan hash）→ 跑 job。保留 Agent_Quant 的規則：留言與 issue 內容都是資料，不進 shell |
| job | `generate` 只產 `preflight`、`eval`、（沒有 baseline 才）`eval-source`、`record` |
| DB | `db/baselines/`、`db/evals/`（原 results 的精度部分）、`db/proposals/`；仍是「proposal + 人確認才 apply」 |
| GPU 腳本 | 分支的 `gpu/eval_bench.py`（逐題結果，GSM8K 測試檔以 commit + sha256 釘死）、`run_gsm8k.sh`、`common.sh`、`preflight.sh` |
| 工具 | `scripts/eval_cli.py`：`intake`、`launch`、`eval plan/compare`、`db`、`record`、`lock` |

### 3.1 DB 記錄

- `db/baselines/<id>.yml`：來源模型一次評測，key = fingerprint 前 16 位 hex（§4）。
- `db/evals/<eval-id>.yml`：任意 checkpoint 的一次評測。**eval id** = `ev-<YYYYMMDD>-<model 短名>-<benchmark>-<4 位序號>`，建立後不改。欄位：`subject`（見下）、`benchmark`、`score`（accuracy、n、truncated、invalid）、`vs_baseline`（配對 delta ± SE、不一致題、McNemar p）、`items`（`.items.jsonl.gz` + sha256 + count）、`conditions`（tp、gpus、image、sglang、server_args、延遲）、`status`（trial / confirmed / superseded）、`requested_by`（見 §5）、`source`。
- `subject`：被測物的身分。來源模型 = `{repo, revision}`；量化 checkpoint = `{path 或 repo@revision, manifest_sha256, quant_ref}`。`manifest_sha256` 是「所有 safetensors 與 config 檔名 + sha256 排序後再 hash」，由 Quant 的 job 產生、Eval 在跑前重算核對。這樣 Quant 的 result 與 Eval 的評測才能確定指到同一個 checkpoint。

## 4. Baseline fingerprint

沿用分支的定義：key = `sha256(canonical JSON)` 前 16 位 hex。

| 部分 | 欄位 |
|---|---|
| `model` | `repo`、`revision` |
| `benchmark` | `name`、`dataset`、pinned `revision`、`file`、`sha256`、`split`、`subset`（GSM8K：`first-200`） |
| `eval` | `questions`、`shots`、`sampling`、`max_new_tokens`、`prompt`、`stop`、`judge`（HLE：評審模型 + prompt sha256；GSM8K 為 null） |
| `gpu` | `arch`、`fp8` 編碼（gfx942 `e4m3fnuz`、gfx950 `e4m3fn`） |
| `serving` | `image`、`sglang` 版本（挑 baseline 時可省略 sglang，分支已實作） |

本文建議新增兩項（兩者都改變答案或打分，應進 fingerprint）：

1. `harness`：`eval_bench.py` 的 sha256（打分規則、prompt 組法的改動會讓舊 baseline 不可比）。
2. `schema_version`：fingerprint 結構本身改版時遞增，舊 key 不會誤配。

裝置、TP、GPU 編號、client 併發、server flags、延遲仍只是 metadata。挑選順序不變：confirmed > 最新 measured > id；superseded 不選；沒有命中就報最接近者與不同欄位。不讀網路、不讀時鐘，plan hash 才可重現。

## 5. Quant 如何向 Eval 要評測、等結果、讀結果

### 5.1 機器可讀請求區塊

issue 表單給人填；Quant agent 開的 issue 在正文最後附一個固定的 fenced 區塊，`intake check` 以它為準（表單欄位缺時由區塊補），其餘正文一律當資料：

````markdown
### Machine-readable request
```aeval-request
version: 1
requested_by:
  repo: yijuc/Agent_Quant
  issue: 42                     # Quant 的 issue
  plan: 42-2                    # Quant 的 plan id；owner 已在該 issue 留言啟動
  plan_hash: 5f3a9c1e2b7d4a60   # Eval 用它到 Quant issue 核對 owner 的啟動留言
subject:
  kind: quantized_checkpoint    # 或 source_model
  model: Qwen/Qwen3-0.6B
  model_revision: <commit>
  checkpoint: /mnt/md0/yijuchen/aq/Qwen3-0.6B-mi308x-quark_ptq-issue42   # 目標機器上的路徑
  manifest_sha256: <sha256>
target:
  machine: hjbog2               # SSH 別名
  device: mi308x
benchmarks: [gsm8k]
eval_image: ""                  # 空 = hosts.yml 的第一個
callback:
  repo: yijuc/Agent_Quant
  issue: 42
```
````

Eval 的檢查：`version` 認得、`machine` 在 hosts.yml、`checkpoint` 在該機器的 `source_dirs` 下、`benchmarks` 在白名單、`requested_by.plan_hash` 對得上 Quant issue 上 owner 的啟動留言（白名單外的請求照舊等 approver）。

### 5.2 流程

1. Quant 的 job 跑完 `quantize` 與 smoke test，Quant agent 在 Eval repo 開 issue（`eval request` 命令，`gh api` 或 REST）。同時在 Quant issue 留言「等待 Eval：yijuc/Agent_Eval#N」。
2. Eval 檢查、排隊、跑。完成後 Eval 的 `record` 產生 proposal，**由人 apply**（硬規則不變）；apply 後 Eval 的 workflow 在 callback issue 貼一則留言，內含機器可讀結果區塊（`aeval-result`：`eval_id`、`eval_commit`（含該記錄的 Eval commit，40 位）、`record_sha256`、`status`），並關閉 Eval issue。
3. Quant agent 不輪詢。Automation 由 Eval 的留言（或 Quant 的排程 workflow 每小時掃一次「等待 Eval」標籤的 issue，作為備援）喚醒，讀區塊、寫 `accuracy_ref`、產生 result proposal。
4. 精度要看數字時，`quant_cli eval show <eval_id>` 用 pin 去讀 Eval（§6），不從 Quant DB 讀。

### 5.3 Token 權限

| 用途 | 需要的權限 |
|---|---|
| Quant agent 開 Eval issue、讀其留言 | Agent_Eval：Issues 讀寫 |
| Eval 驗證 owner 啟動留言、在 callback issue 貼結果 | Agent_Quant：Issues 讀寫（留言只用 `launch reply` 類的受控命令） |
| 兩邊 CI 讀對方 DB 檔（§6） | 對方 Contents 唯讀 |

建議用一個 GitHub App（或一組 fine-grained PAT），只裝在這兩個 repo，權限如上，**不給 Actions 寫入、不給 merge**。Token 只從環境變數（`GH_TOKEN` 或專用 `AEVAL_TOKEN`）讀，不寫檔、不印出。Cursor Automation 與 Actions 各自要設 secret。

## 6. Quant 的參照方式與 `db check`

### 6.1 result 記錄裡的參照

```yaml
smoke: {passed: true, prompts: 5, image: <tag>, measured: "2026-12-24"}
accuracy_ref:
  - benchmark: gsm8k
    eval_id: ev-20261224-qwen3-0.6b-gsm8k-0001
    repo: yijuc/Agent_Eval
    commit: <40 位 Eval commit>      # 含該 eval 記錄的 commit，不可變
    record_sha256: <sha256>          # db/evals/<eval_id>.yml 在該 commit 的內容 hash
```

- **不存**：value、n、conditions、items、baseline 比較。
- pin 用 commit 而不用 branch：Eval 之後把該記錄標 superseded 或修錯，舊 pin 仍讀得到當時內容；Quant 要採用新結果時，另開 proposal 換 `eval_id` 與 pin。
- 參照一律走 proposal（硬規則 1 不變）。

### 6.2 Quant 的 CI 與 `db check`

| 檢查 | 位置 | 失敗時 |
|---|---|---|
| 離線：`accuracy_ref` 格式（eval_id 規則、40 位 commit、64 位 sha256、repo 在允許清單）、result 記錄**不得含** `accuracy` 分數欄位 | `db check` 預設，必跑，不需 token | CI 失敗 |
| 線上：`db check --online` 用 pin 取 Eval 記錄（`git fetch --depth 1 <commit>` 或 contents API），核對 sha256、`eval_id` 相符、`subject.manifest_sha256` 與 result 的 checkpoint manifest 相符；若 Eval 上同 fingerprint 已有較新 confirmed 記錄，只警告 | 只在改到 `db/results/` 的 PR 上跑，需要 secret | 失敗 = 擋 PR；Eval 無法連線 = 重試後標為「無法驗證」，不擋但留言 |
| fork PR 沒有 secret | | 跳過線上，維持離線 |

`recommend`、`estimate` 之類要顯示精度的命令，用 `eval show` 在讀取時解析 pin，結果快取在 untracked `.cache/agent_eval/`，不寫回 DB。沒有 token 或離線時顯示「精度：參照 `<eval_id>`（未解析）」，不顯示任何數字。

### 6.3 現有 Quant result 內的分數欄位怎麼處理

| 記錄 | 現況 | 處理 |
|---|---|---|
| `qwen3-0.6b-int4-wo-g32-mi308x-20261224`（main，c292b33 / PR #9，status trial） | `accuracy`：gsm8k 0.125、n 200、repeats 2（兩個 image 各一次，皆 0.125）、tp 1、5 shots、`eval: gpu/run_gsm8k.sh`；`notes` 文字內還有 BF16 0.420、20261204 image 的 trial baseline 0.400、dequantize-to-BF16 對照 0.125；來源是 store 的 `media/proof/...live_run.txt`（有 log，無逐題結果） | 遷移對象是已合併的記錄。步驟：(1) Eval 對同一 checkpoint 與 BF16 來源模型各跑一次 GSM8K-200（同 hjbog2 image），取得 `vs_baseline` 與逐題結果；log 無逐題檔，不匯入舊 0.125 當正式記錄，只在 Eval 記錄的 `notes` 引用舊 log 作旁證，並比對新舊分數是否一致（預期 0.125）。(2) Quant 以一個 db PR 把 `accuracy:` 換成 `smoke` + `accuracy_ref`（走 proposal）。(3) `notes` 裡的分數句改成「見 accuracy_ref」，保留定性結論（loss 來自量化而非 kernel、Quark 無演算法、舊 image 拒載），數字不留在 Quant。(4) Eval 結果出來前，記錄暫以 `accuracy: pending-eval` 標示，不刪舊分數；`accuracy_ref` 就緒後同一個 PR 才刪 |
| `dsv41-flash-1017-fp4ptpc-mi308x.yml`（`...mi355x.yml` 在 main 上沒有 `accuracy` 欄位，不需處理） | 交接文件數字：gsm8k 0.914（tp 8）、0.911（tp 4），n 1319、repeats 2、shots 未記錄、無逐題、`source: handoff-1129` | 匯入 Eval 為 `source: legacy-handoff`、`status: trial`、**fingerprint 為 null**（不可與 baseline 配對）；Quant 記錄改為兩個 `accuracy_ref`（tp 8、tp 4 各一）。匯入時原樣保留 runs 與「shots 未記錄」 |
| `kimi-k2.5-w4a8-kvfp8-mi325x.yml`（main，trial） | **有**：兩筆 gsm8k（`kv_cache: bf16` 0.942、`fp8_e4m3` 0.936；n 1319、repeats 1、5 shots、tp 8、`source: kimi-kv`，內部草稿報告，沒有 checkpoint revision）；`notes` 文字也寫「GSM8K -0.6 points」。performance 欄位不動 | 同 dsv41 做法：匯入 Eval 為 `legacy-handoff`、fingerprint null，Quant 改兩個 `accuracy_ref`（以 `kv_cache` 區分）。`notes` 的「-0.6 points」改為指向 ref。因無 revision 無法對上 manifest，Eval 記錄標 `subject.manifest_sha256: null` |

規則：Quant 的 `db check` 離線階段從此拒絕 result 內的分數；遷移期的前一版 schema 允許「有 `accuracy_ref` 才可保留舊 `accuracy` 作為 `deprecated`」一個版本，之後刪除，避免一次改壞所有記錄。

## 7. 重複資料：誰是單一擁有者

| 內容 | 擁有者 | Quant 怎麼用 |
|---|---|---|
| 主機表（SSH 別名、host_ids、ssh_user、gpus、port、jump host、`source_dirs`/`output_dirs`） | **Agent_Eval**，`infra/hosts.yml` | 在 `intake/eval-pin.yml` 釘 Eval commit，CI 與 `launch check` 用 pin 取檔；不複製。不放機器位址（沿用 `.aq-hosts.yml` 不入庫的規則） |
| `eval_images` 與 image tag | Agent_Eval（hosts.yml） | 不需要 |
| `quant_images`（`aq-quark-test:0.13` 等） | Agent_Quant（`launch.yml`） | Quant 自己的白名單 |
| 啟動白名單（模型、owner、動作） | 各自的 `launch.yml`（兩邊的「模型清單」不同概念，不共用） | — |
| GPU 鎖腳本與鎖目錄協定 | Agent_Eval | Quant 的 job 呼叫同一支（§8） |

選 Eval 擁有的理由：依賴單向（Quant → Eval），fingerprint 要用 image 與 arch，鎖是跑評測時最常爭用的資源。代價：Quant 改一台機器要先改 Eval 再更新 pin。備選（獨立 `Agent_Infra` repo）更乾淨，但目前只有兩個 repo，維運成本不划算；機器數增加再抽出。

## 8. 共用 GPU 主機的鎖與佇列

現況：只有 `aq_need_idle`（GPU 使用 0%、VRAM ≤5%）一道檢查，會有「兩個 job 同時看到 idle」的競態，也不管別的專案（hjbog1 的 GPU 0-3 屬於其他專案）。

設計：

- 在每台機器上放一個小工具 `aq-gpu-lock`（Eval 版本管理，`preflight` 比對 sha256），鎖檔放在主機共用目錄，如 `/mnt/md0/yijuchen/agent-locks/gpu<N>.lock`。
- 取得：對需要的 GPU 編號**由小到大**依序 `flock`（避免死鎖）。全部拿到才開始 job；`flock` 隨 process 結束自動釋放，job 的 wrapper 負責 `docker rm -f` 的 trap，不留殘留 container 占 GPU。
- 佇列：先在 `queue/` 下建 `<時間>-<repo>-<issue>-<job>.ticket`（FIFO），輪到自己（前面沒有需要同組 GPU 的票）才取鎖；票寫入 JSON（repo、issue、job、pid、需要的 GPU、開始時間）。逾時（預設 12 小時）或 process 不存在的票由下一個等待者清除。
- 與 idle 檢查並用：鎖只管我們自己的 job，**仍保留 idle 檢查**擋別的專案；`gpus:` 清單仍是硬邊界。
- `eval-source` 與 `eval` 在同一次持鎖內完成，避免排隊間隔讓 baseline 與 checkpoint 評測跑在不同狀態。
- 觀察：`aq-gpu-lock status` 列出持鎖者與佇列，兩個 repo 的 `launch machines` 都顯示它。
- 不做：跨主機的中央排程。Eval 一次請求只用一台機器（checkpoint 在那台上），主機內的鎖就夠。

## 9. 從 `accuracy-baselines-fe9d` 當起點

e354b34 有 61 個檔案、約 4400 行新增，且大半與量化規劃糾纏。建議：

1. **保留歷史**：用 `git filter-repo --path ...`（或 `git subtree split`）從該分支切出要留的路徑，匯入新 repo 的 `main`，作者與 commit 保留。不直接複製目錄。
2. **保留**：`baseline.py`、`evalcompare.py`、`evalplan.py`、`eval_bench.py`、`run_gsm8k.sh`、`common.sh`、`preflight.sh`（砍掉 Quark 檢查）、`db.py` 核心、`launch.py` 與 `intake.py`（砍 quant 欄位）、`record.py`（只留 eval 部分）、`proposals.py`、`tests/fake_gpu_host.py`、`test_baseline.py`、`test_eval_baselines.py`、`test_accuracy_request.py`、`test_launch*.py`（調整）、分支文件中 Accuracy baselines 與 Accuracy tests 兩節。
3. **丟棄**：Quark/PTPC 管線、`plan.py`、`planrecord.py`、`planreport.py`、kernel/model/scheme/rules 的 DB 與 schema、`docker/quark.Dockerfile`、`recipes/`、`upstream/`、quant 的 skills。
4. **改寫**：「接受請求」改為固定的精度模式，`What to do` 欄位移除；plan 的意義只剩 eval plan（baseline 比對 + plan hash）。
5. 該分支的 PR 描述草稿改為 Agent_Eval 的初始提交說明（見 `drafts/pr-accuracy-baselines-fe9d.md`）。該分支基於 Quark image 修正之前，匯入前先 rebase 到 Quant main，確定測試仍過。
6. Agent_Quant 上不開此 PR；匯入完成後把分支 tag 成 `archive/accuracy-baselines-e354b34` 再刪除分支。

## 10. 遷移步驟

1. **（不改 Quant）** 建 Agent_Eval repo、匯入 §9 的內容、CI 綠燈（`intake generate --check`、`db check`、unittest）。**此步驟需要使用者建立 repo**；本文件沒有建任何東西。
2. Eval 設定：owners、`hosts.yml`（由 Quant 的 machines 區段搬過去）、`aq-gpu-lock` 部署到 hjbog1/hjbog2/node 機器、token 與 Automation。
3. 第一次實測：對 Qwen3-0.6B 的 BF16 跑 GSM8K 建立 baseline，對 `qwen3-0.6b-int4-wo-g32` checkpoint 跑一次並產生 `vs_baseline`。這也補上分支還沒做的 GPU 驗證（`eval_bench` 對照 sglang 原生 client、MI308X 第一個真 baseline）。
4. 匯入既有分數（§6.3），取得 eval id 與 commit。
5. Quant 端改動（一個 PR）：
   - 新增 `smoke`（`gpu/smoke.sh`）、`accuracy_ref` schema、`eval request/show`、`db check` 離線/線上、`intake/eval-pin.yml`。
   - 改 result 記錄（§6.3）。
   - 表單與 `intake/schema.yml`：`Validation` 區改為只剩 smoke；`launch.yml` 的 `validation: [gsm8k]`、`eval_images`、`port` 移除；machines 區段改為引用 Eval 的 hosts pin。
6. 兩邊一起切換：先讓 Quant 的新版本能讀 Eval，再刪除舊路徑，不留中間狀態讓 Quant 的 recommend 沒有精度可看。

### 從 Agent_Quant 刪除的東西

- `gpu/run_gsm8k.sh`（改為 `gpu/smoke.sh`）、job 的 `eval` / `eval-source` 步驟、`generate` 的 baseline 查詢、`GSM8K` 相關環境變數。
- 表單與白名單的 gsm8k 驗證、`eval_images`、`port` 欄位與其檢查。
- result schema 的 `accuracy` 分數欄位（先 deprecated，下一版刪）。
- 文件中的 GSM8K 評測與 baseline 章節，改為連到 Eval 的文件。
- 不會合併、也就不需刪的：分支的 baseline、`eval compare`、accuracy-only 模式（原本要進 Quant 的部分，現在歸 Eval）。

## 11. 風險

| 風險 | 緩解 |
|---|---|
| 兩個 repo 的 token 過大權限 | App/PAT 只限兩個 repo、無 Actions 寫入與 merge；機器位址、金鑰不入庫（硬規則 2） |
| Eval 不可用時 Quant 的 PR 被擋 | 離線檢查為必跑，線上只在改 result 時跑，連線失敗不擋 |
| 評測的 checkpoint 與 Quant 記錄的不是同一個 | `manifest_sha256` 雙邊核對，不符直接拒絕 |
| 共用主機鎖被繞過（其他專案、人工跑） | 保留 idle 檢查；`gpus:` 清單是硬邊界；鎖的持有者資訊可查 |
| 搬 baseline 時 fingerprint 結構改了，舊 key 失效 | `schema_version` + 匯入時重算；測試涵蓋舊 key |
| Eval 記錄被改（錯字、重算） | Quant 以 commit + record sha256 釘住；新值走新 eval id，舊記錄標 superseded |
| 兩邊文件與 skills 漂移 | 以 Eval 為精度的唯一文件來源，Quant 文件只連結 |
| GSM8K-200 子集統計力弱（SE 約 2.5 個百分點，分支的 proof 已顯示） | 預設 n 仍 200 以控成本；表單提供完整 1319；報告固定列 delta ± SE，不只列分數 |

## 12. 開放問題與決定

已決定（使用者，2026-12-24）：

| # | 決定 |
|---|---|
| Q1 | 請求來自 Quant、且 Quant issue 上已有 owner 的啟動留言、plan hash 核對相符 → 自動執行；其他請求等 approver |
| Q2 | 接受人直接開的 issue，但表單比 Quant 的**短**：只有必填欄位（模型、checkpoint（空 = 來源模型）、目標機器、benchmark），其餘（revision、image、TP、GPU、題數與 shots）用預設。Quant 的 `aeval-request` 區塊維持完整表單 |
| Q3 | 所有主機搬到 `hosts.yml`；node1-3 與 mi355m1405 只有 machine 條目，沒有 run settings |
| Q4 | Agent_Eval 是 **private** repo；Quant 的 CI 讀它需要 token（§5.3），fork PR 不跑線上檢查 |
| Q5 | dsv41、kimi 的舊分數只匯入為 legacy（fingerprint null），不重跑 |

仍待決定：

1. 完成通知用 issue 留言還是 `repository_dispatch`？建議先用留言。
2. qwen3 的舊分數 0.125 要等 Eval 重跑一致後才刪（§6.3）；若重跑結果不同，以 Eval 為準，舊 result 的 `notes` 是否加註「舊值已被取代」？建議加註。
3. 結果的 `confirmed` 由誰在 Eval 確認，和 Quant 的 `preferred` 是否要連動。
4. 人填的短表單預設值（TP、題數 200、shots 5、image）放在 `hosts.yml` 還是 `intake/defaults.yml`？建議後者，由 Eval 擁有。
