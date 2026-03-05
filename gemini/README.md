# LLM を用いた符号制約の自動決定 — 再現用リポジトリ

## 1. 概要

本リポジトリは、大規模言語モデル（LLM）を活用してデータセットの各特徴量に対する**符号制約（sign constraint）**を自動的に決定するパイプラインの再現コードを提供する。

符号制約とは、各特徴量がターゲット変数に対して正の影響（`+1`）、負の影響（`-1`）、または制約なし（`0`）のいずれであるかを、ドメイン知識に基づいて事前に定めるものである。本手法では、LLM にデータセットの匿名化された背景情報と特徴量記述を与え、専門家の判断を模倣する形で符号制約を推論させる。

UCI Machine Learning Repository から取得した **12 種の二値分類データセット**を対象とし、5 段階のパイプラインを通じて符号制約 JSON および MATLAB 形式（`.mat`）の出力を生成する。

**再現対象**: Table 1

## 2. 本リポジトリのスコープ

### 含まれるもの

| 資産 | パス | 説明 |
|------|------|------|
| 生データ（CSV） | `dataset_assets/raw_data/` | UCI データセット 12 件 |
| データセット概要 | `dataset_assets/dataset_overview/` | 各データセットの背景情報テキスト |
| 変数記述 | `dataset_assets/variable_description/` / `dataset_assets/additional_variable_info/` | 特徴量の補足情報 |
| プロンプト | `prompt/` | LLM に与える 3 種のプロンプト |
| パイプラインスクリプト | `scripts/run_step{1..5}.py` | 各ステップの実行スクリプト |
| コアモジュール | `src/gemini_cli_processor.py` | Gemini CLI ラッパー |
| ロックファイル | `uv.lock` | 依存バージョン固定 |

### 含まれないもの・制約

- **外部 API アクセスが必要**: Step 1・2・4 の完全再現には Gemini CLI（Google の LLM API）へのネットワーク接続と認証が必要。API キーは同梱していない。
- **一部データセットのパイプライン未完了**: `occupancy_detection` は Step 4 以降、`risk_factor_prediction_of_chronic_kidney_disease` は Step 5 の `.mat` 出力が未生成。
- 個人・組織を特定できる情報は含まれていない。

## 3. 環境構築

### 前提条件

| 項目 | 要件 |
|------|------|
| OS | Linux（Ubuntu 22.04 で検証済み）。macOS でも動作する可能性があるが未検証。 |
| Python | `>= 3.10`（`uv` が自動で適切なバージョンを解決する） |
| パッケージマネージャ | `uv`（本リポジトリの唯一の公式サポート手順） |
| Node.js | `>= 18`（Gemini CLI の実行に必要） |

### uv のインストール

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 依存パッケージの同期

```bash
uv sync --frozen
```

`--frozen` は `uv.lock` に記録されたバージョンを厳密に再現する。`uv.lock` はリポジトリに同梱済み。

### 主要な Python 依存パッケージ

- `numpy >= 2.0.0`
- `pandas >= 2.3.3`
- `scipy >= 1.15.3`

## 4. データ準備

生データ（CSV）は `dataset_assets/raw_data/` にすべて同梱済みであり、追加のダウンロードや配置作業は不要。

### 対象データセット一覧（12 件）

| # | データセット名（`dataset_name` 引数） | 生データ |
|---|---------------------------------------|----------|
| 1 | `adult` | `adult_raw.csv` |
| 2 | `aids_clinical_trials_group_study_175` | `aids_clinical_trials_group_study_175_raw.csv` |
| 3 | `bank_marketing` | `bank_marketing_raw.csv` |
| 4 | `banknote_authentication` | `banknote_authentication_raw.csv` |
| 5 | `census_income` | `census_income_raw.csv` |
| 6 | `contraceptive_method_choice` | `contraceptive_method_choice_raw.csv` |
| 7 | `haberman's_survival` | `haberman's_survival_raw.csv` |
| 8 | `heart_disease` | `heart_disease_raw.csv` |
| 9 | `occupancy_detection` | `occupancy_detection_raw.csv` |
| 10 | `risk_factor_prediction_of_chronic_kidney_disease` | `risk_factor_prediction_of_chronic_kidney_disease_raw.csv` |
| 11 | `spectf_heart` | `spectf_heart_raw.csv` |
| 12 | `statlog_(german_credit_data)` | `statlog_(german_credit_data)_raw.csv` |

## 5. 主要結果の再現（Full Reproduction）

パイプラインは 5 つのステップで構成される。各ステップはデータセット単位で実行する。

### パイプライン全体像

```
Step 1 (Gemini)  →  Step 2 (Gemini)  →  Step 3 (オフライン)  →  Step 4 (Gemini)  →  Step 5 (オフライン)
  概要の抽象化        データ前処理          入力JSON生成           符号制約推論          .mat エクスポート
```

### Step 1: データセット概要の抽象化（Gemini CLI 必要）

データセット概要テキストから、LLM の事前知識バイアスを排除するために固有名詞を除去した一般化記述を生成する。

```bash
uv run scripts/run_step1.py "adult"
```

- **入力**: `dataset_assets/dataset_overview/adult_overview.txt`
- **出力**: `Generalized_dataset_info/adult_info.txt`

### Step 2: データ前処理（Gemini CLI 必要）

LLM に前処理スクリプトを自動生成させ、実行する。欠損値処理、カテゴリ変数のエンコーディング、ターゲット変数の二値化などが行われる。

```bash
uv run scripts/run_step2.py "adult"
```

- **入力**: `dataset_assets/raw_data/adult_raw.csv`, Step 1 の出力
- **出力**: `preprocessed_dat/adult/` 配下に以下を生成
  - `preprocessed.csv` — 前処理済みデータ
  - `preprocessing_report.txt` — 前処理レポート
  - `schema.json` — スキーマ情報
  - `preprocessing_script.py` — LLM が生成した前処理スクリプト

### Step 3: 入力 JSON 生成（オフライン・Gemini 不要）

前処理済みデータと抽象化記述から、Step 4 への入力となる JSON ファイルを組み立てる。

```bash
uv run scripts/run_step3.py "adult"
```

- **入力**: `Generalized_dataset_info/adult_info.txt`, `preprocessed_dat/adult/`
- **出力**: `input_json/adult_input.json`

### Step 4: 符号制約の自動推論（Gemini CLI 必要）

LLM がドメイン知識に基づいて各特徴量の符号制約（`-1` / `0` / `+1`）と根拠を推論し、JSON として出力する。

```bash
uv run scripts/run_step4.py "adult"
```

- **入力**: `input_json/adult_input.json`
- **出力**: `sc_json/adult_sc.json`
- **論文対応**: Table 1

### Step 5: MATLAB 形式エクスポート（オフライン・Gemini 不要）

前処理済みデータと符号制約を結合し、下流の分析で利用可能な `.mat` ファイルを出力する。

```bash
uv run scripts/run_step5.py "adult"
```

- **入力**: `preprocessed_dat/adult/preprocessed.csv`, `sc_json/adult_sc.json`
- **出力**: `mat_data/uci_adult.mat`
  - 含まれる変数: `X_dat`（特徴量行列）, `y_dat`（ターゲット）, `cvec_sgn`（符号制約ベクトル）

## 6. Gemini CLI の導入と設定

### 影響するステップ

| ステップ | Gemini CLI | ネットワーク |
|----------|------------|-------------|
| Step 1 — 概要の抽象化 | **必要** | **必要** |
| Step 2 — データ前処理 | **必要** | **必要** |
| Step 3 — 入力 JSON 生成 | 不要 | 不要 |
| Step 4 — 符号制約推論 | **必要** | **必要** |
| Step 5 — .mat エクスポート | 不要 | 不要 |

### インストール

```bash
npm install -g @google/gemini-cli
```

### 認証

Gemini CLI の利用には以下のいずれかの認証が必要:

1. **API キー認証**（推奨）: 環境変数 `GEMINI_API_KEY` を設定する。

   ```bash
   export GEMINI_API_KEY="your-api-key-here"
   ```

2. **Google ログイン認証**: `gemini auth login` でブラウザ認証を行う。

### 必要な環境変数

| 変数名 | 必須 | 説明 |
|--------|------|------|
| `GEMINI_API_KEY` | いずれかの認証方式 | Gemini API のキー |

### Gemini ルールファイルに関する注意

パイプラインは実行前に `~/.gemini/GEMINI.md`（グローバル）および `.gemini/GEMINI.md`（プロジェクト）の内容を検証する。これらのファイルに内容がある場合、意図しないプロンプト汚染を防ぐためエラーとなる。実行前にこれらのファイルを空にするか削除すること。

## 7. 期待される出力

### 最終出力

| ファイル | パス | 内容 |
|----------|------|------|
| 符号制約 JSON | `sc_json/{name}_sc.json` | 各特徴量の符号制約（`-1`/`0`/`+1`）と根拠テキスト |
| MATLAB データ | `mat_data/uci_{name}.mat` | `X_dat`, `y_dat`, `cvec_sgn` |

### 中間出力

| ステップ | 出力先 | 主要ファイル |
|----------|--------|-------------|
| Step 1 | `Generalized_dataset_info/` | `{name}_info.txt` |
| Step 2 | `preprocessed_dat/{name}/` | `preprocessed.csv`, `preprocessing_report.txt`, `schema.json` |
| Step 3 | `input_json/` | `{name}_input.json` |

### 論文との対応

Table 1

| 論文 | 再現コマンド | 出力 |
|------|-------------|------|
| Table q | Step 4 の全データセット実行 | `sc_json/*.json` |

## 8. 計算資源と実行時間

### ハードウェア要件

- **GPU は不要**。全ステップは CPU のみで実行可能。
- Gemini API 呼び出しのためインターネット接続が必要（Step 1・2・4）。

### 実行時間の目安

| 経路 | 内容 | 推定時間 |
|------|------|----------|
| **Full Reproduction** | Step 1〜5（全 12 データセット） | 約 2〜4 時間 |

> **注意**: Full Reproduction の所要時間は Gemini API の応答速度・リトライ回数に大きく依存する。各 API 呼び出しには最大 600 秒のタイムアウトと最大 5 回のリトライが設定されている。

## 9. 再現性ノート

### LLM 出力の非決定性

- Gemini API の出力は本質的に非決定的である。同一の入力に対しても、符号制約の推論結果や生成される前処理スクリプトが異なる場合がある。
- 再現時の変動幅の評価: TODO(author): 複数回実行時の変動幅（例: 符号制約の一致率 ±X%）を記入

### バージョン固定

- Python 依存パッケージは `uv.lock` により固定されている。`uv sync --frozen` / `uv run --frozen` で厳密に再現可能。
- Gemini CLI のバージョンおよびモデルバージョン（`precise-mode`）は API 側のアップデートにより変動する可能性がある。

### シード

- オフラインステップ（Step 3・5）は決定的であり、同一入力に対して同一の出力を返す。
- Gemini API を利用するステップ（Step 1・2・4）にはシード固定の仕組みがない。

## 10. トラブルシュート

| 症状 | 原因と対処 |
|------|-----------|
| `gemini: command not found` | Gemini CLI が未インストール。`npm install -g @google/gemini-cli` を実行。 |
| `RuntimeError: グローバルルールファイルに内容があります` | `~/.gemini/GEMINI.md` の内容を空にするか、ファイルをリネーム/削除する。 |
| Step 2 で `preprocessing_script.py` の実行エラー | LLM 生成スクリプトの不具合。`preprocessed_dat/{name}/preprocessing_script.py` を確認し、必要に応じて Step 2 を再実行（上書きされる）。 |
| `FileNotFoundError: input_json が見つかりません` | 前段のステップが未実行。Step 1 → 2 → 3 → 4 → 5 の順序を守ること。 |
| Gemini API タイムアウト（600 秒超過） | ネットワーク環境を確認。自動リトライ（最大 5 回）が行われるため、必要に応じて時間を置いて再実行する。 |
| `uv sync` で Python バージョンエラー | `uv python install 3.13` で対応バージョンをインストールする。 |

## 11. リポジトリ構成

```
.
├── README.md
├── pyproject.toml
├── uv.lock
├── src/
│   └── gemini_cli_processor.py       # Gemini CLI ラッパー（コアモジュール）
├── scripts/
│   ├── run_step1.py                   # Step 1: 概要の抽象化
│   ├── run_step2.py                   # Step 2: データ前処理
│   ├── run_step3.py                   # Step 3: 入力 JSON 生成
│   ├── run_step4.py                   # Step 4: 符号制約推論
│   └── run_step5.py                   # Step 5: .mat エクスポート
├── prompt/
│   ├── abstraction_prompt.md          # Step 1 用プロンプト
│   ├── preprocess_prompt.md           # Step 2 用プロンプト
│   └── sc_prompt.md                   # Step 4 用プロンプト
├── dataset_assets/
│   ├── raw_data/                      # 生データ（CSV）12 件
│   ├── dataset_overview/              # データセット概要テキスト
│   ├── variable_description/          # 変数記述（JSON）
│   └── additional_variable_info/      # 補足変数情報
├── Generalized_dataset_info/          # Step 1 出力
├── preprocessed_dat/                  # Step 2 出力
│   └── {name}/
│       ├── preprocessed.csv
│       ├── preprocessing_report.txt
│       ├── schema.json
│       └── preprocessing_script.py
├── input_json/                        # Step 3 出力
├── sc_json/                           # Step 4 出力（符号制約 JSON）
└── mat_data/                          # Step 5 出力（.mat ファイル）
```

## 12. 利用上の注意

- 本リポジトリには、個人・組織を特定できる情報（著者名、所属、個人 URL、実験基盤の固有情報など）を含めていない。
- Issue や Pull Request を通じた連絡先情報の問い合わせには対応できない場合がある。
- 本コードおよびデータの利用に関するライセンス: TODO(author): ライセンスを記入
