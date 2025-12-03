# ローカル RAG 評価システム 実行手順

このドキュメントは、現在のリポジトリで構築したローカル RAG / 評価システムを動かすための一連のコマンドをまとめたものです。

- RAG 本体:
  - PostgreSQL + pgvector
  - Embedding サービス
  - LLM サービス (llama.cpp + ELYZA GGUF)
  - Reranker サービス
- 評価:
  - `eval_dataset.json` 自動生成 (`src/generate_eval_dataset.py`)
  - 単発の RAG + RAGAS 評価 (`src/run_single_eval.py`)
  - ローカル埋め込みベース評価 (`src/run_local_eval.py`)
  - グラフ表示用ダッシュボード生成 (`src/generate_local_eval_dashboard.py`)

---

## 0. 前提条件

- macOS 上で作業していること
- リポジトリルート: `~/Desktop/RAG`
- Python 3.11 がインストール済み
- Docker / Docker Compose がインストール済み
- 仮想環境 `.venv311` と依存パッケージがセットアップ済み

まだ仮想環境を作成していない場合は、最初に以下を一度だけ実行します:

```bash
cd ~/Desktop/RAG
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
```

以降のコマンドでは、毎回仮想環境を有効化してから作業します。

```bash
cd ~/Desktop/RAG
source .venv311/bin/activate
```

---

## 1. Docker サービス群の起動

RAG パイプライン用のコンテナ群を起動します。

```bash
cd ~/Desktop/RAG

# バックグラウンドで起動
docker compose up -d

# 状態確認 (任意)
docker compose ps
```

主なポート:

- Embedding サービス: `http://localhost:8001`
- LLM サービス: `http://localhost:8002`
- Reranker サービス: `http://localhost:8003`
- PostgreSQL + pgvector: `localhost:5433`

---

## 2. 評価用データセットの自動生成 (eval_dataset.json)

`docs/` 配下の PDF / テキストから、日本語の質問と ground_truth を自動生成して `eval_dataset.json` を作成します。

```bash
cd ~/Desktop/RAG
source .venv311/bin/activate

# docs/* を対象に eval_dataset.json を生成
python -m src.generate_eval_dataset

# または明示的にパスを指定
# python -m src.generate_eval_dataset docs/s1300017.pdf
```

出力:

- `eval_dataset.json`  (評価用の Q & ground_truth の配列)

PDF 由来のエントリについては、`generate_pdf_qa_from_chunk` により
- 質問: PDF チャンクに基づく日本語質問
- ground_truth: 質の良い日本語回答 or PDF チャンクの日本語要約
が自動生成されます。

---

## 3. 単発の RAG + RAGAS 評価 (デバッグ用途)

1つの QA ペアに対して RAG パイプラインを通し、RAGAS 指標を計算するスクリプトです。

```bash
cd ~/Desktop/RAG
source .venv311/bin/activate

python -m src.run_single_eval
```

標準出力には、

- `Question:` / `Ground Truth:`
- `Generated Answer:` (RAG の回答)
- RAGAS の各種スコア (一部 NaN になる場合あり)

などが表示されます。

※ 評価用 LLM (RAGAS 内部で使用) は GPT 系モデルを想定しているため、
ローカル LLM だけで実行すると OutputParser エラーにより NaN が多く出ることがあります。

---

## 4. ローカル埋め込みベース評価の実行

RAGAS ではなく、埋め込み類似度ベースで RAG の品質をローカル評価するスクリプトです。

```bash
cd ~/Desktop/RAG
source .venv311/bin/activate

# eval_dataset.json を読み込み、ローカル RAG で回答を生成し、
# 埋め込みに基づく各種スコアを計算
python -m src.run_local_eval
```

出力:

- `local_eval_results.json`
  - `summary`  (全体統計)
  - `items`    (各 QA ごとの詳細: question / ground_truth / answer / contexts / metrics)
- `local_eval_report.md`
  - 人間が読める Markdown レポート (平均値・中央値・ヒストグラムなど)

主なメトリクス (いずれも 0〜1 程度のコサイン類似度):

- `answer_ground_truth_similarity`
  - RAG の回答 vs ground_truth の意味的類似度
- `answer_context_max_similarity` / `answer_context_avg_similarity`
  - 回答 vs コンテキスト群 の類似度 (最大値 / 平均)
- `ground_truth_context_max_similarity` / `ground_truth_context_avg_similarity`
  - ground_truth vs コンテキスト群 の類似度

---

## 5. ローカル評価結果のグラフ表示 (HTML ダッシュボード)

`local_eval_results.json` を読み込み、Chart.js を使った簡易ダッシュボード HTML を生成します。

```bash
cd ~/Desktop/RAG
source .venv311/bin/activate

python -m src.generate_local_eval_dashboard
```

出力:

- `local_eval_dashboard.html`

ブラウザでこのファイルを開くと、

- メトリクスごとの
  - 平均
  - 中央値
  - 「0.5 以上の割合」
- `answer_ground_truth_similarity` のヒストグラム

などがグラフとして表示されます。

---

## 6. (オプション) RAGAS による一括評価

評価用 LLM に GPT 系モデルを用いる前提で、RAGAS の代表的メトリクスをまとめて計算するスクリプトです。

```bash
cd ~/Desktop/RAG
source .venv311/bin/activate

python -m src.run_ragas
```

出力:

- 標準出力に各メトリクスの平均値
- `ragas_report.md` (Markdown レポート)

※ 現状、ローカル LLM だけで実行すると、
`fix_output_format` などの内部プロンプトの出力形式が崩れ、
OutputParser エラーにより NaN が発生しやすくなります。
評価専用 LLM を GPT-OSS / OpenAI 等に切り替えることを推奨します。

---

## 7. 典型的な一連の流れまとめ

1. 仮想環境と Docker を起動

   ```bash
   cd ~/Desktop/RAG
   source .venv311/bin/activate
   docker compose up -d
   ```

2. 評価用データセットを生成

   ```bash
   python -m src.generate_eval_dataset
   ```

3. ローカル埋め込みベース評価を実行

   ```bash
   python -m src.run_local_eval
   ```

4. 評価結果のグラフを生成してブラウザで確認

   ```bash
   python -m src.generate_local_eval_dashboard
   # 生成された local_eval_dashboard.html をブラウザで開く
   ```

5. 必要に応じて単発の RAG + RAGAS 評価や、
   GPT-OSS 等を用いた `src/run_ragas.py` による詳細評価を行う。
