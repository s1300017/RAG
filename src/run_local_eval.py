import json
import asyncio
import math
import statistics
import argparse
from typing import Any, Dict, List, Optional

from src.pipeline import answer_query, embed_texts

DATASET_PATH = "eval_dataset.json"
REPORT_MD_PATH = "local_eval_report.md"
RESULTS_JSON_PATH = "local_eval_results.json"


def cosine_similarity(a: List[float], b: List[float]) -> Optional[float]:
    """コサイン類似度を計算する（どちらかがゼロベクトルの場合は None）。"""
    if not a or not b or len(a) != len(b):
        return None
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return None
    return dot / (math.sqrt(na) * math.sqrt(nb))


async def evaluate_single_item(
    idx: int,
    question: str,
    ground_truth: str,
) -> Dict[str, Any]:
    """1件分のローカル評価を行う。

    - RAG パイプラインで回答とコンテキストを生成
    - Embedding 類似度ベースで簡易メトリクスを計算
    """
    print(f"[local_eval] Evaluating item {idx}: question={question[:60]!r}...")

    # RAG パイプラインで回答生成
    rag_result = await answer_query(question)
    answer: str = rag_result["answer"]
    contexts: List[str] = rag_result.get("contexts", [])

    # Embedding を使った類似度計算
    texts: List[str] = [answer, ground_truth] + contexts
    try:
        embeddings = await embed_texts(texts)
    except Exception as e:
        print(f"[local_eval] embed_texts error on item {idx}: {e}")
        embeddings = []

    if len(embeddings) != len(texts):
        print(f"[local_eval] Unexpected embeddings length on item {idx}: {len(embeddings)} vs {len(texts)}")
        # メトリクスは None として扱う
        metrics: Dict[str, Optional[float]] = {
            "answer_ground_truth_similarity": None,
            "answer_context_max_similarity": None,
            "answer_context_avg_similarity": None,
            "ground_truth_context_max_similarity": None,
            "ground_truth_context_avg_similarity": None,
        }
    else:
        answer_emb = embeddings[0]
        gt_emb = embeddings[1]
        ctx_embs = embeddings[2:]

        # 回答とグラウンドトゥルースの意味的類似度
        ans_gt_sim = cosine_similarity(answer_emb, gt_emb)

        # 回答と各コンテキストとの類似度
        ans_ctx_sims: List[float] = []
        for ctx_emb in ctx_embs:
            sim = cosine_similarity(answer_emb, ctx_emb)
            if sim is not None:
                ans_ctx_sims.append(sim)

        if ans_ctx_sims:
            ans_ctx_max = max(ans_ctx_sims)
            ans_ctx_avg = sum(ans_ctx_sims) / len(ans_ctx_sims)
        else:
            ans_ctx_max = None
            ans_ctx_avg = None

        # グラウンドトゥルースと各コンテキストとの類似度
        gt_ctx_sims: List[float] = []
        for ctx_emb in ctx_embs:
            sim = cosine_similarity(gt_emb, ctx_emb)
            if sim is not None:
                gt_ctx_sims.append(sim)

        if gt_ctx_sims:
            gt_ctx_max = max(gt_ctx_sims)
            gt_ctx_avg = sum(gt_ctx_sims) / len(gt_ctx_sims)
        else:
            gt_ctx_max = None
            gt_ctx_avg = None

        metrics = {
            "answer_ground_truth_similarity": ans_gt_sim,
            "answer_context_max_similarity": ans_ctx_max,
            "answer_context_avg_similarity": ans_ctx_avg,
            "ground_truth_context_max_similarity": gt_ctx_max,
            "ground_truth_context_avg_similarity": gt_ctx_avg,
        }

    return {
        "index": idx,
        "question": question,
        "ground_truth": ground_truth,
        "answer": answer,
        "contexts": contexts,
        "metrics": metrics,
    }


def summarize_metric(values: List[Optional[float]]) -> Dict[str, Any]:
    """メトリクス値のリストから平均・分散に加えて、パーセンタイルやヒストグラム情報を計算する。"""
    cleaned = [v for v in values if v is not None]
    if not cleaned:
        return {
            "mean": None,
            "min": None,
            "max": None,
            "stdev": None,
            "count": 0,
            "p25": None,
            "p50": None,
            "p75": None,
            "histogram": None,
            "above_threshold": None,
        }
    cleaned = sorted(cleaned)
    n = len(cleaned)

    if n == 1:
        v = cleaned[0]
        hist = {
            "bin_edges": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "counts": [1, 0, 0, 0, 0],
        }
        above = {
            "0.3": 1 if v >= 0.3 else 0,
            "0.5": 1 if v >= 0.5 else 0,
            "0.7": 1 if v >= 0.7 else 0,
        }
        return {
            "mean": v,
            "min": v,
            "max": v,
            "stdev": 0.0,
            "count": 1,
            "p25": v,
            "p50": v,
            "p75": v,
            "histogram": hist,
            "above_threshold": above,
        }

    def percentile(p: float) -> float:
        """0〜1 のパーセンタイルを線形補間で計算する。"""
        k = (n - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return cleaned[int(k)]
        d0 = cleaned[f] * (c - k)
        d1 = cleaned[c] * (k - f)
        return d0 + d1

    p25 = percentile(0.25)
    p50 = percentile(0.5)
    p75 = percentile(0.75)

    # 0.0〜1.0 の範囲を 5 分割した簡易ヒストグラム（グラフ用）
    bin_edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    counts = [0 for _ in range(len(bin_edges) - 1)]
    for v in cleaned:
        # 範囲外の値は端に丸める
        if v < bin_edges[0]:
            counts[0] += 1
            continue
        if v >= bin_edges[-1]:
            counts[-1] += 1
            continue
        for i in range(len(bin_edges) - 1):
            if bin_edges[i] <= v < bin_edges[i + 1]:
                counts[i] += 1
                break

    # 閾値ごとの件数（UI 側で割合を計算しやすいようにカウントのみ保持）
    above = {
        "0.3": len([v for v in cleaned if v >= 0.3]),
        "0.5": len([v for v in cleaned if v >= 0.5]),
        "0.7": len([v for v in cleaned if v >= 0.7]),
    }

    return {
        "mean": statistics.mean(cleaned),
        "min": min(cleaned),
        "max": max(cleaned),
        "stdev": statistics.pstdev(cleaned),
        "count": n,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "histogram": {
            "bin_edges": bin_edges,
            "counts": counts,
        },
        "above_threshold": above,
    }


async def main(dataset_path: str) -> None:
    # 評価用データセットの読み込み
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = [item["question"] for item in data]
    ground_truths = [item["ground_truth"] for item in data]

    all_items: List[Dict[str, Any]] = []

    for idx, (q, gt) in enumerate(zip(questions, ground_truths)):
        try:
            item_result = await evaluate_single_item(idx, q, gt)
            all_items.append(item_result)
        except Exception as e:
            print(f"[local_eval] Error on item {idx}: {e}")

    # 集計
    metric_names = [
        "answer_ground_truth_similarity",
        "answer_context_max_similarity",
        "answer_context_avg_similarity",
        "ground_truth_context_max_similarity",
        "ground_truth_context_avg_similarity",
    ]

    summary: Dict[str, Any] = {"num_items": len(all_items), "metrics": {}}

    for name in metric_names:
        values: List[Optional[float]] = [
            item["metrics"].get(name) for item in all_items if "metrics" in item
        ]
        summary["metrics"][name] = summarize_metric(values)

    # 機械可読な結果 JSON（将来の画面向け）
    results_payload = {
        "summary": summary,
        "items": all_items,
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, ensure_ascii=False, indent=2)

    # 人間向けの簡易 Markdown レポート
    with open(REPORT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("# Local RAG Evaluation Report\n\n")
        f.write(f"- 対象データ数: {summary['num_items']}\n\n")

        f.write("## メトリクス概要\n\n")
        descriptions = {
            "answer_ground_truth_similarity": "回答とグラウンドトゥルースの意味的類似度 (cosine)",
            "answer_context_max_similarity": "回答と最も近いコンテキストの意味的類似度 (最大)",
            "answer_context_avg_similarity": "回答とコンテキスト群の意味的類似度 (平均)",
            "ground_truth_context_max_similarity": "グラウンドトゥルースと最も近いコンテキストの意味的類似度 (最大)",
            "ground_truth_context_avg_similarity": "グラウンドトゥルースとコンテキスト群の意味的類似度 (平均)",
        }

        for name in metric_names:
            stats = summary["metrics"].get(name, {})
            desc = descriptions.get(name, name)
            f.write(f"### {name}\n\n")
            f.write(f"- 説明: {desc}\n")
            f.write(f"- 件数: {stats.get('count')}\n")
            f.write(f"- 平均: {stats.get('mean')}\n")
            f.write(f"- 最小: {stats.get('min')}\n")
            f.write(f"- 最大: {stats.get('max')}\n")
            f.write(f"- 標準偏差: {stats.get('stdev')}\n")

            # パーセンタイル情報（中央値など）
            f.write(f"- p25: {stats.get('p25')}\n")
            f.write(f"- p50(中央値): {stats.get('p50')}\n")
            f.write(f"- p75: {stats.get('p75')}\n")

            # 閾値ごとの件数・割合（ざっくりグラフ用イメージ）
            above = stats.get("above_threshold") or {}
            count = stats.get("count") or 0

            def ratio(key: str) -> Optional[float]:
                v = above.get(key)
                if not count or v is None:
                    return None
                return v / count

            ge03 = above.get("0.3")
            ge05 = above.get("0.5")
            ge07 = above.get("0.7")

            f.write(f"- 0.3以上の件数 / 割合: {ge03} / {ratio('0.3')}\n")
            f.write(f"- 0.5以上の件数 / 割合: {ge05} / {ratio('0.5')}\n")
            f.write(f"- 0.7以上の件数 / 割合: {ge07} / {ratio('0.7')}\n\n")

    print("[local_eval] Summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[local_eval] JSON results saved to {RESULTS_JSON_PATH}")
    print(f"[local_eval] Markdown report saved to {REPORT_MD_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run local RAG evaluation on a given eval_dataset JSON file.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_PATH,
        help="評価用データセットの JSON パス (デフォルト: eval_dataset.json)",
    )
    args = parser.parse_args()
    asyncio.run(main(args.dataset))
