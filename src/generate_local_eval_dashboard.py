import json
from pathlib import Path

# 評価結果 JSON と出力 HTML のパス
RESULTS_JSON_PATH = Path("local_eval_results.json")
DASHBOARD_HTML_PATH = Path("local_eval_dashboard.html")


def main() -> None:
    if not RESULTS_JSON_PATH.exists():
        raise FileNotFoundError(
            f"評価結果ファイルが見つかりません: {RESULTS_JSON_PATH}. 先に `python -m src.run_local_eval` を実行してください。"
        )

    with RESULTS_JSON_PATH.open("r", encoding="utf-8") as f:
        results = json.load(f)

    # JSON をそのまま JS オブジェクトとして埋め込む
    results_json = json.dumps(results, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang=\"ja\">
<head>
  <meta charset=\"UTF-8\">
  <title>Local RAG Evaluation Dashboard</title>
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <script src=\"https://cdn.jsdelivr.net/npm/chart.js\"></script>
  <style>
    body {{
      font-family: system-ui, -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif;
      margin: 16px;
      background-color: #f7f7f7;
      color: #222;
    }}
    h1 {{
      font-size: 1.6rem;
      margin-bottom: 0.5rem;
    }}
    h2 {{
      font-size: 1.2rem;
      margin-top: 2rem;
      margin-bottom: 0.5rem;
    }}
    .card {{
      background: #fff;
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 16px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px;
    }}
    canvas {{
      max-width: 100%;
      max-height: 320px;
    }}
    .metric-list {{
      font-size: 0.9rem;
      line-height: 1.6;
    }}
    .metric-list code {{
      font-size: 0.85rem;
    }}
  </style>
</head>
<body>
  <h1>Local RAG Evaluation Dashboard</h1>
  <p>local_eval_results.json の内容を可視化した簡易ダッシュボードです。</p>

  <div class=\"card\">
    <h2>概要</h2>
    <div id=\"summary-text\" class=\"metric-list\"></div>
  </div>

  <div class=\"grid\">
    <div class=\"card\">
      <h2>メトリクス平均値</h2>
      <canvas id=\"metricMeans\"></canvas>
    </div>
    <div class=\"card\">
      <h2>回答 vs グラウンドトゥルース 類似度ヒストグラム</h2>
      <canvas id=\"answerGtHist\"></canvas>
    </div>
  </div>

  <script>
    const evalData = {results_json};
    const summary = evalData.summary || {{}};
    const metrics = summary.metrics || {{}};
    const metricNames = Object.keys(metrics);

    // 概要テキスト
    const summaryEl = document.getElementById('summary-text');
    const numItems = summary.num_items || 0;
    const lines = [];
    // Python の f文字列と衝突しないように、JS 側はテンプレートリテラルではなく文字列連結を使う
    lines.push('対象データ数: ' + numItems);
    for (const name of metricNames) {{
      const m = metrics[name] || {{}};
      const mean = m.mean != null ? m.mean.toFixed(3) : 'N/A';
      const p50 = m.p50 != null ? m.p50.toFixed(3) : 'N/A';
      const ge05 = (m.above_threshold && m.above_threshold["0.5"]) || 0;
      const count = m.count || 0;
      const ratio05 = count > 0 ? (ge05 / count).toFixed(2) : 'N/A';
      lines.push('<div><code>' + name + '</code>: 平均=' + mean + ', 中央値=' + p50 + ', 0.5以上の割合=' + ratio05 + '</div>');
    }}
    // HTML として表示するため、行の区切りは <br/> にする
    summaryEl.innerHTML = lines.join('<br/>');

    // メトリクス平均値の棒グラフ
    const meanLabels = metricNames;
    const meanData = metricNames.map(name => {{
      const m = metrics[name] || {{}};
      return m.mean != null ? m.mean : 0;
    }});

    const ctxMeans = document.getElementById('metricMeans').getContext('2d');
    new Chart(ctxMeans, {{
      type: 'bar',
      data: {{
        labels: meanLabels,
        datasets: [{{
          label: 'mean',
          data: meanData,
          backgroundColor: 'rgba(54, 162, 235, 0.6)',
          borderColor: 'rgba(54, 162, 235, 1)',
          borderWidth: 1,
        }}],
      }},
      options: {{
        responsive: true,
        scales: {{
          y: {{
            beginAtZero: true,
            max: 1,
          }},
        }},
      }},
    }});

    // answer_ground_truth_similarity のヒストグラム
    const agt = metrics['answer_ground_truth_similarity'] || {{}};
    const hist = agt.histogram || {{ bin_edges: [], counts: [] }};
    const histLabels = [];
    for (let i = 0; i < hist.bin_edges.length - 1; i++) {{
      const a = hist.bin_edges[i];
      const b = hist.bin_edges[i + 1];
      histLabels.push(a.toFixed(1) + '〜' + b.toFixed(1));
    }}
    const histData = hist.counts || [];

    const ctxHist = document.getElementById('answerGtHist').getContext('2d');
    new Chart(ctxHist, {{
      type: 'bar',
      data: {{
        labels: histLabels,
        datasets: [{{
          label: '件数',
          data: histData,
          backgroundColor: 'rgba(255, 159, 64, 0.6)',
          borderColor: 'rgba(255, 159, 64, 1)',
          borderWidth: 1,
        }}],
      }},
      options: {{
        responsive: true,
        scales: {{
          y: {{
            beginAtZero: true,
            ticks: {{ stepSize: 1 }},
          }},
        }},
      }},
    }});
  </script>
</body>
</html>
"""

    DASHBOARD_HTML_PATH.write_text(html, encoding="utf-8")
    print(f"Dashboard written to {DASHBOARD_HTML_PATH}")


if __name__ == "__main__":
    main()
