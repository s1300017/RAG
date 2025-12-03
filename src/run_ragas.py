import json
import asyncio
import argparse
import httpx
from typing import Any, List, Optional

# LangChain のバージョン差異に対応したインポート
try:  # 新しい LangChain (langchain_core) 系
    from langchain_core.language_models.llms import LLM
except ImportError:  # 古い LangChain 互換
    from langchain.llms.base import LLM

try:
    from langchain_core.embeddings import Embeddings
except ImportError:
    from langchain.embeddings.base import Embeddings

from src.pipeline import answer_query
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness, context_precision, context_recall
from ragas.run_config import RunConfig
from datasets import Dataset

# Custom LangChain Wrappers for Local Services

class LocalLLM(LLM):
    url: str = "http://localhost:8002/generate"
    
    @property
    def _llm_type(self) -> str:
        return "custom_local"
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None, run_manager: Any = None, **kwargs: Any) -> str:
        try:
            # Add a small delay to reduce load on the local server
            import time
            time.sleep(0.5)
            response = httpx.post(self.url, json={"prompt": prompt}, timeout=120)
            response.raise_for_status()
            data = response.json()
            # llm_service.py は generated_text キーで返す想定だが、
            # 念のため text キーもフォールバックとして見る
            return data.get("generated_text") or data.get("text") or ""
        except Exception as e:
            print(f"LLM Error: {e}")
            return ""

class LocalEmbeddings(Embeddings):
    url: str = "http://localhost:8001/embed"

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            response = httpx.post(self.url, json={"texts": texts}, timeout=60)
            response.raise_for_status()
            return response.json()["embeddings"]
        except Exception as e:
            print(f"Embedding Error: {e}")
            return [[0.0]*384 for _ in texts] # fallback

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


async def main(dataset_path: str) -> None:
    # Load evaluation dataset
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    questions = [item["question"] for item in data]
    ground_truths = [item["ground_truth"] for item in data]
    
    print("Generating answers...")
    ragas_data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }
    
    for q, gt in zip(questions, ground_truths):
        try:
            result = await answer_query(q)
            ragas_data["question"].append(q)
            ragas_data["answer"].append(result["answer"])
            ragas_data["contexts"].append(result["contexts"])
            ragas_data["ground_truth"].append(gt)
        except Exception as e:
            print(f"Error processing question '{q}': {e}")

    # Create HuggingFace Dataset
    dataset = Dataset.from_dict(ragas_data)
    
    print("Running RAGAS evaluation...")
    # Evaluate using ragas metrics
    # Use RunConfig to limit concurrency to 1 to avoid LLM crashes
    # raise_exceptions=False allows partial results even if some calls fail
    results = evaluate(
        dataset,
        metrics=[answer_relevancy, faithfulness, context_precision, context_recall],
        llm=LocalLLM(),
        embeddings=LocalEmbeddings(),
        raise_exceptions=False,
        run_config=RunConfig(max_workers=1, timeout=240)
    )
    
    # Print summary
    print("\nRAGAS Evaluation Results:")
    print(results)
    
    # Save report
    with open("ragas_report.md", "w", encoding="utf-8") as f:
        f.write("# RAGAS Evaluation Report\n\n")
        # results is typically an EvaluationResult object which behaves like a dict of averages
        try:
            # Try to get averages directly
            # If results is EvaluationResult, it should have items() or behave like dict
            if hasattr(results, "items"):
                scores = results
            else:
                scores = dict(results)
                
            for metric, score in scores.items():
                f.write(f"- **{metric}**: {score}\n")
        except Exception as e:
             # Fallback
             print(f"Error writing report: {e}")
             f.write(str(results))
             
    print("\nReport saved to ragas_report.md")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run RAGAS evaluation on a given eval_dataset JSON file.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="eval_dataset.json",
        help="評価用データセットの JSON パス (デフォルト: eval_dataset.json)",
    )
    args = parser.parse_args()
    asyncio.run(main(args.dataset))
