import asyncio
import json
from src.pipeline import answer_query
from src.run_ragas import LocalLLM, LocalEmbeddings
from ragas import evaluate
from ragas.metrics import answer_relevancy, faithfulness, context_precision, context_recall
from ragas.run_config import RunConfig
from datasets import Dataset

async def main():
    # Load one item
    try:
        with open("eval_dataset.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            if not data:
                print("Dataset is empty.")
                return
            item = data[0]
    except FileNotFoundError:
        print("eval_dataset.json not found.")
        return

    print(f"Evaluating single item:\nQuestion: {item['question']}\nGround Truth: {item['ground_truth']}")

    # Get answer
    try:
        result = await answer_query(item['question'])
        print(f"Generated Answer: {result['answer']}")
    except Exception as e:
        print(f"Error generating answer: {e}")
        return

    # Prepare dataset for RAGAS
    ragas_data = {
        "question": [item['question']],
        "answer": [result['answer']],
        "contexts": [result['contexts']],
        "ground_truth": [item['ground_truth']]
    }
    dataset = Dataset.from_dict(ragas_data)

    # Evaluate
    print("Running RAGAS evaluation...")
    try:
        results = evaluate(
            dataset,
            metrics=[answer_relevancy, faithfulness, context_precision, context_recall],
            llm=LocalLLM(),
            embeddings=LocalEmbeddings(),
            raise_exceptions=False,
            run_config=RunConfig(max_workers=1, timeout=240)
        )
        print("\nResults:")
        print(results)
    except Exception as e:
        print(f"Error running evaluation: {e}")

if __name__ == "__main__":
    asyncio.run(main())
