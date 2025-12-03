import argparse
import asyncio
import glob
import json
import os
from typing import List

from src.pipeline import parse_document
from src.run_ragas import LocalLLM

# LangChain 1.x 系では LLMChain より LCEL (prompt | llm) 利用が推奨されているため、
# PromptTemplate のみ langchain_core からインポートし、チェーン本体は LCEL で構成する。
from langchain_core.prompts import PromptTemplate  # type: ignore


async def _load_chunks(paths: List[str], max_per_doc: int) -> List[tuple[str, List[str]]]:
    """各ファイルから最大 max_per_doc 個までチャンクを取得する。"""
    result: List[tuple[str, List[str]]] = []
    for path in paths:
        print(f"[llmchain] Processing: {path}")
        try:
            chunks = await parse_document(path)
        except Exception as e:  # noqa: BLE001
            print(f"  parse_document エラー: {e}")
            continue

        if not chunks:
            print("  チャンクが抽出できませんでした")
            continue

        # per-doc の上限管理は build_dataset_with_llmchain 側で行うため、
        # ここではチャンク全体を返す
        result.append((path, chunks))
    return result


def _build_question_chain():
    """LocalLLM をバックエンドにした「質問生成専用」の LCEL チェーンを構築する。"""
    llm = LocalLLM()

    # backend/app/upload_service.py の prompt_q を簡略化し、1問だけ生成するように調整
    template = (
        "あなたはPDF文書の内容を確認する質問を生成する専門アシスタントです。\n"
        "以下の制約を守り、日本語で代表的な質問を1件だけ作成してください。\n"
        "- 質問は具体的かつ本文に直接基づく内容にすること。\n"
        "- 文書に記載がない推測的な質問は避けること。\n"
        "- 質問のみを1行で出力し、他の文は書かないこと。\n\n"
        "### 文書抜粋\n"
        "{context}\n"
    )

    prompt = PromptTemplate(input_variables=["context"], template=template)
    chain = prompt | llm
    return chain


def _parse_question(text: str) -> str | None:
    """質問生成出力から質問文1件を抽出する。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None

    # "Q:" プレフィックスがあれば剥がし、なければ先頭行をそのまま質問とみなす
    first = lines[0]
    if first.startswith("Q:") or first.startswith("Q ：") or first.startswith("Q："):
        question = first.split(":", 1)[-1].strip()
    else:
        question = first

    return question or None


def _build_answer_prompt(context: str, question: str) -> str:
    """build_rag_answer_prompt 相当の回答プロンプトを構築する。"""
    answer_system_prompt = (
        "あなたは日本語のRAGシステムにおける回答エンジンです。以下の制約を厳密に守ってください。\n"
        "- 提供されたコンテキストに含まれる事実のみを用いて回答すること。\n"
        "- 文書内に記載が見つからない場合は『本文に該当記述がありません。』と明示すること。\n"
        "- 回答は自然な日本語で2〜3文以内にまとめること。\n"
        "- 重要な根拠がある場合はその文を要約して含めること。\n"
    ).strip()

    return (
        f"{answer_system_prompt}\n\n"
        f"### コンテキスト\n{context}\n\n"
        f"### 質問\n{question}\n\n"
        "### 回答\n"
    )


def _generate_answer_from_context(context: str, question: str) -> str | None:
    """質問とコンテキストから LocalLLM を使って回答のみを生成する。"""
    llm = LocalLLM()
    prompt = _build_answer_prompt(context, question)

    try:
        # LocalLLM は LangChain LLM なので、呼び出し結果は str を想定
        output = llm.invoke(prompt)
    except Exception as e:  # noqa: BLE001
        print(f"    回答生成エラー: {e}")
        return None

    if not isinstance(output, str):
        output = str(output)

    answer = output.strip()
    if not answer:
        return None

    return answer


async def build_dataset_with_llmchain(
    file_paths: List[str],
    max_questions_per_doc: int,
) -> list[dict]:
    """LangChain の LLMChain + LocalLLM を使って簡易な QA データセットを生成する。"""
    dataset: list[dict] = []

    doc_chunks = await _load_chunks(file_paths, max_questions_per_doc)
    if not doc_chunks:
        return dataset

    q_chain = _build_question_chain()

    for path, chunks in doc_chunks:
        generated_for_doc = 0

        for idx, chunk in enumerate(chunks, start=1):
            if generated_for_doc >= max_questions_per_doc:
                break

            print(f"  [llmchain] Generating Q&A for chunk {idx}/{len(chunks)} in {path}")
            # 1. 質問生成
            try:
                q_output = q_chain.invoke({"context": chunk[:1800]})  # type: ignore[arg-type]
            except Exception as e:  # noqa: BLE001
                print(f"    質問生成エラー: {e}")
                continue

            if not isinstance(q_output, str):
                q_output = str(q_output)

            question = _parse_question(q_output)
            if not question:
                preview = q_output.replace("\n", " ")[:120]
                print(f"    質問抽出に失敗しました。出力プレビュー: {preview}")
                continue

            # 2. 回答生成
            answer = _generate_answer_from_context(chunk[:1800], question)
            if not answer:
                print("    回答生成に失敗しました。スキップします。")
                continue

            dataset.append(
                {
                    "question": question,
                    "ground_truth": answer,
                    "source": path,
                    "chunk_index": idx,
                }
            )

            generated_for_doc += 1

    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangChain の LLMChain + LocalLLM を使って簡易な eval_dataset を生成するスクリプト",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="評価対象ドキュメントのパス (デフォルト: docs/*)",
    )
    parser.add_argument(
        "--per-doc",
        type=int,
        default=3,
        help="各ドキュメントから生成する質問数の上限 (デフォルト: 3)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_dataset_langchain.json",
        help="出力ファイルパス (デフォルト: eval_dataset_langchain.json)",
    )

    args = parser.parse_args()

    patterns = args.paths or ["docs/*"]
    file_paths: List[str] = []
    for pattern in patterns:
        file_paths.extend(glob.glob(pattern))

    file_paths = [p for p in file_paths if os.path.isfile(p)]
    if not file_paths:
        print("評価対象のファイルが見つかりませんでした。paths に有効なパスを指定してください。")
        return

    dataset = asyncio.run(build_dataset_with_llmchain(file_paths, args.per_doc))
    if not dataset:
        print("有効な Q&A を生成できませんでした。")
        return

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"\n{len(dataset)} 件の Q&A を {args.output} に出力しました。")


if __name__ == "__main__":
    main()
