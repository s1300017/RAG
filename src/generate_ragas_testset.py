import argparse
import asyncio
import glob
import json
import os
from typing import List

try:
    # 新しい LangChain (langchain_core) 系
    from langchain_core.documents import Document
except ImportError:
    try:
        # 一部バージョンの LangChain では schema 直下に Document がある
        from langchain.schema import Document
    except ImportError:
        # さらに古い LangChain では docstore.document にある
        from langchain.docstore.document import Document

# ragas のバージョンによって TestsetGenerator の場所が違うのでフォールバックする
try:
    # v0.2 以降想定
    from ragas.testset import TestsetGenerator
    USING_NEW_RAGAS_TESTSET = True
except ImportError:
    # v0.1 系想定
    from ragas.testset.generator import TestsetGenerator
    USING_NEW_RAGAS_TESTSET = False

# evolutions（simple など）は v0.1 では存在し、v0.2 では省略されている可能性がある
try:
    from ragas.testset.evolutions import simple
except Exception:
    simple = None

from src.pipeline import parse_document
from src.run_ragas import LocalLLM, LocalEmbeddings


def create_openai_llm_and_embeddings():
    """OpenAI (GPT) を使うための LangChain LLM / Embedding を生成するヘルパー。

    戻り値はあくまで LangChain の ChatOpenAI / OpenAIEmbeddings とし、
    RAGAS 用のラッパー適用は呼び出し側 (main) で行う。

    - 優先して新しい `langchain_openai` を使う
    - なければ古い `langchain` の ChatOpenAI / OpenAIEmbeddings を試す
    - どちらも無ければ RuntimeError を投げて呼び出し側でメッセージを出す
    """
    chat_model_name = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    embed_model_name = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    try:
        # 新しい分割パッケージ
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        generator_llm = ChatOpenAI(model=chat_model_name, temperature=0.2)
        critic_llm = ChatOpenAI(model=chat_model_name, temperature=0.0)
        embeddings = OpenAIEmbeddings(model=embed_model_name)
        return generator_llm, critic_llm, embeddings
    except ImportError:
        pass

    try:
        # 旧来の langchain 直下の OpenAI 連携
        from langchain.chat_models import ChatOpenAI  # type: ignore
        from langchain.embeddings import OpenAIEmbeddings  # type: ignore

        generator_llm = ChatOpenAI(model_name=chat_model_name, temperature=0.2)
        critic_llm = ChatOpenAI(model_name=chat_model_name, temperature=0.0)
        # 古い OpenAIEmbeddings は model_name を取らない場合もあるので、素のまま生成
        try:
            embeddings = OpenAIEmbeddings(model=embed_model_name)
        except TypeError:
            embeddings = OpenAIEmbeddings()
        return generator_llm, critic_llm, embeddings
    except ImportError as e:
        raise RuntimeError(
            "OpenAI backend was selected, but langchain-openai / langchain OpenAI integration "
            "is not installed. Please install 'langchain-openai' or 'langchain[openai]'."
        ) from e


async def _load_documents_async(paths: List[str]) -> List[Document]:
    """docs/* 以下のファイルを parse_document で解析し、LangChain Document に変換する。"""
    documents: List[Document] = []

    for path in paths:
        try:
            chunks = await parse_document(path)
        except Exception as e:
            print(f"[generate_ragas_testset] parse_document error for {path}: {e}")
            continue

        if not chunks:
            print(f"[generate_ragas_testset] no chunks for {path}, skipping")
            continue

        # 既存のパイプラインで作られたチャンクを 1 つの Document にまとめる
        content = "\n\n".join(chunks)
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": path,
                    # ragas のドキュメント生成ロジックは metadata["filename"] を参照する
                    "filename": os.path.basename(path),
                },
            )
        )

    return documents


def load_documents(paths: List[str]) -> List[Document]:
    """非同期の parse_document をまとめて呼び出す同期ラッパー。"""
    if not paths:
        return []

    return asyncio.run(_load_documents_async(paths))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAGAS TestsetGenerator を使って synthetic testset を生成するスクリプト",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="評価用ドキュメントのパス (デフォルト: docs/*)",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=5,
        help="生成するテストセットの件数 (デフォルト: 5)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["local", "openai"],
        default="local",
        help="synthetic 生成に使うバックエンド LLM。local=ローカルLLM(Ollama等)、openai=OpenAI GPT (デフォルト: gpt-4o-mini)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_dataset_ragas_synth.json",
        help="出力ファイルパス (デフォルト: eval_dataset_ragas_synth.json)",
    )

    args = parser.parse_args()

    # パスが指定されていない場合は docs/* を使う
    patterns = args.paths or ["docs/*"]
    file_paths: List[str] = []
    for pattern in patterns:
        matched = glob.glob(pattern)
        file_paths.extend(matched)

    file_paths = [p for p in file_paths if os.path.isfile(p)]

    if not file_paths:
        print("評価対象のファイルが見つかりませんでした。paths に有効なパスを指定してください。")
        return

    print(f"Loading documents from {len(file_paths)} files...")
    docs = load_documents(file_paths)
    if not docs:
        print("Document ロードに失敗しました。")
        return

    # backend に応じて LLM / Embeddings を切り替える
    if args.backend == "local":
        # 既存の run_ragas.py で定義したローカル LLM / Embeddings をそのまま利用
        generator_llm = LocalLLM()
        critic_llm = LocalLLM()
        embeddings = LocalEmbeddings()
    else:
        # OpenAI (GPT) バックエンド
        try:
            generator_llm, critic_llm, embeddings = create_openai_llm_and_embeddings()
        except RuntimeError as e:
            print(f"OpenAI backend error: {e}")
            return

    # ragas v0.1 系: TestsetGenerator.from_langchain(...)
    # ragas v0.2+ 系: TestsetGenerator(llm=..., embedding_model=...)
    try:
        if USING_NEW_RAGAS_TESTSET:
            # 新しい ragas.testset は Ragas 独自の LLM / Embedding 抽象を期待する
            try:
                from ragas.llms import LangchainLLMWrapper
                from ragas.embeddings import LangchainEmbeddingsWrapper
            except ImportError as e:
                print(
                    "Current ragas version expects its own LLM/Embedding types, "
                    "but Langchain wrappers are not available. Please install a "
                    "ragas version with Langchain support or downgrade to 0.1.x."
                )
                return

            ragas_llm = LangchainLLMWrapper(generator_llm)
            ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
            generator = TestsetGenerator(
                llm=ragas_llm,
                embedding_model=ragas_embeddings,
            )
        else:
            # 旧バージョンは from_langchain を優先
            if hasattr(TestsetGenerator, "from_langchain"):
                generator = TestsetGenerator.from_langchain(
                    generator_llm,
                    critic_llm,
                    embeddings,
                )
            else:
                generator = TestsetGenerator(
                    llm=generator_llm,
                    embedding_model=embeddings,
                )
    except Exception as e:
        print(f"[generate_ragas_testset] Failed to init TestsetGenerator: {e}")
        return

    print("Generating synthetic testset with RAGAS TestsetGenerator...")
    try:
        # simple evolution が利用可能な場合のみ distributions を指定
        extra_kwargs = {}
        if simple is not None:
            # simple evolution のみを 100% にして、シンプルな fact ベースの質問を生成する
            extra_kwargs["distributions"] = {simple: 1.0}

        # test_size / testset_size のどちらにも対応できるよう、第二引数は位置引数で渡す
        testset = generator.generate_with_langchain_docs(
            docs,
            args.test_size,
            **extra_kwargs,
        )
    except Exception as e:
        print(f"[generate_ragas_testset] TestsetGenerator error: {e}")
        return

    try:
        df = testset.to_pandas()
    except Exception as e:
        print(f"[generate_ragas_testset] to_pandas error: {e}")
        return

    # RAGAS の synthetic testset は通常 question / contexts / ground_truth などを含むが、
    # バージョンによって列名が変わる可能性があるため、一度 DataFrame の構造を確認する。
    print("[generate_ragas_testset] DataFrame columns:", list(df.columns))
    try:
        print("[generate_ragas_testset] head():")
        print(df.head().to_markdown())
    except Exception:
        # to_markdown が無い場合は単純な文字列表現だけ出す
        print(df.head())

    # まずは従来通り question / ground_truth 列を前提とした抽出を試みる
    records = []
    for _, row in df.iterrows():
        q = str(row.get("question", "")).strip()
        gt = str(row.get("ground_truth", "")).strip()
        if not q or not gt:
            continue
        records.append({"question": q, "ground_truth": gt})

    if not records:
        print("生成されたテストセットに有効な question/ground_truth がありませんでした。上記の DataFrame 構造を参考に、列名のマッピングを調整してください。")
        return

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\n{len(records)} 件の synthetic QA を {args.output} に出力しました。")


if __name__ == "__main__":
    main()
