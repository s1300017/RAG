import asyncio
import json
import glob
import os
import re
from typing import List

import httpx

from src.pipeline import parse_document

# 評価用データセットの出力パス
OUTPUT_PATH = "eval_dataset.json"

# ローカル LLM サービスの URL
LLM_URL = os.getenv("LLM_URL", "http://localhost:8002/generate")


def _japanese_ratio(text: str) -> float:
    """テキスト中の日本語文字(ひらがな・カタカナ・漢字)の割合をざっくり計算する"""
    if not text:
        return 0.0
    total = len(text)
    jp = 0
    for ch in text:
        code = ord(ch)
        # ひらがな / カタカナ / CJK 統合漢字 の簡易判定
        if (
            0x3040 <= code <= 0x30FF  # ひらがな・カタカナ
            or 0x4E00 <= code <= 0x9FFF  # 漢字
        ):
            jp += 1
    return jp / total if total > 0 else 0.0


def _looks_like_question(text: str) -> bool:
    """日本語の質問文らしいかどうかを簡易判定する"""
    if not text:
        return False
    # 「？」「?」が含まれていればかなり質問っぽい
    if "？" in text or "?" in text:
        return True
    # 語尾に「か。」などが来るパターンも一応許容
    return text.endswith("か。") or text.endswith("か")


def _is_too_generic_pdf_question(text: str) -> bool:
    """PDF 由来の質問が抽象的すぎるかどうかを簡易判定する"""
    if not text:
        return True
    generic_patterns = [
        "このテキストは",
        "この文章は",
        "このコンテキストは",
        "この要約は",
        "何についての情報なのでしょうか",
        "何についての情報ですか",
        "何について述べていますか",
        "何について書かれていますか",
        "どのような研究ですか",
        "どのような内容ですか",
        "何がテストされている",
        "何が評価されている",
        "何が行われている",
        "何が行なわれている",
        "何が実行されている",
        "何が起こっている",
        "何をテスト",
        "何を評価",
        "何について",
    ]
    for p in generic_patterns:
        if p in text:
            return True
    return False


async def _translate_qa_to_japanese(question: str, answer: str) -> tuple[str, str] | None:
    """質問と回答を日本語に翻訳して整形する"""
    prompt = (
        "次の質問と回答は英語または複数言語で書かれています。"
        "これらの意味を保ったまま、自然な日本語の質問文と回答文にしてください。\n\n"
        "必ず次の2行だけを出力してください。\n"
        "1行目: 'Q: ' に続けて日本語の質問文\n"
        "2行目: 'A: ' に続けて日本語の回答文\n\n"
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer}\n"
    )
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 256, "temperature": 0.3},
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("generated_text", "")
    except Exception as e:
        print(f"[_translate_qa_to_japanese] LLM 呼び出しエラー: {e}")
        return None

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    q_jp: str | None = None
    a_jp: str | None = None
    for line in lines:
        if line.startswith("Q:") or line.startswith("Q ：") or line.startswith("Q："):
            q_jp = line.split(":", 1)[-1].strip()
        elif line.startswith("A:") or line.startswith("A ：") or line.startswith("A："):
            a_jp = line.split(":", 1)[-1].strip()

    if not q_jp or not a_jp:
        return None
    # ここでは日本語割合による厳しいチェックは行わず、
    # プロンプトに従って日本語になっていることを前提に採用する
    return q_jp, a_jp


async def _summarize_chunk_to_japanese(chunk: str) -> str | None:
    """チャンク内容を日本語の短い要約に変換する"""
    base_text = chunk.strip()
    if not base_text:
        return None
    text = base_text
    if len(text) > 800:
        text = text[:800]
    prompt = (
        "次のテキストの内容を、日本語で1〜2文の要約にしてください。\n\n"
        "テキスト:\n" + text
    )
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 256, "temperature": 0.3},
            )
            resp.raise_for_status()
            data = resp.json()
            summary = data.get("generated_text", "").strip()
    except Exception as e:
        print(f"[_summarize_chunk_to_japanese] LLM 呼び出しエラー: {e}")
        return None

    if not summary:
        return None

    # 要約結果が英語だらけの場合は ground_truth として使わない
    if _japanese_ratio(summary) < 0.5:
        print(f"[_summarize_chunk_to_japanese] 日本語成分が少なすぎる要約のため破棄します: {summary[:80]}")
        return None

    return summary


async def _extract_key_facts_from_pdf_chunk(chunk: str, max_facts: int = 3) -> list[str]:
    """PDF チャンクから重要な事実文を日本語で 1〜max_facts 個抽出する。"""
    base_text = chunk.strip()
    if not base_text:
        return []
    text = base_text
    if len(text) > 800:
        text = text[:800]

    prompt = (
        "次のテキストの内容を読み、重要な事実・主張・結果を日本語で"
        f"1〜{max_facts}個、1文ずつ箇条書きで抽出してください。\n\n"
        "出力フォーマット(厳守):\n"
        "- 1行につき1つの事実文だけを書くこと。\n"
        "- 各行の先頭に『- 』を付けること。\n"
        "- それ以外の説明文や前置きは書かないこと。\n\n"
        "テキスト:\n"
        "----------------\n"
        f"{text}\n"
        "----------------\n"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 256, "temperature": 0.3},
            )
            resp.raise_for_status()
            data = resp.json()
            raw = data.get("generated_text", "").strip()
    except Exception as e:
        print(f"[_extract_key_facts_from_pdf_chunk] LLM 呼び出しエラー: {e}")
        return []

    if not raw:
        return []

    facts: list[str] = []
    for line in raw.splitlines():
        l = line.strip()
        if not l:
            continue
        # 先頭の箇条書き記号を除去
        l = l.lstrip("-").strip()
        if len(l) < 8:
            continue
        if _japanese_ratio(l) < 0.5:
            continue
        facts.append(l)

    # 重複を削りつつ最大 max_facts 個に制限
    unique: list[str] = []
    seen: set[str] = set()
    for f in facts:
        if f in seen:
            continue
        seen.add(f)
        unique.append(f)
        if len(unique) >= max_facts:
            break

    return unique


async def _generate_question_from_fact(chunk: str, fact: str) -> str | None:
    """事実文 fact を、その内容を尋ねる日本語疑問文に書き換える。"""
    # Plan A では、チャンク全体の文脈よりも fact 自体を直接質問文に変換する方が安定するため、
    # ここでは chunk はプロンプトに含めず、fact の書き換えに集中させる。

    prompt = (
        "次の事実文を、その内容を尋ねる自然な日本語の疑問文に1つだけ書き換えてください。\n\n"
        "制約:\n"
        "- 事実文に含まれる語句をできるだけそのまま質問文にも含めること。\n"
        "- 質問文は必ず『？』で終わること。\n"
        "- 『このテキスト』『この文章』のような抽象的な主語は使わないこと。\n"
        "- 質問文のみを1行で出力し、説明や回答は書かないこと。\n\n"
        f"事実文:\n{fact}\n\n"
        "質問:\n"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 96, "temperature": 0.3},
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("generated_text", "").strip()
    except Exception as e:
        print(f"[_generate_question_from_fact] LLM 呼び出しエラー: {e}")
        return None

    if not text:
        return None

    question = text.splitlines()[0].strip()
    import re
    question = re.sub(r"^[0-9]+\.\s*", "", question)
    question = re.sub(r"^(Q|Question|質問)[:：]\s*", "", question, flags=re.IGNORECASE)

    if not _looks_like_question(question) or _is_too_generic_pdf_question(question):
        print(f"[_generate_question_from_fact] 質問が不適切のためスキップします: {question}")
        return None

    return question


async def _generate_question_from_pdf_chunk(chunk: str) -> str | None:
    if len(chunk) > 800:
        chunk = chunk[:800]

    prompt = (
        "以下はPDFから抽出されたテキストの一部です（英語が含まれる場合や、文字化け・スペース不足がある場合があります）。\n"
        "このテキストの内容を理解し、それに関する**日本語の具体的な質問文**を1つ作成してください。\n\n"
        "制約事項:\n"
        "1. テキストが英語であっても、**質問は必ず日本語**で作成すること。\n"
        "2. 「このテキストは...」「著者は...」のような抽象的な表現は避け、テキスト内の具体的な用語（技術名、数値、手法など）を使用した質問にすること。\n"
        "3. 質問文のみを出力し、回答や余計な説明は含めないこと。\n\n"
        "テキスト:\n"
        "----------------\n"
        f"{chunk}\n"
        "----------------\n\n"
        "質問:\n"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 128, "temperature": 0.5},
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("generated_text", "").strip()
    except Exception as e:
        print(f"[_generate_question_from_pdf_chunk] LLM 呼び出しエラー: {e}")
        return None

    if not text:
        return None

    question = text.splitlines()[0].strip()
    # Clean up numbering or prefixes
    import re
    question = re.sub(r"^[0-9]+\.\s*", "", question)
    question = re.sub(r"^(Q|Question|質問)[:：]\s*", "", question, flags=re.IGNORECASE)

    # LLM が返した文が「疑問文になっていない」または「抽象的すぎる」場合でも、
    # すぐに捨てずに再生成プロンプトに回して、具体的な質問文へのリライトを試みる
    need_refine = False
    if not _looks_like_question(question):
        print(f"[_generate_question_from_pdf_chunk] 疑問文として認識できません (再生成を試みます): {question}")
        need_refine = True
    elif _is_too_generic_pdf_question(question):
        print(f"[_generate_question_from_pdf_chunk] 質問が抽象的すぎます。再生成を試みます: {question}")
        need_refine = True

    if need_refine:
        refine_prompt = (
            "以下はPDFから抽出されたテキストの一部と、質問として不適切な文の例です。\n"
            "この例を踏まえて、テキスト内の具体的な用語や指標に基づいた、自然な日本語の質問文を1つ作り直してください。\n\n"
            "制約:\n"
            "- 『このテキスト』『この文章』などのあいまいな主語を使わないこと。\n"
            "- テキスト内に現れる用語（例: モデル名、手法名、スコア、chunk size など）を主語や目的語に含めること。\n"
            "- 質問文のみを1行で出力し、説明や回答は書かないこと。\n\n"
            f"不適切な文の例:\n{question}\n\n"
            "テキスト:\n"
            "----------------\n"
            f"{chunk}\n"
            "----------------\n\n"
            "新しい質問:\n"
        )
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    LLM_URL,
                    json={"prompt": refine_prompt, "max_tokens": 128, "temperature": 0.5},
                )
                resp.raise_for_status()
                data = resp.json()
                text2 = data.get("generated_text", "").strip()
        except Exception as e:
            print(f"[_generate_question_from_pdf_chunk] 再生成用 LLM 呼び出しエラー: {e}")
            return None

        if not text2:
            return None

        question2 = text2.splitlines()[0].strip()
        question2 = re.sub(r"^[0-9]+\.\s*", "", question2)
        question2 = re.sub(r"^(Q|Question|質問)[:：]\s*", "", question2, flags=re.IGNORECASE)

        if not _looks_like_question(question2) or _is_too_generic_pdf_question(question2):
            print(f"[_generate_question_from_pdf_chunk] 再生成後も質問が不適切のためスキップします: {question2}")
            return None

        question = question2

    return question


async def _generate_answer_from_pdf_chunk(chunk: str, question: str) -> str | None:
    if len(chunk) > 800:
        chunk = chunk[:800]

    prompt = (
        "以下はPDFから抽出されたテキストの一部（英語含む）と、それに関する質問です。\n"
        "テキストの内容に基づいて、**日本語で簡潔に回答**してください。\n\n"
        "制約事項:\n"
        "1. テキストが英語であっても、**回答は必ず日本語**で記述すること。\n"
        "2. テキストに書かれている事実のみに基づき、1〜3文程度で記述すること。\n"
        "3. 回答文のみを出力し、余計な説明は含めないこと。\n\n"
        "テキスト:\n"
        "----------------\n"
        f"{chunk}\n"
        "----------------\n\n"
        f"質問: {question}\n\n"
        "回答:\n"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 196, "temperature": 0.5},
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("generated_text", "").strip()
    except Exception as e:
        print(f"[_generate_answer_from_pdf_chunk] LLM 呼び出しエラー: {e}")
        return None

    if not text:
        return None

    answer = text.splitlines()[0].strip()
    # Clean up prefixes
    answer = re.sub(r"^[0-9]+\.\s*", "", answer)
    answer = re.sub(r"^(A|Answer|回答|回答文)[:：]\s*", "", answer, flags=re.IGNORECASE)
    
    return answer


async def _generate_pdf_qa_genquest(chunk: str) -> dict | None:
    """GenQuest-RAG 風の answer-aware 質問生成を行い、日本語の Q&A を返す。"""
    if len(chunk) > 800:
        chunk = chunk[:800]

    prompt = (
        "以下のテキストから、重要な事実を1つ選んでください。\n"
        "その事実（答えとなる部分）を <h> と <h> で囲って1行で示した後、\n"
        "その <h> 部分を『答え』とする日本語の質問文と回答文を作成してください。\n\n"
        "出力フォーマット(厳守):\n"
        "<h> 答えとなる部分 <h>\n"
        "Q: 日本語の質問文\n"
        "A: 日本語の1〜2文の回答文\n\n"
        "制約:\n"
        "- 質問文は必ず『？』で終わる自然な日本語の疑問文にすること。\n"
        "- 『このテキストは〜』のような抽象的な質問ではなく、<h> 内の具体的な用語を含めること。\n"
        "- 上記3行以外のテキストは出力しないこと。\n\n"
        "テキスト:\n" "```" f"{chunk}" "```"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 256, "temperature": 0.3},
            )
            resp.raise_for_status()
            data = resp.json()
            raw = data.get("generated_text", "").strip()
    except Exception as e:
        print(f"[_generate_pdf_qa_genquest] LLM 呼び出しエラー: {e}")
        return None

    if not raw:
        return None

    # 行ごとに分割して Q/A を抽出
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    question: str | None = None
    answer: str | None = None

    for l in lines:
        if l.startswith("Q:") or l.startswith("Q ：") or l.startswith("Q："):
            question = l.split(":", 1)[-1].strip()
        elif l.startswith("A:") or l.startswith("A ：") or l.startswith("A："):
            answer = l.split(":", 1)[-1].strip()

    if not question or not answer:
        preview = raw.replace("\n", " ")[:120]
        print(f"[_generate_pdf_qa_genquest] Q/A 抽出に失敗しました。出力プレビュー: {preview}")
        return None

    # 質問の整形と品質チェック
    import re
    question = re.sub(r"^[0-9]+\.\s*", "", question)
    question = re.sub(r"^(Q|Question|質問)[:：]\s*", "", question, flags=re.IGNORECASE)

    if not _looks_like_question(question) or _is_too_generic_pdf_question(question):
        print(f"[_generate_pdf_qa_genquest] 質問が不適切のためスキップします: {question}")
        return None

    # 回答は日本語の1〜2文を想定し、短すぎる・日本語成分が少ない場合は要約にフォールバック
    if len(answer.strip()) < 10 or _japanese_ratio(answer) < 0.5:
        summary = await _summarize_chunk_to_japanese(chunk)
        if not summary:
            return None
        answer = summary

    return {"question": question, "ground_truth": answer}


async def _generate_pdf_qa_ragqa(chunk: str) -> dict | None:
    """rag-qa の /generate/questions 風に topic 付きの Q&A を1件生成する。"""
    if len(chunk) > 800:
        chunk = chunk[:800]

    prompt = (
        "以下のテキストに基づいて、RAG QA 用の日本語の自由記述式質問を1つと、その模範解答を1つ作成してください。\n"
        "まずテキストの主題 topic を短くまとめ、その後に質問と回答を考えてください。\n\n"
        "重要: 出力は必ず有効な JSON オブジェクト1つだけとし、前後に説明文やコードブロック(```など)を一切付けないでください。\n\n"
        "出力フォーマット(厳守):\n"
        "{\n"
        "  \"topic\": \"テキストの主題（日本語 10〜30文字程度）\",\n"
        "  \"questions_type\": \"OPEN\",\n"
        "  \"question\": \"日本語の質問文\",\n"
        "  \"answer\": \"日本語の1〜2文の回答文\"\n"
        "}\n\n"
        "テキスト:\n" "```" f"{chunk}" "```"
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 256, "temperature": 0.3},
            )
            resp.raise_for_status()
            data = resp.json()
            raw = data.get("generated_text", "").strip()
    except Exception as e:
        print(f"[_generate_pdf_qa_ragqa] LLM 呼び出しエラー: {e}")
        return None

    if not raw:
        return None

    cleaned = raw
    if "```" in cleaned:
        parts = cleaned.split("```")
        if len(parts) >= 3:
            cleaned = parts[1]

    try:
        obj = json.loads(cleaned)
    except Exception as e:
        print(f"[_generate_pdf_qa_ragqa] JSON パースエラー: {e} raw={raw[:200]}")
        return None

    if not isinstance(obj, dict):
        return None

    question = str(obj.get("question", "")).strip()
    answer = str(obj.get("answer", "")).strip()

    if not question or not answer:
        return None

    import re
    question = re.sub(r"^[0-9]+\.\s*", "", question)
    question = re.sub(r"^(Q|Question|質問)[:：]\s*", "", question, flags=re.IGNORECASE)

    if not _looks_like_question(question) or _is_too_generic_pdf_question(question):
        print(f"[_generate_pdf_qa_ragqa] 質問が不適切のためスキップします: {question}")
        return None

    if len(answer.strip()) < 10 or _japanese_ratio(answer) < 0.5:
        summary = await _summarize_chunk_to_japanese(chunk)
        if not summary:
            return None
        answer = summary

    return {"question": question, "ground_truth": answer}


async def generate_pdf_qa_from_chunk(chunk: str, qg_mode: str = "baseline") -> dict | None:
    """PDF 由来チャンクから日本語の質問と ground_truth を生成する。

    - 質問: チャンク内容に基づく日本語の具体的な質問文
    - ground_truth: その質問に対応する、日本語の短いセンテンス（できるだけテキスト内容に忠実）

    まず qg_mode に応じた専用ロジックを試し、失敗した場合は従来ロジックにフォールバックする。
    """
    if qg_mode == "genquest":
        qa = await _generate_pdf_qa_genquest(chunk)
        if qa is not None:
            return qa
        print("[generate_pdf_qa_from_chunk] genquest モードでの生成に失敗したため、baseline にフォールバックします")
    elif qg_mode == "ragqa":
        qa = await _generate_pdf_qa_ragqa(chunk)
        if qa is not None:
            return qa
        print("[generate_pdf_qa_from_chunk] ragqa モードでの生成に失敗したため、baseline にフォールバックします")

    # ここからは従来の baseline ロジック

    # Plan A: まずチャンクから重要な事実文を抽出し、
    # その事実を答えとする質問を生成する (answer-aware QG)
    facts = await _extract_key_facts_from_pdf_chunk(chunk, max_facts=3)
    for fact in facts:
        q = await _generate_question_from_fact(chunk, fact)
        if q:
            return {"question": q, "ground_truth": fact}

    question = await _generate_question_from_pdf_chunk(chunk)
    if not question:
        return None

    answer = await _generate_answer_from_pdf_chunk(chunk, question)
    if not answer:
        # 回答が生成できなかった場合は、日本語要約を ground_truth として使う
        summary = await _summarize_chunk_to_japanese(chunk)
        if not summary:
            return None
        return {"question": question, "ground_truth": summary}

    # 回答の品質チェック: 短すぎる / 日本語成分が少ない / テンプレ的 なら NG
    normalized = answer.strip()
    bad = False
    if len(normalized) < 20:
        bad = True
    if _japanese_ratio(normalized) < 0.5:
        bad = True

    generic_patterns = [
        "このテキストは",
        "この要約は",
        "このコンテキストは",
        "この文章は",
    ]
    if any(p in normalized for p in generic_patterns):
        bad = True

    if bad:
        # 質の低い回答の場合は、チャンク全体の日本語要約を ground_truth として採用する
        summary = await _summarize_chunk_to_japanese(chunk)
        if summary:
            answer = summary
        else:
            return None

    return {"question": question, "ground_truth": answer}


async def generate_qa_from_chunk(
    chunk: str,
    jp_ratio_threshold: float = 0.2,
    enforce_japanese: bool = True,
) -> dict | None:
    """1つのテキストチャンクから質問と模範解答を生成する

    ローカル LLM サービスにプロンプトを投げて、
    質問(Q)と回答(A)のペアを作成する。
    """
    # チャンクが長すぎる場合は先頭部分だけを使う（LLM への負荷軽減）
    if len(chunk) > 800:
        chunk = chunk[:800]

    # LLM へのプロンプト（日本語）
    prompt = (
        "以下のコンテキストを読み、その内容に基づいて日本語で1つだけ良質な質問と、"
        "その質問に対する正確で簡潔な模範解答を作成してください。\n\n"
        "制約:\n"
        "- 質問文は必ず日本語の疑問文にし、『〜は何ですか？』『〜はどれですか？』などの形にしてください。\n"
        "- ただし『このテキストは何について述べていますか？』のような曖昧で抽象的な質問は使わず、"
        "  コンテキスト内に現れる具体的な用語・主張・結果などを含んだ質問にしてください。\n"
        "- 回答はコンテキストに書かれている事実に忠実で、50〜150文字程度の短い文にしてください。\n"
        "- 回答にコンテキストに存在しない事実を追加しないでください。\n\n"
        "出力フォーマット(厳守):\n"
        "Q: 質問文\n"
        "A: 回答文\n\n"
        "コンテキスト:\n" + chunk
    )

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                LLM_URL,
                json={"prompt": prompt, "max_tokens": 256, "temperature": 0.3},
            )
            resp.raise_for_status()
            data = resp.json()
            # llm_service.py 側のレスポンスキーに合わせる
            text = data.get("generated_text", "")
    except Exception as e:
        print(f"[generate_qa_from_chunk] LLM 呼び出しエラー: {e}")
        return None

    # 行ごとに分割して Q/A を抽出
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    question: str | None = None
    answer: str | None = None

    for line in lines:
        if line.startswith("Q:") or line.startswith("Q ：") or line.startswith("Q："):
            question = line.split(":", 1)[-1].strip()
        elif line.startswith("A:") or line.startswith("A ：") or line.startswith("A："):
            answer = line.split(":", 1)[-1].strip()

    # フォーマット通りに取れなかった場合のフォールバック
    if (not question or not answer) and lines:
        # 先頭行を質問、それ以外を回答とみなす（最低限のフォールバック）
        if not question:
            question = lines[0]
        if not answer:
            if len(lines) >= 2:
                answer = " ".join(lines[1:]).strip()
            else:
                # 1 行しかない場合は、その行全体を回答として扱う
                answer = lines[0]

    # 抽出した Q/A が妥当か確認し、ダメならフォールバックで生成する
    bad = False
    if not question or not answer:
        bad = True
    elif enforce_japanese:
        # 日本語ドキュメントの場合だけ、日本語らしさ・日本語割合を厳しめにチェックする
        if not _looks_like_question(question):
            bad = True
        elif _japanese_ratio(question) < jp_ratio_threshold or _japanese_ratio(answer) < jp_ratio_threshold:
            bad = True

    if bad:
        # LLM 出力に基づく Q/A 抽出がうまくいかなかった場合は、
        # シンプルな日本語要約ベースの QA を作る
        summary = await _summarize_chunk_to_japanese(chunk)
        if not summary:
            preview = text.replace("\n", " ")[:200]
            print(f"[generate_qa_from_chunk] Q/A 生成失敗。出力プレビュー: {preview}")
            return None

        question = "この要約は何について説明していますか？"
        answer = summary
        return {"question": question, "ground_truth": answer}

    # ここまで来た場合は、何らかの Q/A は得られているので、
    # 必要に応じて日本語に翻訳してから返す
    if _japanese_ratio(question) < 0.5 or _japanese_ratio(answer) < 0.5:
        translated = await _translate_qa_to_japanese(question, answer)
        if translated is not None:
            question, answer = translated
        else:
            # 翻訳にも失敗した場合は、日本語要約ベースの QA にフォールバックする
            summary = await _summarize_chunk_to_japanese(chunk)
            if not summary:
                print("[generate_qa_from_chunk] 日本語翻訳と要約の両方に失敗しました。スキップします。")
                return None
            question = "この要約は何について説明していますか？"
            answer = summary

    return {"question": question, "ground_truth": answer}


async def build_dataset(
    file_paths: List[str],
    max_questions_per_doc: int = 3,
    min_japanese_ratio: float = 0.1,
    qg_mode: str = "baseline",
) -> list[dict]:
    """指定されたファイル群から RAGAS 用データセットを構築する"""
    dataset: list[dict] = []
    # 重複した質問は避けるため、これまでに生成した質問を保持する
    seen_questions: set[str] = set()

    for path in file_paths:
        print(f"Processing: {path}")
        is_pdf = path.lower().endswith(".pdf")
        try:
            chunks = await parse_document(path)
        except Exception as e:
            print(f"  parse_document エラー: {e}")
            continue

        if not chunks:
            print("  チャンクが抽出できませんでした")
            continue

        # 日本語成分が少ないチャンクは除外（表・英語だらけの部分を避ける）
        filtered_chunks: list[str] = []
        for c in chunks:
            if (not is_pdf) and _japanese_ratio(c) < min_japanese_ratio:
                continue
            filtered_chunks.append(c)

        if not filtered_chunks:
            print("  日本語をほとんど含むチャンクがありませんでした (スキップ)")
            continue

        # 各ドキュメントから最大 max_questions_per_doc 件まで生成
        selected_chunks = filtered_chunks[:max_questions_per_doc]

        for idx, chunk in enumerate(selected_chunks, start=1):
            print(f"  Generating Q&A for chunk {idx}/{len(selected_chunks)}")
            if is_pdf:
                # PDF の場合は LLM に直接日本語 Q/A を生成させる
                qa = await generate_pdf_qa_from_chunk(chunk, qg_mode=qg_mode)
            else:
                # 日本語ドキュメントの場合は従来のロジックを使う
                qa = await generate_qa_from_chunk(
                    chunk,
                    jp_ratio_threshold=0.2,
                    enforce_japanese=True,
                )
            if qa is None:
                print("    Q&A 生成に失敗 (スキップ)")
                continue

            q_text = qa.get("question", "")
            if q_text in seen_questions:
                print("    同一内容の質問が既に存在するためスキップします")
                continue

            seen_questions.add(q_text)
            dataset.append(qa)

    return dataset


def main() -> None:
    """eval_dataset.json を自動生成するエントリポイント"""
    import argparse

    parser = argparse.ArgumentParser(description="RAGAS 用 eval_dataset.json 自動生成スクリプト")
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
        "--min-jp-ratio",
        type=float,
        default=0.1,
        help="チャンクをQA生成対象とみなす日本語割合の下限 (デフォルト: 0.1)",
    )
    parser.add_argument(
        "--qg-mode",
        type=str,
        default="baseline",
        choices=["baseline", "genquest", "ragqa"],
        help="PDF 用の質問生成モード (baseline|genquest|ragqa)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_PATH,
        help=f"出力ファイルパス (デフォルト: {OUTPUT_PATH})",
    )

    args = parser.parse_args()

    # パスが指定されていない場合は docs/* を使う
    patterns = args.paths or ["docs/*"]
    file_paths: list[str] = []
    for pattern in patterns:
        matched = glob.glob(pattern)
        file_paths.extend(matched)

    # 既存ファイルのみを対象にする
    file_paths = [p for p in file_paths if os.path.isfile(p)]

    if not file_paths:
        print("評価対象のファイルが見つかりませんでした。paths に有効なパスを指定してください。")
        return

    dataset = asyncio.run(
        build_dataset(
            file_paths,
            max_questions_per_doc=args.per_doc,
            min_japanese_ratio=args.min_jp_ratio,
            qg_mode=args.qg_mode,
        )
    )

    if not dataset:
        print("データセットが空です。Q&A 生成に失敗した可能性があります。")
        return

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print(f"\n{len(dataset)} 件の Q&A を {args.output} に出力しました。")


if __name__ == "__main__":
    main()
