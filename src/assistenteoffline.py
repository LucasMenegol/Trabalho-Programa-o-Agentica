import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import requests
from pypdf import PdfReader
from rank_bm25 import BM25Okapi


@dataclass
class Chunk:
    source: str
    page: int
    text: str
    raw_text: Optional[str] = None


RESISTANCE_CLASSES = {"8.8", "10.9", "12.9", "4.6", "5.6", "5.8"}

_UNIT_ALIASES = {
    "nm": "nm",
    "n·m": "nm",
    "n.m": "nm",
    "kgf·m": "kgfm",
    "kgf.m": "kgfm",
    "kgfm": "kgfm",
}

_TIME_UNIT_RE = re.compile(
    r"\b(?:h|hr|hrs|hora|horas|dia|dias|ano|anos|uso|reaperto)\b",
    flags=re.IGNORECASE,
)


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zà-ú0-9]+", text.lower())


def _clean_page_layout(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        norm = re.sub(r"[ \t]+", " ", line).strip()
        if norm:
            lines.append(norm)
    return "\n".join(lines)


def _split_layout_columns(line: str, min_gap: int = 2) -> List[tuple[int, int, str]]:
    """Retorna (start_col, end_col, texto) preservando posições horizontais do layout."""
    spans: List[tuple[int, int, str]] = []
    gap_pat = re.compile(rf"(?: |\t){{{min_gap},}}")
    pos = 0
    for m in gap_pat.finditer(line):
        seg = line[pos : m.start()].strip()
        if seg:
            spans.append((pos, m.start(), seg))
        pos = m.end()
    tail = line[pos:].strip()
    if tail:
        spans.append((pos, len(line), tail))
    return spans


def _normalize_torque_table_text(text: str) -> str:
    """Reconstrói a tabela de torques da p. 2 por posição horizontal das colunas."""
    if "tabela de torques de aperto" not in text.lower():
        return text

    lines = [ln.rstrip("\r\n") for ln in text.splitlines() if ln.strip()]

    # Localiza colunas do cabeçalho usando o layout bruto
    col_rosca = 28
    col_nm = 52
    col_kgfm = 68
    col_obs = 84

    for ln in lines:
        low = ln.lower()
        if "rosca /" in low and "torque" in low:
            m_rosca = re.search(r"rosca\s*/", low)
            m_nm = re.search(r"\btorque\b(?!\s+aprox)", low)
            if m_rosca:
                col_rosca = m_rosca.start()
            if m_nm:
                col_nm = m_nm.start()
        if "aprox." in low or "(kgf" in low:
            m_kgf = re.search(r"\(kgf|aprox\.", low)
            m_obs = re.search(r"sequ[eê]ncia\s*/|observa[cç][aã]o", low)
            if m_kgf:
                col_kgfm = m_kgf.start()
            if m_obs:
                col_obs = m_obs.start()

    # Filtra apenas linhas de dados após o cabeçalho
    rows: List[dict] = []
    header_seen = False
    for ln in lines:
        low = ln.lower()
        if "tabela de torques de aperto" in low:
            continue
        if "conjunto / fixador" in low or ("rosca /" in low and "torque" in low):
            header_seen = True
            continue
        if header_seen and ("aprox." in low or "(kgf" in low) and "10 h" not in low:
            continue

        spans = _split_layout_columns(ln, min_gap=2)
        if not spans:
            continue

        c_conj: List[str] = []
        c_rosca: List[str] = []
        c_nm: List[str] = []
        c_kgfm: List[str] = []
        c_obs: List[str] = []

        for start, _, seg in spans:
            if start < col_rosca - 4:
                c_conj.append(seg)
            elif start < col_nm - 4:
                c_rosca.append(seg)
            elif start < col_kgfm - 4:
                c_nm.append(seg)
            elif start < col_obs - 4:
                c_kgfm.append(seg)
            else:
                c_obs.append(seg)

        conj_txt = " ".join(c_conj).strip()
        rosca_txt = " ".join(c_rosca).strip()
        nm_txt = " ".join(c_nm).strip()
        kgfm_txt = " ".join(c_kgfm).strip()
        obs_txt = " ".join(c_obs).strip()

        # Novo registro quando há conjunto ou rosca principal
        is_new_record = bool(
            re.match(r"^(porcas|parafusos|buj[aã]o|bra[cç]adeiras)\b", conj_txt, re.I)
            or re.match(r"^M\d+", rosca_txt, re.I)
        )

        if is_new_record or not rows:
            rows.append(
                {
                    "conjunto": [conj_txt] if conj_txt else [],
                    "rosca": [rosca_txt] if rosca_txt else [],
                    "nm": [nm_txt] if nm_txt else [],
                    "kgfm": [kgfm_txt] if kgfm_txt else [],
                    "obs": [obs_txt] if obs_txt else [],
                }
            )
        else:
            cur = rows[-1]
            if conj_txt:
                cur["conjunto"].append(conj_txt)
            if rosca_txt:
                cur["rosca"].append(rosca_txt)
            if nm_txt:
                cur["nm"].append(nm_txt)
            if kgfm_txt:
                cur["kgfm"].append(kgfm_txt)
            if obs_txt:
                cur["obs"].append(obs_txt)

    records: List[str] = []
    for r in rows:
        conjunto = " ".join(r["conjunto"]).strip()
        rosca_full = " ".join(r["rosca"]).strip()
        nm_val = " ".join(r["nm"]).strip() or "N/I"
        kgfm_val = " ".join(r["kgfm"]).strip() or "N/I"
        obs_val = " ".join(r["obs"]).strip() or "—"

        if not conjunto and nm_val == "N/I":
            continue

        classe_match = re.search(r"\b(4\.6|5\.6|5\.8|8\.8|10\.9|12\.9)\b", rosca_full)
        classe = classe_match.group(1) if classe_match else "N/I"
        rosca_clean = re.sub(r"[—–-]\s*(4\.6|5\.6|5\.8|8\.8|10\.9|12\.9)", "", rosca_full).strip(" —-")

        records.append(
            f"- Conjunto: {conjunto or 'N/I'} | Rosca: {rosca_clean or 'N/I'} "
            f"| Classe ISO: {classe} | Torque: {nm_val} Nm ({kgfm_val} kgf·m) "
            f"| Observação: {obs_val}"
        )

    if not records:
        return text

    return "Tabela de Torques de Aperto (normalizada por coluna):\n" + "\n".join(records)


def load_pdfs(pdf_dir: Path, chunk_size: int = 700, overlap: int = 120) -> List[Chunk]:
    chunks: List[Chunk] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text(extraction_mode="layout") or ""
            except TypeError:
                raw = page.extract_text() or ""

            cleaned = _clean_page_layout(raw)
            if not cleaned:
                continue

            # Mantém o raw da página íntegro quando a página contém tabela para não quebrar colunas
            page_raw = raw if "tabela de torques de aperto" in raw.lower() else None

            step = max(1, chunk_size - overlap)
            for start in range(0, len(cleaned), step):
                part = cleaned[start : start + chunk_size].strip()
                if len(part) < 40:
                    continue
                raw_slice = page_raw if page_raw is not None else (raw[start : start + chunk_size].strip() if raw else None)
                chunks.append(
                    Chunk(
                        source=pdf_path.name,
                        page=page_idx,
                        text=part,
                        raw_text=raw_slice,
                    )
                )
    return chunks


def ask_ollama(
    model: str,
    prompt: str,
    ollama_url: str = "http://localhost:11434",
    timeout_s: int = 180,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 2048,
        },
    }
    resp = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=timeout_s)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def _normalize_num(val: str) -> str:
    return val.replace(",", ".").strip()


def _normalize_unit(unit: str) -> str:
    cleaned = unit.strip().lower().replace(" ", "")
    return _UNIT_ALIASES.get(cleaned, cleaned)


def _extract_torque_pairs(text: str) -> set[tuple[str, str]]:
    pattern = re.compile(
        r"\b(\d+(?:[.,]\d+)?)\s*(nm|n·m|n\.m|kgf·m|kgf\.m|kgfm)\b",
        flags=re.IGNORECASE,
    )
    return {
        (_normalize_num(m.group(1)), _normalize_unit(m.group(2)))
        for m in pattern.finditer(text)
    }


def _has_ungrounded_torque(answer: str, context_text: str) -> bool:
    ans_pairs = _extract_torque_pairs(answer)
    if not ans_pairs:
        return False

    ctx_pairs = _extract_torque_pairs(context_text)
    ctx_nums = {_normalize_num(n) for n in re.findall(r"\b\d+(?:[.,]\d+)?\b", context_text)}

    for num, unit in ans_pairs:
        if num in RESISTANCE_CLASSES:
            return True
        if ctx_pairs and (num, unit) not in ctx_pairs:
            return True
        if not ctx_pairs and num not in ctx_nums:
            return True
    return False


def _has_class_confused_as_torque(question: str, answer: str) -> bool:
    ans_clean = answer.strip().rstrip(".")
    ans_lower = ans_clean.lower()

    for cls in RESISTANCE_CLASSES:
        cls_pat = re.escape(cls)
        if re.search(rf"\b{cls_pat}\s*(?:h|hr|hrs|hora|horas)\b", ans_lower):
            return True
        if re.search(rf"\b{cls_pat}\b", ans_lower) and _TIME_UNIT_RE.search(ans_lower):
            return True

    if "torque" not in question.lower() and "aperto" not in question.lower():
        return False

    if ans_clean in RESISTANCE_CLASSES:
        return True

    has_torque_value = bool(_extract_torque_pairs(ans_lower))
    if not has_torque_value:
        for cls in RESISTANCE_CLASSES:
            if re.search(rf"\b{re.escape(cls)}\b", ans_lower):
                return True
    return False


def _prioritize_lines(question: str, text: str) -> str:
    return text


def answer_question(
    question: str,
    chunks: List[Chunk],
    bm25: BM25Okapi,
    model: str,
    top_k: int = 3,
    min_score: float = 1.5,
    rel_score_ratio: float = 0.70,
) -> dict:
    q_tokens = tokenize(question)
    if not q_tokens or not chunks:
        return {
            "status": "abstained",
            "reason": "Pergunta vazia ou sem documentos indexados.",
            "answer": "Não encontrado nos manuais carregados.",
            "citations": [],
        }

    scores = bm25.get_scores(q_tokens)
    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    best_score = float(scores[ranked_idx[0]]) if ranked_idx else 0.0

    if best_score < min_score:
        return {
            "status": "abstained",
            "reason": f"Melhor score BM25 ({best_score:.2f}) abaixo do limiar ({min_score}).",
            "answer": "Não encontrado nos manuais carregados. Por segurança, não vou estimar valores.",
            "citations": [],
        }

    score_floor = best_score * rel_score_ratio
    selected = [
        (i, chunks[i])
        for i in ranked_idx
        if scores[i] > 0 and float(scores[i]) >= score_floor
    ]

    context_blocks = []
    citations = []
    seen_citations = set()
    for _, c in selected:
        src_text = c.raw_text or c.text
        normalized = _normalize_torque_table_text(src_text)
        focused = _prioritize_lines(question, normalized)
        context_blocks.append(f"[{c.source} | p.{c.page}]\n{focused}")
        key = (c.source, c.page)
        if key not in seen_citations:
            seen_citations.add(key)
            citations.append({"arquivo": c.source, "pagina": c.page})

    joined_context = "\n---\n".join(context_blocks)

    prompt = (
        "Você é um assistente técnico para manutenção de máquinas agrícolas.\n"
        "Regras obrigatórias:\n"
        "1. Responda APENAS com base nos trechos fornecidos.\n"
        "2. 8.8, 10.9 e 12.9 são classes de resistência do parafuso, NUNCA valores de torque.\n"
        "3. Intervalos de tempo (ex.: 10 h, 500 h) NÃO são valores de torque.\n"
        "4. Use exatamente a linha correspondente ao conjunto/fixador perguntado.\n"
        "5. Cite sempre o arquivo e a página exata, ex.: (p. 2).\n"
        "6. Se o trecho não trouxer a resposta exata, responda exatamente: "
        "'Não encontrado nos manuais carregados.'\n\n"
        f"TRECHOS:\n{joined_context}\n\n"
        f"PERGUNTA: {question}\n"
        "RESPOSTA:"
    )

    t0 = time.perf_counter()
    llm_text = ask_ollama(model=model, prompt=prompt)
    elapsed_s = round(time.perf_counter() - t0, 2)

    normalized_answer = llm_text.strip().lower()
    if normalized_answer.startswith("não encontrado nos manuais carregados"):
        return {
            "status": "abstained",
            "elapsed_s": elapsed_s,
            "best_bm25_score": round(best_score, 3),
            "reason": "Modelo indicou ausência da informação nos trechos recuperados.",
            "answer": "Não encontrado nos manuais carregados. Por segurança, não vou estimar valores.",
            "citations": citations,
        }

    if _has_ungrounded_torque(llm_text, joined_context) or _has_class_confused_as_torque(
        question, llm_text
    ):
        return {
            "status": "abstained",
            "elapsed_s": elapsed_s,
            "best_bm25_score": round(best_score, 3),
            "reason": "Valor de torque ou classe de fixador inconsistente com os trechos recuperados.",
            "answer": "Não encontrado nos manuais carregados. Por segurança, não vou estimar valores.",
            "citations": citations,
        }

    return {
        "status": "answered",
        "elapsed_s": elapsed_s,
        "best_bm25_score": round(best_score, 3),
        "answer": llm_text,
        "citations": citations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prototipo offline BM25 + Ollama")
    parser.add_argument("--docs", type=Path, required=True, help="Pasta com PDFs de teste")
    parser.add_argument("--model", type=str, default="qwen2.5:1.5b", help="Modelo no Ollama")
    parser.add_argument("--min-score", type=float, default=1.5, help="Limiar de abstencao BM25")
    parser.add_argument(
        "--rel-ratio",
        type=float,
        default=0.70,
        help="Fracao minima do melhor score BM25 para manter citacao",
    )
    parser.add_argument("--question", type=str, required=True, help="Pergunta do mecanico")
    args = parser.parse_args()

    chunks = load_pdfs(args.docs)
    tokenized_corpus = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    result = answer_question(
        question=args.question,
        chunks=chunks,
        bm25=bm25,
        model=args.model,
        min_score=args.min_score,
        rel_score_ratio=args.rel_ratio,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()