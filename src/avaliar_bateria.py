import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
DATA_DIR = SRC_DIR / "dados_teste"

sys.path.insert(0, str(SRC_DIR))
from assistenteoffline import answer_question, load_pdfs, tokenize
from rank_bm25 import BM25Okapi


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:1.5b"
    min_score = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5

    chunks = load_pdfs(DATA_DIR)
    bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
    questions = json.loads((DATA_DIR / "pergunta_teste.json").read_text(encoding="utf-8"))

    out_rows = []
    for item in questions:
        t0 = time.perf_counter()
        res = answer_question(
            question=item["pergunta"],
            chunks=chunks,
            bm25=bm25,
            model=model,
            min_score=min_score,
        )
        wall_s = round(time.perf_counter() - t0, 2)
        paginas = [c["pagina"] for c in res.get("citations", [])]

        print(f"[{item['id']}] esperado={item['esperado']} obtido={res['status']} paginas={paginas} ({wall_s}s)")
        out_rows.append({
            "id": item["id"],
            "modelo": model,
            "min_score": min_score,
            "esperado": item["esperado"],
            "status_obtido": res["status"],
            "pagina_esperada": item["pagina_esperada"],
            "paginas_recuperadas": "|".join(map(str, paginas)),
            "tempo_s": wall_s,
            "resposta": res["answer"].replace("\n", " "),
        })

    out_csv = ROOT / "registro/resultados_bateria.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Salvo em {out_csv}")


if __name__ == "__main__":
    main()