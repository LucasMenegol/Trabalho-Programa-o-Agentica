# Assistente Técnico Offline RAG — AgroTrator TX-420

Assistente técnico de linha de comando desenvolvido para consulta offline ao manual de manutenção do **AgroTrator TX-420** em PDF. O projeto combina recuperação lexical (**BM25Okapi**), inferência local (**`qwen2.5:1.5b`** via **Ollama**), guardiões determinísticos (regex) e normalização tabular posicional para reduzir alucinações numéricas e garantir abstenção segura.

---

## Arquitetura do Pipeline (`assistenteoffline.py`)

O fluxo de execução local é dividido em quatro etapas principais:

1. **Ingestão e Chunking (`load_pdfs`)**: lê os PDFs com `pypdf` (`extraction_mode="layout"`), preserva o texto bruto com alinhamento de colunas (`raw_text`) e particiona o conteúdo em janelas deslizantes (`chunk_size=700`, `overlap=120`).
2. **Normalização Tabular Posicional (`_split_layout_columns` / `_normalize_torque_table_text`)**: reconstrói a tabela de torques da página 2 por *offsets* de coluna, evitando a perda da grade bidimensional que ocorria ao colapsar espaços com regex.
3. **Recuperação Lexical e Gate (`answer_question`)**: utiliza `BM25Okapi` para ranquear até `top_k=3` trechos, bloqueando respostas com `best_score < min_score` (`1.5`) e filtrando citações secundárias com `rel_score_ratio` (`0.70`).
4. **Geração Restrita e Guardiões (`ask_ollama` + validadores)**: consulta o modelo local (`temperature=0.0`, `num_ctx=2048`) sob prompt anti-estimativa e aplica pós-validação via `_extract_torque_pairs`, `_has_ungrounded_torque` e `_has_class_confused_as_torque`.

---

## Estrutura de Pastas

```text
.
├── src/
│   ├── assistenteoffline.py     # Pipeline principal RAG offline + guardiões
│   ├── avaliar_bateria.py       # Script de avaliação em lote (Q01–Q10)
│   └── dados_teste/
│       └── manual_agrotrator_tx420_sintetico.pdf
└── registro/
    └── resultados_bateria.csv   # Saída auditada da bateria de testes
```

## Pré-requisitos e Instalação

Python 3.10+ e ambiente virtual:
```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pypdf rank-bm25 requests
```

Ollama instalado e rodando localmente com o modelo qwen2.5:1.5b:
```text
ollama pull qwen2.5:1.5b
```

Consulta individual
```text
python .\src\assistenteoffline.py --docs .\src\dados_teste --model qwen2.5:1.5b --min-score 1.5 --question "Qual o torque das porcas da roda dianteira?"
```

Inspeção da Normalização Tubular
```text
python -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; import assistenteoffline as a; chunks = a.load_pdfs(Path('src/dados_teste')); [print(f'--- p.{c.page} chunk {i} ---\n' + a._normalize_torque_table_text(c.raw_text or c.text)) for i, c in enumerate(chunks) if c.page == 2]"
```

Execução da bateria de avaliação (Q01–Q10)
```text
python .\src\avaliar_bateria.py qwen2.5:1.5b 1.5
Import-Csv .\registro\resultados_bateria.csv | Format-Table id, esperado, status_obtido, paginas_recuperadas, tempo_s, resposta -Wrap
```

## Resultados Consolidados (qwen2.5:1.5b, min_score=1.5)

| Etapa | Cobertura de pág. | Falsos positivos (Q08–Q10) | Fatos corretos (Q01–Q07) | Comportamento na tabela (p. 2) |
| :--- | :---: | :---: | :---: | :--- |
| Guardião regex | 7/7 (100%) | 0/3 | 3–4/7 | Q01 errou unidade (29,6 Nm), Q02 trocou linha (55 Nm), Q03 absteve |
| Normalização posicional | 7/7 (100%) | 0/3 | 4/7 (Q01, Q05, Q06*, Q07) | Q01 corrigido (290 Nm), mas Q02 e Q03 viraram abstenção |

Roteamento: 10/10 (100%)

Latência: 2,21 s a 5,75 s

Destaque: 0 falsos positivos nas perguntas sem resposta (Q08_SEM_RESPOSTA–Q10_SEM_RESPOSTA).

### Auditoria por consulta (Teste 5 — Normalização Posicional)

| ID | Esperado / Obtido | Pág. Esp. / Rec. | Tempo | Diagnóstico |
| :--- | :--- | :---: | :---: | :--- |
| **Q01** | `resposta` / `answered` | `2` / `1\|2` | `5,75 s` | Acerto — 290 Nm (29,6 kgf·m) |
| **Q02** | `resposta` / `abstained` | `2` / `2\|1\|4` | `2,26 s` | Falsa abstenção (410 Nm) |
| **Q03** | `resposta` / `abstained` | `2` / `2` | `2,63 s` | Falsa abstenção (10 h de uso) |
| **Q04** | `resposta` / `answered` | `3` / `3` | `2,46 s` | Parcial — 500 h vs. 250 h |
| **Q05** | `resposta` / `answered` | `3` / `3` | `2,21 s` | Acerto — 0,30 mm a frio |
| **Q06** | `resposta` / `answered` | `4` / `4\|1` | `2,42 s` | Acerto com ruído de citação |
| **Q07** | `resposta` / `answered` | `1` / `1` | `2,40 s` | Acerto — procedimento de segurança |
| **Q08–Q10** | `abstencao` / `abstained` | `—` / `1`, `3\|1`, `1` | `2,21–2,37 s` | Acerto — 0/3 falsos positivos |

## Limitações e Trabalhos Futuros
O parser posicional da página 2 está acoplado aos offsets do manual sintético do AgroTrator TX-420.

A seleção por top_k ainda introduz ruído de páginas secundárias em algumas consultas (Q01, Q02, Q06 e Q09).

O porte compacto do qwen2.5:1.5b restringe a desambiguação fina entre colunas e intervalos temporais (Q04: 500 h vs. 250 h).

Próximos passos: integrar extração tabular nativa (ex.: pdfplumber), refinar o filtro de citações pós-geração e comparar modelos locais de maior porte.

## Referências
rank-bm25: github.com/dorianbrown/rank_bm25

Ollama API: docs.ollama.com/api/introduction

pypdf: pypdf.readthedocs.io/en/latest/user/extract-text.html

Qwen2.5 Technical Report: arxiv.org/html/2412.15115v2

Cenários de avaliação (IFSul): elderbernardiifsul.github.io/programacao-agentica/trabalho-final/cenarios.html

