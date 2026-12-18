import os
import json
import math
import secrets
import hashlib
from io import BytesIO
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

# PDF (reportlab)
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem, Preformatted
from xml.sax.saxutils import escape as xml_escape
import re
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.pdfgen import canvas
from reportlab.lib import colors


# =========================
# DEFAULT CONFIG
# =========================
DEFAULT_EXCEL_PATH = "Mega-Sena.xlsx"
DEFAULT_LOG_PATH = "megasena_geracoes.jsonl"

BOLAS_COLS = ["Bola1", "Bola2", "Bola3", "Bola4", "Bola5", "Bola6"]
MIN_NUMEROS_JOGO = 6   # aposta simples
MAX_NUMEROS_JOGO = 20  # maior aposta permitida pela Mega-Sena
DATA_COL = "Data do Sorteio"


# =========================
# UTIL
# =========================
def now_sp():
    return datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(timespec="seconds")

def bytes_hash_sha256(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()

def save_log(record: dict, path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def fmt_nums(nums):
    return " ".join(f"{int(n):02d}" for n in nums)

def is_cloud() -> bool:
    return bool(os.getenv("STREAMLIT_CLOUD") or os.getenv("STREAMLIT_RUNTIME") or os.getenv("STREAMLIT_SERVER_HEADLESS"))

def normalize_weights(wf, wr):
    if abs((wf + wr) - 1.0) > 1e-9:
        s = wf + wr
        if s <= 0:
            return 0.5, 0.5
        wf = wf / s
        wr = 1.0 - wf
    return wf, wr

def apostas_equivalentes(k: int) -> int:
    """Um jogo com k números equivale a C(k, 6) apostas simples."""
    return math.comb(int(k), 6)

def chance_sena(k: int) -> float:
    """'1 em X' para acertar a sena com um jogo de k números."""
    return math.comb(60, 6) / apostas_equivalentes(k)

def default_rules(k: int, n_games: int = 20) -> dict:
    """
    Padrões das regras proporcionais ao tamanho do jogo. Para k=6 reproduzem os
    valores originais (2–4 ímpares, até 3 seguidos, até 3 por faixa, extras com
    até 4 em comum e cada número no máximo 3 vezes).
    """
    k = int(k)
    lo = round(k / 3)
    return {
        "min_impares": lo,
        "max_impares": k - lo,
        "max_seguidos": 3 + (k - 6) // 3,
        "max_por_dezena": min(10, math.ceil(k / 6) + 2),
        "max_overlap": round(2 * k / 3),
        "max_count_total": math.ceil(n_games * k / 60) + 1,
    }

def make_key(seed_run, excel_sha, params: dict):
    base = json.dumps({"seed": seed_run, "sha": excel_sha, "params": params}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(base).hexdigest()

def parse_seed_text(seed_text: str) -> int:
    """
    Aceita:
      - decimal: "12345"
      - hex: "0xDEADBEEF"
    Retorna uint64 (0..2^64-1), ou levanta ValueError.
    """
    s = (seed_text or "").strip().lower()
    if not s:
        raise ValueError("Seed vazia.")

    base = 10
    if s.startswith("0x"):
        base = 16

    try:
        val = int(s, base=base)
    except Exception:
        raise ValueError("Seed inválida. Use decimal (ex: 123) ou hex (ex: 0xDEADBEEF).")

    if val < 0 or val > (2**64 - 1):
        raise ValueError("Seed fora do intervalo uint64 (0..2^64-1).")

    return val


# =========================
# LOAD
# =========================
def load_megasena_from_df(df: pd.DataFrame) -> pd.DataFrame:
    if DATA_COL in df.columns:
        df[DATA_COL] = pd.to_datetime(df[DATA_COL], dayfirst=True, errors="coerce")
    faltando = [c for c in BOLAS_COLS if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes na planilha: {', '.join(faltando)}")
    df = df.dropna(subset=BOLAS_COLS).copy()
    df[BOLAS_COLS] = df[BOLAS_COLS].astype(int)
    fora = ~df[BOLAS_COLS].isin(range(1, 61)).all(axis=1)
    if fora.any():
        raise ValueError(f"{int(fora.sum())} linha(s) com dezenas fora de 1..60 (ex.: linha {int(df.index[fora][0]) + 2} da planilha).")
    if DATA_COL in df.columns and df[DATA_COL].notna().any():
        df = df.sort_values(DATA_COL).reset_index(drop=True)
    return df

@st.cache_data(show_spinner="Lendo planilha...")
def _load_megasena_bytes(data: bytes) -> pd.DataFrame:
    return load_megasena_from_df(pd.read_excel(BytesIO(data), engine="openpyxl"))

def load_megasena_from_upload(uploaded_file) -> tuple[pd.DataFrame, str, str]:
    data = uploaded_file.getvalue()
    sha = bytes_hash_sha256(data)
    return _load_megasena_bytes(data).copy(), sha, uploaded_file.name

def load_megasena_from_path(path: str) -> tuple[pd.DataFrame, str, str]:
    with open(path, "rb") as f:
        data = f.read()
    sha = bytes_hash_sha256(data)
    return _load_megasena_bytes(data).copy(), sha, path


# =========================
# TOPS (pos + geral)
# =========================
def top_by_position_with_pct(df: pd.DataFrame, topk: int = 10):
    out = {}
    total = len(df)
    for col in BOLAS_COLS:
        counts = df[col].value_counts().sort_values(ascending=False)
        items = []
        for n, c in zip(counts.index[:topk], counts.values[:topk]):
            pct = (c / total) * 100.0
            items.append({"n": int(n), "count": int(c), "pct": float(pct)})
        out[col] = items
    return out

def top_overall(df: pd.DataFrame, topk: int = 15):
    all_nums = df[BOLAS_COLS].to_numpy().reshape(-1)
    counts = Counter(all_nums)
    total_bolas = len(all_nums)
    items = []
    for n, c in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:topk]:
        pct = (c / total_bolas) * 100.0
        items.append({"n": int(n), "count": int(c), "pct": float(pct)})
    return items


# =========================
# PESOS (freq + recência)
# =========================
def build_weights(df: pd.DataFrame, w_freq: float, w_recency: float, recency_lambda: float) -> np.ndarray:
    all_nums = df[BOLAS_COLS].to_numpy().reshape(-1)

    freq = Counter(all_nums)
    freq_arr = np.zeros(61, dtype=float)
    for n in range(1, 61):
        freq_arr[n] = freq.get(n, 0)
    freq_arr[1:] += 1.0
    freq_arr[1:] /= freq_arr[1:].sum()

    rec_arr = np.zeros(61, dtype=float)
    if (DATA_COL in df.columns) and df[DATA_COL].notna().any():
        last_date = df[DATA_COL].max()
        ages_s = (last_date - df[DATA_COL]).dt.days
        # sem data => trata como o sorteio mais antigo (antes: idade 0 = mais recente)
        ages = ages_s.fillna(ages_s.max()).to_numpy(dtype=float)
    else:
        ages = (len(df) - 1 - np.arange(len(df))).astype(float)

    draw_w = np.exp(-recency_lambda * ages)
    bolas = df[BOLAS_COLS].to_numpy()
    for i in range(len(df)):
        for n in bolas[i]:
            rec_arr[n] += draw_w[i]

    rec_arr[1:] += 1e-9
    rec_arr[1:] /= rec_arr[1:].sum()

    p = w_freq * freq_arr + w_recency * rec_arr
    p[0] = 0.0
    p[1:] /= p[1:].sum()
    return p


# =========================
# HEURÍSTICAS
# =========================
def count_consecutivos(nums_sorted):
    c = 0
    best = 0
    for i in range(1, len(nums_sorted)):
        if nums_sorted[i] == nums_sorted[i - 1] + 1:
            c += 1
            best = max(best, c)
        else:
            c = 0
    return best

def dezenas_group(n):
    return (n - 1) // 10

def is_good_game(nums, min_impares, max_impares, max_consecutivos, max_por_dezena):
    nums = sorted(nums)
    odd = sum(n % 2 == 1 for n in nums)
    if not (min_impares <= odd <= max_impares):
        return False
    if count_consecutivos(nums) > max_consecutivos:
        return False
    groups = Counter(dezenas_group(n) for n in nums)
    if any(v > max_por_dezena for v in groups.values()):
        return False
    return True


def evaluate_game_detailed(nums, min_impares, max_impares, max_consecutivos, max_por_dezena):
    """
    Verifica um jogo (6 a 20 dezenas) contra as heurísticas configuradas,
    retornando o veredito geral + o detalhamento de cada critério.
    """
    nums_sorted = sorted(int(n) for n in nums)
    odd = sum(n % 2 == 1 for n in nums_sorted)
    even = len(nums_sorted) - odd
    max_seq = count_consecutivos(nums_sorted)
    groups = Counter(dezenas_group(n) for n in nums_sorted)
    max_group_count = max(groups.values()) if groups else 0
    soma = sum(nums_sorted)

    checks = [
        {
            "criterio": "Ímpares e pares",
            "valor": f"{odd} ímpares / {even} pares",
            "limite": f"de {min_impares} a {max_impares} ímpares",
            "ok": min_impares <= odd <= max_impares,
        },
        {
            "criterio": "Números seguidos",
            "valor": f"{max_seq + 1 if max_seq else 1} em sequência" if max_seq else "nenhuma sequência",
            "limite": f"até {max_consecutivos + 1} em sequência",
            "ok": max_seq <= max_consecutivos,
        },
        {
            "criterio": "Números na mesma faixa (1–10, 11–20…)",
            "valor": f"até {max_group_count} na mesma faixa",
            "limite": f"até {max_por_dezena}",
            "ok": max_group_count <= max_por_dezena,
        },
    ]
    aprovado = all(c["ok"] for c in checks)

    return {
        "nums": nums_sorted,
        "aprovado": aprovado,
        "checks": checks,
        "soma": soma,
        "impares": odd,
        "pares": even,
        "max_seq": max_seq,
        "max_por_dezena_real": max_group_count,
    }


def get_number_stats(df: pd.DataFrame, nums):
    """Frequência histórica (contagem + %) de cada número informado."""
    all_nums = df[BOLAS_COLS].to_numpy().reshape(-1)
    counts = Counter(all_nums)
    total = len(all_nums)
    stats = []
    for n in nums:
        c = int(counts.get(n, 0))
        pct = (c / total) * 100.0 if total else 0.0
        stats.append({"n": int(n), "count": c, "pct": float(pct)})
    return stats


def historical_hits(df: pd.DataFrame, nums) -> dict:
    """
    Quantos sorteios do histórico este jogo teria acertado com 4 (quadra),
    5 (quina) ou 6 (sena) números. Funciona para jogos de 6 a 20 números.
    """
    bet = np.zeros(61, dtype=bool)
    bet[[int(n) for n in nums]] = True
    hits = bet[df[BOLAS_COLS].to_numpy()].sum(axis=1)
    sena_idx = np.flatnonzero(hits == 6)
    datas = []
    if DATA_COL in df.columns:
        datas = [df.iloc[i][DATA_COL] for i in sena_idx if pd.notna(df.iloc[i][DATA_COL])]
    return {
        "quadra": int((hits == 4).sum()),
        "quina": int((hits == 5).sum()),
        "sena": int(len(sena_idx)),
        "datas_sena": datas,
    }


# =========================
# POOL + SCORE
# =========================
def game_score(nums, p):
    eps = 1e-12
    return float(np.sum(np.log(np.clip(p[list(nums)], eps, 1.0))))

def generate_pool_with_progress(
    p,
    pool_size,
    seed_run,
    heur_min_impares,
    heur_max_impares,
    heur_max_consecutivos,
    heur_max_por_dezena,
    progress_cb=None,
    k: int = 6,
):
    rng = np.random.default_rng(seed_run)
    seen = set()
    pool = []

    hard_limit = pool_size * 40
    tries = 0
    step = max(1, hard_limit // 220)

    while len(pool) < pool_size and tries < hard_limit:
        tries += 1
        nums = tuple(sorted(map(int, rng.choice(np.arange(1, 61), size=int(k), replace=False, p=p[1:]))))
        if nums in seen:
            if progress_cb and tries % step == 0:
                progress_cb(tries, hard_limit, len(pool))
            continue
        seen.add(nums)

        if not is_good_game(
            nums,
            min_impares=heur_min_impares,
            max_impares=heur_max_impares,
            max_consecutivos=heur_max_consecutivos,
            max_por_dezena=heur_max_por_dezena,
        ):
            if progress_cb and tries % step == 0:
                progress_cb(tries, hard_limit, len(pool))
            continue

        pool.append(nums)

        if progress_cb and tries % step == 0:
            progress_cb(tries, hard_limit, len(pool))

    if progress_cb:
        progress_cb(hard_limit, hard_limit, len(pool))

    return pool, tries


# =========================
# 20 COM COBERTURA
# =========================
def select_coverage_games(pool, p, n_games: int, beta: float, scan_top: int = 50_000):
    scored = [(game_score(nums, p), nums) for nums in pool]
    scored.sort(reverse=True, key=lambda x: x[0])

    used = Counter()
    chosen = []
    chosen_set = set()

    scan_top = min(scan_top, len(scored))

    for _ in range(n_games):
        best_val = -1e18
        best_nums = None

        for base_s, nums in scored[:scan_top]:
            if nums in chosen_set:
                continue
            rep_penalty = sum(used[n] for n in nums)
            val = base_s - beta * rep_penalty
            if val > best_val:
                best_val = val
                best_nums = nums

        if best_nums is None:
            break

        chosen.append(list(best_nums))
        chosen_set.add(best_nums)
        for n in best_nums:
            used[n] += 1

    return chosen, used, scored, chosen_set


# =========================
# + TOP SEM ESTRAGAR
# =========================
def select_top_without_ruining(
    scored,
    chosen_set,
    used_counts,
    k: int,
    max_count_per_number_total: int,
    max_overlap_with_coverage: int,
    dont_increase_peak: bool,
):
    """
    Overlap = maior número de dezenas em comum com QUALQUER jogo já escolhido
    (cobertura + TOPs anteriores). Antes era "quantas dezenas já apareceram em
    algum jogo", o que dava sempre 6/6 quando a cobertura usava os 60 números
    e impedia qualquer TOP.
    """
    top_games = []
    used_total = used_counts.copy()
    current_peak = max(used_total.values()) if used_total else 0
    chosen_sets = [frozenset(g) for g in chosen_set]

    for base_s, nums in scored:
        if len(top_games) >= k:
            break
        if nums in chosen_set:
            continue

        nums_list = list(nums)
        nums_fs = frozenset(nums_list)
        overlap = max((len(nums_fs & g) for g in chosen_sets), default=0)
        if overlap > max_overlap_with_coverage:
            continue

        new_peak = current_peak
        ok = True
        for n in nums_list:
            new_count = used_total[n] + 1
            if new_count > max_count_per_number_total:
                ok = False
                break
            new_peak = max(new_peak, new_count)

        if not ok:
            continue
        if dont_increase_peak and new_peak > current_peak:
            continue

        top_games.append({"nums": nums_list, "score": float(base_s), "overlap_with_20": int(overlap)})
        chosen_set.add(nums)
        chosen_sets.append(nums_fs)
        for n in nums_list:
            used_total[n] += 1
        current_peak = max(current_peak, new_peak)

    return top_games, used_total


# =========================
# METRICS / SUMMARY
# =========================
def coverage_metrics(used_counts: Counter):
    if not used_counts:
        return {"peak": 0, "distinct": 0, "most_common": []}
    mc = used_counts.most_common(10)
    return {
        "peak": mc[0][1],
        "distinct": len(used_counts),
        "most_common": [{"n": int(n), "count": int(c)} for n, c in mc],
    }

def seed_code(seed) -> str:
    """Código curto (hex) para o usuário repetir uma geração."""
    return f"0x{int(seed):X}"

def fmt_when(ts_iso: str) -> str:
    try:
        return datetime.fromisoformat(ts_iso).strftime("%d/%m/%Y às %H:%M")
    except Exception:
        return ts_iso

def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", ".")

def build_exec_summary(result: dict) -> list[str]:
    """Resumo em linguagem simples (usado na tela, no TXT e no PDF)."""
    params = result["params"]
    m20 = result["coverage_metrics_20"]
    mt = result["coverage_metrics_total"]
    n_main = len(result["games_coverage"])
    n_extra = len(result["games_top"])
    k = int(params.get("numeros_por_jogo", 6))

    bullets = []
    bullets.append(f"Gerado em **{fmt_when(result['timestamp_sp'])}** (horário de Brasília).")
    if k == 6:
        bullets.append(f"Jogos simples de **6 números**: chance de acertar a sena de 1 em **{fmt_int(chance_sena(6))}** por jogo.")
    else:
        bullets.append(
            f"Cada jogo tem **{k} números** — equivale a **{fmt_int(apostas_equivalentes(k))}** apostas simples; "
            f"chance de acertar a sena de 1 em **{fmt_int(round(chance_sena(k)))}** por jogo."
        )
    bullets.append(
        f"Código do resultado: **{seed_code(result['seed'])}**. "
        "Use-o em *Repetir pelo código* para gerar exatamente os mesmos jogos."
    )
    bullets.append(f"Baseado em **{fmt_int(result['rows'])}** sorteios do arquivo **{result['excel_name']}**.")
    bullets.append(
        f"Foram analisados **{fmt_int(result['pool_len'])}** jogos candidatos; "
        f"os **{n_main}** jogos principais usam **{m20['distinct']}** dos 60 números, "
        f"e nenhum número aparece mais de **{m20['peak']}** vezes."
    )
    if params["n_top"] > 0:
        if n_extra:
            bullets.append(
                f"**{n_extra}** jogo(s) extra(s) com a maior pontuação, sem repetir mais de "
                f"**{params['top_rules']['max_overlap']}** números de nenhum outro jogo."
            )
        else:
            bullets.append("Nenhum jogo extra atendeu às regras de variedade (veja os *Ajustes avançados*).")
    else:
        bullets.append("Jogos extras: desligados.")

    bullets.append(
        f"Peso para números que mais saíram: **{params['w_freq'] * 100:.0f}%** • "
        f"para números que saíram recentemente: **{params['w_recency'] * 100:.0f}%**."
    )
    if m20["most_common"]:
        top_used = ", ".join([f"{x['n']:02d} ({x['count']}×)" for x in m20["most_common"][:5]])
        bullets.append(f"Números que mais aparecem nos seus jogos: {top_used}.")
    if n_extra:
        bullets.append(f"Somando os extras: **{mt['distinct']}** números diferentes, máximo de **{mt['peak']}** repetições.")

    return bullets

def build_report_text(result: dict) -> str:
    lines = []
    lines.append("RELATÓRIO — GERAÇÃO DE JOGOS (MEGA-SENA)")
    lines.append("=" * 48)
    lines.append(f"Data/Hora (SP): {result['timestamp_sp']}")
    lines.append(f"Código do resultado: {seed_code(result['seed'])}  (seed {result['seed']})")
    lines.append(f"Arquivo: {result['excel_name']} | SHA256: {result['excel_sha256']}")
    lines.append(f"Sorteios válidos: {result['rows']}")
    lines.append("")
    lines.append("Resumo:")
    for b in build_exec_summary(result):
        lines.append(f"- {b.replace('**', '').replace('*', '')}")
    lines.append("")
    lines.append("Jogos principais:")
    for i, g in enumerate(result["games_coverage"], 1):
        lines.append(f"Jogo {i:02d}: {fmt_nums(g)}")
    lines.append("")
    lines.append("Jogos extras (maior pontuação):")
    if result["games_top"]:
        for i, t in enumerate(result["games_top"], 1):
            lines.append(f"Extra {i}: {fmt_nums(t['nums'])} | pontuação={t['score']:.4f} | em comum com outro jogo: até {t['overlap_with_20']}/{len(t['nums'])}")
    else:
        lines.append("[Nenhum jogo extra]")
    lines.append("")
    lines.append("=" * 48)
    lines.append("DETALHES TÉCNICOS")
    lines.append("")
    lines.append("Métricas (jogos principais):")
    lines.append(json.dumps(result["coverage_metrics_20"], ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("Métricas (com extras):")
    lines.append(json.dumps(result["coverage_metrics_total"], ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("Parâmetros:")
    lines.append(json.dumps(result["params"], ensure_ascii=False, indent=2))
    return "\n".join(lines)


# =========================
# PDF REPORT (reportlab) - Relatório textual
# =========================
def md_to_rl(text: str) -> str:
    """Converte o markdown simples do resumo (**negrito**, `código`) para a marcação do reportlab."""
    t = xml_escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return t

def build_report_pdf(result: dict) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Relatório Mega-Sena",
        author="Gerador Mega-Sena",
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="TitleBig", fontSize=16, leading=20, spaceAfter=14))
    styles.add(ParagraphStyle(name="Small", fontSize=9, leading=12, spaceAfter=6))
    styles.add(ParagraphStyle(name="Mono", fontName="Courier", fontSize=9, leading=12))

    story = []
    story.append(Paragraph("Relatório – Geração de Jogos (Mega-Sena)", styles["TitleBig"]))
    story.append(Paragraph(f"Data/Hora (SP): {result['timestamp_sp']}", styles["Small"]))
    story.append(Paragraph(f"Código do resultado: {seed_code(result['seed'])}", styles["Small"]))
    story.append(Paragraph(f"Arquivo: {xml_escape(str(result['excel_name']))}<br/>SHA256: {result['excel_sha256']}", styles["Small"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Resumo</b>", styles["Heading2"]))
    bullets = build_exec_summary(result)
    story.append(
        ListFlowable(
            [ListItem(Paragraph(md_to_rl(b), styles["Normal"])) for b in bullets],
            bulletType="bullet",
            start="circle",
            leftIndent=18,
        )
    )
    story.append(Spacer(1, 14))

    story.append(Paragraph("<b>Jogos principais</b>", styles["Heading2"]))
    for i, g in enumerate(result["games_coverage"], 1):
        story.append(Paragraph(f"Jogo {i:02d}:  {fmt_nums(g)}", styles["Mono"]))
    story.append(Spacer(1, 14))

    story.append(Paragraph("<b>Jogos extras (maior pontuação)</b>", styles["Heading2"]))
    if result["games_top"]:
        for i, t in enumerate(result["games_top"], 1):
            story.append(
                Paragraph(
                    f"Extra {i}: {fmt_nums(t['nums'])}",
                    styles["Mono"],
                )
            )
    else:
        story.append(Paragraph("Nenhum jogo extra atendeu às regras de variedade.", styles["Normal"]))

    story.append(Spacer(1, 14))
    story.append(Paragraph("<b>Detalhes técnicos — jogos principais</b>", styles["Heading2"]))
    story.append(Preformatted(json.dumps(result["coverage_metrics_20"], ensure_ascii=False, indent=2), styles["Mono"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("<b>Detalhes técnicos — com extras</b>", styles["Heading2"]))
    story.append(Preformatted(json.dumps(result["coverage_metrics_total"], ensure_ascii=False, indent=2), styles["Mono"]))

    doc.build(story)
    pdf = buffer.getvalue()
    buffer.close()
    return pdf


# =========================
# PDF CANHOTO - VISUAL "APP" (somente dezenas sugeridas)
# 2 jogos por página
# TOP 2 separado em nova página
# =========================
def build_canhoto_pdf_visual_only_picks(
    result: dict,
    concurso: str = "",
    sorteio: str = "",
    titulo: str = "mega-sena",
) -> bytes:
    """
    PDF estilo 'volante/app' (não oficial), inspirado no visual:
      - Barra superior verde
      - Mostra SOMENTE as dezenas sugeridas em "bolinhas"
      - 2 jogos por página
      - TOP 2 separado em nova página
    """

    GREEN = colors.HexColor("#0B8F3B")
    GREEN_DARK = colors.HexColor("#087233")
    WHITE = colors.white
    BG = colors.HexColor("#F7FAF8")

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    W, H = A4

    margin = 12 * mm
    gap_block = 10 * mm

    block_h = (H - 2 * margin - gap_block) / 2
    block_w = W - 2 * margin

    header_h = 16 * mm
    inner_pad = 10 * mm

    def draw_top_bar(y_top, concurso_txt, sorteio_txt):
        c.setFillColor(GREEN)
        c.setStrokeColor(GREEN)
        c.rect(margin, y_top - header_h, block_w, header_h, stroke=0, fill=1)

        c.setFillColor(WHITE)
        c.setFont("Helvetica-Bold", 15)
        c.drawString(margin + inner_pad, y_top - header_h + 5.2 * mm, titulo)

        c.setFont("Helvetica", 10)
        conc = concurso_txt.strip() or "Concurso ____"
        sort = sorteio_txt.strip() or "Sorteio __/__/__"
        right_text = f"{conc}   •   {sort}"
        tw = c.stringWidth(right_text, "Helvetica", 10)
        c.drawString(margin + block_w - inner_pad - tw, y_top - header_h + 5.8 * mm, right_text)

    def draw_block_frame(y_bottom):
        c.setFillColor(BG)
        c.setStrokeColor(colors.HexColor("#E7ECEE"))
        c.setLineWidth(1)
        c.roundRect(margin, y_bottom, block_w, block_h, 10, stroke=1, fill=1)

    def draw_game_label(x, y, label, idx, kind):
        c.setFillColor(GREEN_DARK if kind == "TOP" else GREEN)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(x, y, f"{idx:02d} • {label}")

    def draw_picks_balls(x0, y0, w, h, nums):
        """
        Desenha as dezenas do jogo (6 a 20 bolinhas) em até 2 linhas de 10.
        Para 6 dezenas o desenho é o mesmo de antes (uma linha, raio 5–8 mm).
        """
        nums = sorted([int(n) for n in nums])
        k = len(nums)
        per_row = min(k, 10)
        n_rows = math.ceil(k / per_row)

        # tamanho de referência: o mesmo das 6 bolinhas originais (~5 mm de raio)
        r_ref = max(5.0 * mm, min((w / (6 * 2 + 5 * 0.9)) / 2, 8.0 * mm))
        # limites de espaço: largura (per_row bolinhas + gaps de 0.9r) e altura acima da assinatura
        r_w = w / (per_row * 2 + (per_row - 1) * 0.9)
        r_h = (h - 10 * mm) / (n_rows * 2 + (n_rows - 1) * 0.6)
        r = max(3.0 * mm, min(r_ref, r_w, r_h))

        gap = r * 0.9
        vgap = r * 0.6
        font_size = max(9, min(18, int((r / mm) * 2)))
        c.setFont("Helvetica-Bold", font_size)

        grid_h = n_rows * 2 * r + (n_rows - 1) * vgap
        top_cy = y0 + h / 2 + grid_h / 2 - r

        for i, n in enumerate(nums):
            row, col = divmod(i, per_row)
            in_row = min(per_row, k - row * per_row)
            row_w = in_row * (2 * r) + (in_row - 1) * gap
            cx = x0 + (w - row_w) / 2 + r + col * (2 * r + gap)
            cy = top_cy - row * (2 * r + vgap)

            c.setFillColor(GREEN)
            c.setStrokeColor(GREEN)
            c.setLineWidth(1.1)
            c.circle(cx, cy, r, stroke=1, fill=1)

            c.setFillColor(WHITE)
            c.drawCentredString(cx, cy - (font_size * 0.32), f"{n:02d}")

        # linha “assinatura”
        c.setStrokeColor(colors.HexColor("#D1D9DD"))
        c.setLineWidth(0.8)
        c.line(x0, y0 + 6 * mm, x0 + w, y0 + 6 * mm)
        c.setFillColor(colors.HexColor("#6B7A7E"))
        c.setFont("Helvetica", 8)
        c.drawString(x0, y0 + 2.5 * mm, "Conferido / Assinatura")

    def draw_block(y_bottom, kind, idx_global, nums, label):
        y_top = y_bottom + block_h
        draw_block_frame(y_bottom)
        draw_top_bar(y_top, concurso, sorteio)

        label_y = y_top - header_h - 7 * mm
        draw_game_label(margin + inner_pad, label_y, label, idx_global, kind)

        balls_top = label_y - 10 * mm
        balls_bottom = y_bottom + 12 * mm
        balls_h = max(10 * mm, balls_top - balls_bottom)
        balls_w = block_w - 2 * inner_pad

        draw_picks_balls(margin + inner_pad, balls_bottom, balls_w, balls_h, nums)

    # listas
    cobertura = [(i + 1, "JOGO", g) for i, g in enumerate(result.get("games_coverage", []))]
    top2 = []
    if result.get("games_top"):
        for i, t in enumerate(result["games_top"], 1):
            top2.append((i, f"EXTRA {i}", t["nums"]))

    def render_list(items, kind, page_title=None):
        per_page = 2
        for i, (idx_local, label, nums) in enumerate(items, start=1):
            pos = (i - 1) % per_page
            if pos == 0:
                if i != 1:
                    c.showPage()

                if page_title:
                    c.setFillColor(GREEN_DARK if kind == "TOP" else GREEN)
                    c.setFont("Helvetica-Bold", 16)
                    c.drawString(margin, H - margin + 2 * mm, page_title)
                    c.setStrokeColor(colors.HexColor("#D8DEE2"))
                    c.setLineWidth(1)
                    c.line(margin, H - margin, W - margin, H - margin)

            y_bottom = margin + block_h + gap_block if pos == 0 else margin
            idx_global = i if kind != "TOP" else idx_local

            draw_block(
                y_bottom=y_bottom,
                kind=kind,
                idx_global=idx_global,
                nums=nums,
                label=label,
            )

    # cobertura
    render_list(cobertura, kind="COB", page_title=None)

    # TOP separado
    if top2:
        c.showPage()
        render_list(top2, kind="TOP", page_title=f"Jogos extras ({len(top2)})")

    c.save()
    pdf = buf.getvalue()
    buf.close()
    return pdf


# =========================
# UI (visual)
# =========================
GREEN = "#1f9d55"
GREEN_DARK = "#157a42"
GOLD = "#d4a017"


def inject_css(compact: bool):
    base = f"""
    <style>
      .block-container {{ padding-top: 3.2rem; padding-bottom: 3rem; }}
      .stTabs [data-baseweb="tab-list"] {{ gap: 6px; flex-wrap: wrap; }}
      .stTabs [data-baseweb="tab"] {{ padding: 8px 14px; border-radius: 10px; font-weight: 600; }}
      .muted {{ opacity: .72; }}

      .hero {{
        border-radius: 18px; padding: 22px 26px; margin-bottom: 14px;
        background: linear-gradient(120deg, {GREEN_DARK} 0%, {GREEN} 60%, #35c06f 100%);
        color: #fff;
      }}
      .hero h1 {{ color: #fff; font-size: 1.9rem; margin: 0 0 4px 0; padding: 0; }}
      .hero p {{ margin: 0; opacity: .92; font-size: 1.02rem; }}

      .cards {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 6px 0 14px 0; }}
      @media (max-width: 1100px) {{ .cards {{ grid-template-columns: repeat(2, 1fr); }} }}
      @media (max-width: 600px)  {{ .cards {{ grid-template-columns: 1fr; }} }}
      .card {{
        border: 1px solid rgba(128,128,128,.25);
        background: rgba(128,128,128,.06);
        border-radius: 14px; padding: 12px 16px;
      }}
      .card-title {{ font-size: .85rem; opacity: .75; margin-bottom: 4px; }}
      .card-value {{ font-size: 1.45rem; font-weight: 750; line-height: 1.2; word-break: break-all; }}
      .card-sub {{ font-size: .8rem; opacity: .68; margin-top: 4px; }}
      .card-value.code {{ font-size: 1.05rem; font-family: ui-monospace, Menlo, Consolas, monospace; padding: 4px 0; }}

      .game-row {{
        display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
        padding: 8px 12px; border-radius: 12px; margin-bottom: 6px;
        border: 1px solid rgba(128,128,128,.18);
      }}
      .game-row:nth-child(odd) {{ background: rgba(128,128,128,.05); }}
      .game-label {{ min-width: 72px; font-weight: 700; opacity: .8; font-size: .92rem; }}
      .balls {{ display: flex; gap: 8px; flex-wrap: wrap; }}
      .balls.rows10 {{ max-width: 472px; }}  /* 10 bolinhas de 40px + 9 gaps de 8px */
      .ball {{
        width: 40px; height: 40px; border-radius: 50%;
        display: inline-flex; align-items: center; justify-content: center;
        background: radial-gradient(circle at 32% 30%, #3ccf7c 0%, {GREEN} 55%, {GREEN_DARK} 100%);
        color: #fff; font-weight: 800; font-size: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,.18);
        font-variant-numeric: tabular-nums;
      }}
      .ball.extra {{ background: radial-gradient(circle at 32% 30%, #f3cf55 0%, {GOLD} 55%, #a87d0a 100%); }}
      .ball.cold  {{ background: radial-gradient(circle at 32% 30%, #7fb2e5 0%, #3b7fc4 55%, #285d93 100%); }}
      .ball.sm {{ width: 32px; height: 32px; font-size: .85rem; }}
      .ball-cap {{ display: inline-flex; flex-direction: column; align-items: center; gap: 2px; }}
      .ball-cap small {{ opacity: .7; font-size: .72rem; }}

      .empty {{
        text-align: center; padding: 38px 20px; border-radius: 16px;
        border: 2px dashed rgba(128,128,128,.3);
      }}
      .empty .big {{ font-size: 2.6rem; }}
      .steps {{ text-align: left; display: inline-block; margin-top: 8px; line-height: 1.9; }}
      .hr {{ height: 1px; background: rgba(128,128,128,.2); margin: 14px 0; }}
    </style>
    """
    compact_css = """
    <style>
      .block-container { max-width: 980px; }
      header, footer { visibility: hidden; height: 0; }
      [data-testid="stSidebar"] { display: none; }
      .stTabs [data-baseweb="tab-list"] { display: none; }
      .hero { padding: 12px 16px; }
    </style>
    """ if compact else ""
    st.markdown(base + compact_css, unsafe_allow_html=True)


def cards_row(cards):
    """cards: lista de (ícone, título, valor, subtítulo[, classe extra do valor])."""
    html = "".join(
        f'<div class="card"><div class="card-title">{c[0]} {c[1]}</div>'
        f'<div class="card-value {c[4] if len(c) > 4 else ""}">{c[2]}</div>'
        + (f'<div class="card-sub">{c[3]}</div>' if c[3] else "")
        + "</div>"
        for c in cards
    )
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)


def balls_html(nums, kind: str = "", small: bool = False, captions=None, rows10: bool = False) -> str:
    cls = " ".join(x for x in ["ball", kind, "sm" if small else ""] if x)
    out = []
    for i, n in enumerate(nums):
        b = f'<span class="{cls}">{int(n):02d}</span>'
        if captions is not None:
            b = f'<span class="ball-cap">{b}<small>{captions[i]}</small></span>'
        out.append(b)
    return f'<div class="balls{" rows10" if rows10 else ""}">' + "".join(out) + "</div>"


def show_games(games, label: str, kind: str = ""):
    rows = "".join(
        f'<div class="game-row"><span class="game-label">{label} {i:02d}</span>{balls_html(sorted(g), kind, rows10=len(g) > 10)}</div>'
        for i, g in enumerate(games, 1)
    )
    st.markdown(f"<div>{rows}</div>", unsafe_allow_html=True)


def random_score_sample(p, k: int = 6, n: int = 20_000, seed: int = 7) -> np.ndarray:
    """Pontuação de jogos totalmente aleatórios (com k números), para comparar com um jogo informado."""
    rng = np.random.default_rng(seed)
    picks = np.argpartition(rng.random((n, 60)), int(k), axis=1)[:, : int(k)] + 1
    return np.log(np.clip(p[picks], 1e-12, 1.0)).sum(axis=1)


# =========================
# STREAMLIT APP
# =========================
st.set_page_config(page_title="Gerador de jogos da Mega-Sena", page_icon="🍀", layout="wide")

if "compact" not in st.session_state:
    st.session_state["compact"] = False

# ---------- Barra lateral ----------
with st.sidebar:
    st.markdown("## 🍀 Mega-Sena")

    st.markdown("#### 1. Histórico de sorteios")
    up = st.file_uploader(
        "Planilha de resultados (.xlsx)",
        type=["xlsx"],
        help="Arquivo Excel com os resultados anteriores (colunas Bola1 a Bola6 e, se possível, Data do Sorteio).",
    )

    st.markdown("#### 2. Seus jogos")
    n_cobertura = st.number_input(
        "Quantos jogos gerar", min_value=5, max_value=50, value=20, step=1,
        help="Os jogos principais são escolhidos para usar a maior variedade possível de números.",
    )
    n_top = st.number_input(
        "Jogos extras", min_value=0, max_value=10, value=2, step=1,
        help="Jogos adicionais com a maior pontuação, sem repetir demais os números dos principais. Use 0 para desligar.",
    )
    k_nums = int(st.select_slider(
        "Números por jogo",
        options=list(range(MIN_NUMEROS_JOGO, MAX_NUMEROS_JOGO + 1)),
        value=6,
        help="A Mega-Sena aceita apostas de 6 a 20 números. Quanto mais números, maior a chance — e maior o preço.",
    ))
    if k_nums == 6:
        st.caption(f"Aposta simples • chance de sena: 1 em {fmt_int(chance_sena(6))}")
    else:
        st.caption(
            f"Cada jogo vale **{fmt_int(apostas_equivalentes(k_nums))} apostas simples** "
            f"(custa {fmt_int(apostas_equivalentes(k_nums))}× o preço da aposta simples) • "
            f"chance de sena: 1 em {fmt_int(round(chance_sena(k_nums)))}"
        )
    rules0 = default_rules(k_nums, int(n_cobertura))

    seed_mode = st.radio(
        "Tipo de geração",
        ["Novos jogos a cada clique", "Repetir pelo código"],
        help="Cada geração tem um código. Informe um código para obter exatamente os mesmos jogos de novo.",
    )
    seed_text = None
    seed_error = None
    if seed_mode == "Repetir pelo código":
        seed_text = st.text_input(
            "Código do resultado",
            value=st.session_state.get("seed_text", "123"),
            help="O código aparece depois de cada geração (ex.: 0x1A2B3C). Também aceita números comuns, como 123.",
        )
        st.session_state["seed_text"] = seed_text
        try:
            _ = parse_seed_text(seed_text)
        except Exception as e:
            seed_error = str(e).replace("Seed", "Código")
            st.error(seed_error)

    run_btn = st.button("🎲 Gerar meus jogos", type="primary", use_container_width=True)

    st.markdown("#### 3. Preferências")
    modo_didatico = st.toggle("Mostrar explicação de como funciona", value=True)
    compact_toggle = st.toggle(
        "Modo impressão",
        value=st.session_state["compact"],
        key="compact_toggle_sidebar",
        help="Esconde menus para imprimir a tela com Ctrl+P.",
    )
    st.session_state["compact"] = compact_toggle

    with st.expander("⚙️ Ajustes avançados"):
        st.caption(
            "Pode deixar como está. Mude apenas se quiser experimentar. "
            "Os valores sugeridos se ajustam à quantidade de números por jogo."
        )

        st.markdown("**Como os números são escolhidos**")
        w_freq = st.slider(
            "Peso dos números que mais saíram", 0.0, 1.0, 0.55, 0.01,
            help="Quanto maior, mais os números frequentes no histórico são favorecidos.",
        )
        w_recency = st.slider(
            "Peso dos números que saíram recentemente", 0.0, 1.0, 0.45, 0.01,
            help="Quanto maior, mais os números dos últimos sorteios são favorecidos. Os dois pesos são ajustados para somar 100%.",
        )
        recency_lambda = st.number_input(
            "Rapidez com que o 'recente' perde força", min_value=0.0, max_value=0.05, value=0.004, step=0.001, format="%.3f",
            help="Valores maiores dão importância só aos sorteios mais novos. 0 = todos os sorteios contam igual.",
        )

        st.markdown("**Equilíbrio de cada jogo**")
        # a chave inclui k: ao mudar a quantidade de números, os padrões são recalculados
        min_impares = st.number_input("Mínimo de números ímpares", 0, k_nums, rules0["min_impares"], 1, key=f"min_impares_{k_nums}")
        max_impares = st.number_input("Máximo de números ímpares", 0, k_nums, rules0["max_impares"], 1, key=f"max_impares_{k_nums}")
        max_seguidos = st.number_input(
            "Máximo de números em sequência", 1, k_nums, rules0["max_seguidos"], 1, key=f"max_seguidos_{k_nums}",
            help="Ex.: 10-11-12 são 3 números em sequência. Use 1 para não permitir nenhum número seguido.",
        )
        max_por_dezena = st.number_input(
            "Máximo de números na mesma faixa", 1, 10, rules0["max_por_dezena"], 1, key=f"max_por_dezena_{k_nums}",
            help="Faixas: 01–10, 11–20, 21–30, 31–40, 41–50, 51–60.",
        )

        st.markdown("**Variedade entre os jogos**")
        cover_beta = st.slider(
            "Evitar repetir números entre os jogos", 0.0, 2.0, 0.45, 0.01,
            help="Quanto maior, mais os jogos principais se espalham pelos 60 números.",
        )
        max_overlap = st.number_input(
            "Números em comum permitidos (jogos extras)", 0, k_nums, rules0["max_overlap"], 1, key=f"max_overlap_{k_nums}",
            help="Um jogo extra pode ter no máximo esta quantidade de números iguais a qualquer outro jogo.",
        )
        max_count_total = st.number_input(
            "Vezes que um número pode aparecer no total", 1, 100, rules0["max_count_total"], 1,
            key=f"max_count_total_{k_nums}_{int(n_cobertura)}",
            help="Limite de repetições de um mesmo número somando jogos principais e extras.",
        )
        dont_increase_peak = st.toggle(
            "Extras não podem aumentar a repetição máxima", value=True,
            help="Se ligado, nenhum número passa a aparecer mais vezes do que já aparece nos jogos principais.",
        )

        st.markdown("**Desempenho**")
        pool_size = st.number_input(
            "Jogos candidatos analisados", min_value=10_000, max_value=2_000_000, value=200_000, step=10_000,
            help="Mais candidatos = escolha mais criteriosa, porém mais demorada.",
        )
        scan_top = st.number_input(
            "Melhores candidatos considerados na escolha final", min_value=5_000, max_value=300_000, value=50_000, step=5_000,
        )

        st.markdown("**Histórico de gerações**")
        enable_log = st.toggle("Salvar cada geração em arquivo", value=False)
        log_path = st.text_input("Nome do arquivo", value=DEFAULT_LOG_PATH, disabled=not enable_log)

# internamente a heurística conta "pares seguidos" (10-11-12 = 2)
max_consecutivos = int(max_seguidos) - 1

modo_compact = bool(st.session_state["compact"])
inject_css(modo_compact)


def exit_compact():
    st.session_state["compact"] = False
    st.session_state["compact_toggle_sidebar"] = False


if modo_compact:
    cols = st.columns([2, 6, 2])
    with cols[0]:
        st.button("⬅️ Sair do modo impressão", use_container_width=True, on_click=exit_compact)

st.markdown(
    """
    <div class="hero">
      <h1>🍀 Gerador de jogos da Mega-Sena</h1>
      <p>Monte jogos variados e equilibrados a partir do histórico de sorteios.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if modo_didatico:
    with st.expander("ℹ️ Como funciona (e o que ele **não** faz)", expanded=False):
        st.markdown(
            """
1. **Lê o histórico** de sorteios e calcula quais números saíram mais e quais saíram recentemente.
2. **Cria milhares de jogos candidatos**, dando um pouco mais de chance a esses números.
3. **Descarta jogos desequilibrados** (por exemplo, só números pares ou muitos números seguidos).
4. **Escolhe os jogos finais** espalhando ao máximo os 60 números, para não repetir sempre os mesmos.

⚠️ **Importante:** cada sorteio da Mega-Sena é independente e todas as combinações têm a mesma chance.
Este app é uma ferramenta de **estudo e organização** — nenhum método aumenta a probabilidade de ganhar.
            """
        )

# ---------- Carregar dados ----------
try:
    if up is not None:
        df, excel_sha, excel_name = load_megasena_from_upload(up)
    elif os.path.exists(DEFAULT_EXCEL_PATH):
        df, excel_sha, excel_name = load_megasena_from_path(DEFAULT_EXCEL_PATH)
    else:
        df = None
except Exception as e:
    st.error(f"Não consegui ler a planilha: {e}")
    st.stop()

if df is None:
    st.markdown(
        """
        <div class="empty">
          <div class="big">📂</div>
          <h3>Comece enviando o histórico de sorteios</h3>
          <div class="steps">
            1. Baixe a planilha de resultados da Mega-Sena (.xlsx).<br/>
            2. Envie o arquivo em <b>Histórico de sorteios</b>, na barra lateral.<br/>
            3. Clique em <b>🎲 Gerar meus jogos</b>.
          </div>
          <p class="muted" style="margin-top:10px">Dica: se o arquivo se chamar <code>Mega-Sena.xlsx</code> e estiver na pasta do app, ele é carregado sozinho.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

top_pos = top_by_position_with_pct(df, topk=10)
top_all = top_overall(df, topk=15)

if "runs" not in st.session_state:
    st.session_state["runs"] = {}
if "last_run_key" not in st.session_state:
    st.session_state["last_run_key"] = None

tab_run, tab_stats, tab_check, tab_report, tab_export, tab_debug = st.tabs(
    ["🎲 Meus jogos", "📊 Estatísticas", "🔍 Conferir um jogo", "📄 Relatório", "⬇️ Baixar arquivos", "🛠️ Detalhes técnicos"]
)

# =========================
# Meus jogos
# =========================
with tab_run:
    result = None
    if run_btn and seed_mode == "Repetir pelo código" and seed_error:
        st.error("O código informado não é válido. Corrija-o na barra lateral antes de gerar.")
    elif run_btn:
        seed_run = parse_seed_text(seed_text) if seed_mode == "Repetir pelo código" else secrets.randbits(64)
        w_freq_n, w_recency_n = normalize_weights(w_freq, w_recency)

        params = {
            "pool_size": int(pool_size),
            "scan_top": int(scan_top),
            "n_cobertura": int(n_cobertura),
            "n_top": int(n_top),
            "numeros_por_jogo": int(k_nums),
            "recency_lambda": float(recency_lambda),
            "w_freq": float(w_freq_n),
            "w_recency": float(w_recency_n),
            "cover_beta": float(cover_beta),
            "heuristics": {
                "max_consecutivos": int(max_consecutivos),
                "min_impares": int(min_impares),
                "max_impares": int(max_impares),
                "max_por_dezena": int(max_por_dezena),
            },
            "top_rules": {
                "max_count_total": int(max_count_total),
                "max_overlap": int(max_overlap),
                "dont_increase_peak": bool(dont_increase_peak),
            },
        }

        run_key = make_key(seed_run, excel_sha, params)
        st.session_state["last_run_key"] = run_key

        if run_key in st.session_state["runs"]:
            result = st.session_state["runs"][run_key]
        else:
            with st.status("Gerando seus jogos…", expanded=True) as gen_status:
                st.write("📈 Analisando o histórico de sorteios…")
                p = build_weights(df, w_freq=w_freq_n, w_recency=w_recency_n, recency_lambda=float(recency_lambda))

                st.write("🎰 Criando jogos candidatos…")
                prog = st.progress(0.0)

                def progress_cb(tries, hard_limit, pool_len):
                    frac = min(pool_len / max(1, int(pool_size)), 1.0)
                    prog.progress(frac, text=f"{fmt_int(pool_len)} de {fmt_int(pool_size)} jogos candidatos")

                pool, tries = generate_pool_with_progress(
                    p=p,
                    pool_size=int(pool_size),
                    seed_run=seed_run,
                    heur_min_impares=int(min_impares),
                    heur_max_impares=int(max_impares),
                    heur_max_consecutivos=int(max_consecutivos),
                    heur_max_por_dezena=int(max_por_dezena),
                    progress_cb=progress_cb,
                    k=int(k_nums),
                )

                st.write("🧩 Escolhendo a melhor combinação de jogos…")
                jogos_20, used_20, scored, chosen_set = select_coverage_games(
                    pool, p, n_games=int(n_cobertura), beta=float(cover_beta), scan_top=int(scan_top)
                )
                top_games, used_total = select_top_without_ruining(
                    scored=scored,
                    chosen_set=chosen_set,
                    used_counts=used_20,
                    k=int(n_top),
                    max_count_per_number_total=int(max_count_total),
                    max_overlap_with_coverage=int(max_overlap),
                    dont_increase_peak=bool(dont_increase_peak),
                )
                gen_status.update(label="Jogos gerados!", state="complete", expanded=False)

            result = {
                "timestamp_sp": now_sp(),
                "seed": int(seed_run),
                "excel_name": excel_name,
                "excel_sha256": excel_sha,
                "rows": int(len(df)),
                "params": params,
                "top_position": top_pos,
                "top_overall": top_all,
                "pool_len": int(len(pool)),
                "pool_tries": int(tries),
                "games_coverage": jogos_20,
                "games_top": top_games,
                "coverage_metrics_20": coverage_metrics(used_20),
                "coverage_metrics_total": coverage_metrics(used_total),
                "run_key": run_key,
            }
            st.session_state["runs"][run_key] = result

            if enable_log:
                if is_cloud():
                    st.warning("Salvar histórico em arquivo fica desligado na versão online.")
                else:
                    try:
                        save_log(result, log_path)
                        st.toast(f"Geração salva em {log_path}")
                    except Exception as e:
                        st.warning(f"Não foi possível salvar o histórico: {e}")
    else:
        _last = st.session_state.get("last_run_key")
        result = st.session_state["runs"].get(_last) if _last else None

    if result is not None:
        m20 = result["coverage_metrics_20"]
        k_res = int(result["params"].get("numeros_por_jogo", 6))
        n_jogos = len(result["games_coverage"]) + len(result["games_top"])
        cards_row([
            ("🎟️", "Jogos gerados", str(n_jogos),
             f"{len(result['games_coverage'])} principais + {len(result['games_top'])} extras • {k_res} números cada"
             + ("" if k_res == 6 else f" ({fmt_int(n_jogos * apostas_equivalentes(k_res))} apostas simples no total)")),
            ("🔢", "Números diferentes usados", f"{m20['distinct']} de 60",
             f"nenhum aparece mais de {m20['peak']}×"),
            ("🔍", "Jogos analisados", fmt_int(result["pool_len"]), "candidatos equilibrados"),
            ("🔑", "Código do resultado", seed_code(result["seed"]), "anote para repetir estes jogos", "code"),
        ])

        st.markdown("### 🟢 Jogos principais")
        st.caption("Escolhidos para cobrir o máximo de números diferentes, sem repetir sempre os mesmos.")
        show_games(result["games_coverage"], "Jogo")

        if result["params"]["n_top"] > 0:
            st.markdown("### 🟡 Jogos extras")
            if result["games_top"]:
                st.caption("Os jogos de maior pontuação que ainda mantêm a variedade.")
                show_games([t["nums"] for t in result["games_top"]], "Extra", kind="extra")
            else:
                st.info("Nenhum jogo extra atendeu às regras de variedade. Em *Ajustes avançados*, aumente os números em comum permitidos.")

        st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "🖨️ Baixar cartões para imprimir (PDF)",
                data=build_canhoto_pdf_visual_only_picks(result),
                file_name=f"jogos_megasena_{seed_code(result['seed'])}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key=f"dl_canhoto_run_{result['run_key']}",
            )
        with c2:
            with st.popover("📋 Copiar como texto", use_container_width=True):
                txt = "\n".join(f"Jogo {i:02d}: {fmt_nums(sorted(g))}" for i, g in enumerate(result["games_coverage"], 1))
                if result["games_top"]:
                    txt += "\n" + "\n".join(f"Extra {i}: {fmt_nums(sorted(t['nums']))}" for i, t in enumerate(result["games_top"], 1))
                st.code(txt, language=None)
    elif not run_btn:
        st.markdown(
            """
            <div class="empty">
              <div class="big">🎲</div>
              <h3>Pronto para gerar seus jogos</h3>
              <div class="steps">
                1. Escolha <b>quantos jogos</b> quer na barra lateral.<br/>
                2. Clique em <b>🎲 Gerar meus jogos</b>.<br/>
                3. Baixe os cartões em PDF para imprimir ou copie os números.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =========================
# Estatísticas
# =========================
with tab_stats:
    all_nums = df[BOLAS_COLS].to_numpy().reshape(-1)
    freq_all = pd.Series(Counter(int(x) for x in all_nums)).reindex(range(1, 61), fill_value=0)
    n_draws = len(df)

    cards_row([
        ("🗂️", "Sorteios no histórico", fmt_int(n_draws), ""),
        ("📅", "Primeiro sorteio",
         df[DATA_COL].min().strftime("%d/%m/%Y") if DATA_COL in df.columns and df[DATA_COL].notna().any() else "—", ""),
        ("📅", "Último sorteio",
         df[DATA_COL].max().strftime("%d/%m/%Y") if DATA_COL in df.columns and df[DATA_COL].notna().any() else "—", ""),
        ("🎯", "Chance de acertar a sena", f"1 em {fmt_int(round(chance_sena(k_nums)))}",
         "com uma aposta simples de 6 números" if k_nums == 6 else f"com um jogo de {k_nums} números"),
    ])

    st.markdown("#### 🗓️ Último sorteio do arquivo")
    st.markdown(balls_html(sorted(df[BOLAS_COLS].iloc[-1].tolist())), unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    hot = freq_all.sort_values(ascending=False, kind="stable").head(10)
    cold = freq_all.sort_values(ascending=True, kind="stable").head(10)
    with c1:
        st.markdown("#### 🔥 Números que mais saíram")
        st.markdown(balls_html(hot.index.tolist(), small=True, captions=[f"{v}×" for v in hot.values]), unsafe_allow_html=True)
    with c2:
        st.markdown("#### 🧊 Números que menos saíram")
        st.markdown(balls_html(cold.index.tolist(), kind="cold", small=True, captions=[f"{v}×" for v in cold.values]), unsafe_allow_html=True)

    st.markdown("#### Quantas vezes cada número saiu")
    chart_df = pd.DataFrame({"Número": [f"{n:02d}" for n in freq_all.index], "Vezes que saiu": freq_all.values}).set_index("Número")
    st.bar_chart(chart_df, color=GREEN)
    st.caption("Em sorteios justos, as diferenças entre os números são esperadas e não indicam tendência para o futuro.")

    with st.expander("Ver por ordem de sorteio (1º número sorteado, 2º, …)"):
        st.caption("Considera a ordem em que as bolas aparecem na planilha.")
        pcols = st.columns(3)
        for i, col in enumerate(BOLAS_COLS):
            with pcols[i % 3]:
                st.markdown(f"**{i + 1}º número**")
                tdf = pd.DataFrame(top_pos[col]).rename(columns={"n": "Número", "count": "Vezes", "pct": "% dos sorteios"})
                tdf["Número"] = tdf["Número"].map(lambda x: f"{x:02d}")
                tdf["% dos sorteios"] = tdf["% dos sorteios"].map(lambda x: f"{x:.1f}%")
                st.dataframe(tdf, use_container_width=True, hide_index=True)

# =========================
# Conferir um jogo
# =========================
with tab_check:
    st.markdown("#### 🔍 Conferir um jogo")
    st.caption(
        f"Escolha de {MIN_NUMEROS_JOGO} a {MAX_NUMEROS_JOGO} números e veja se o jogo é equilibrado, "
        "como ele se compara a jogos aleatórios e quantas vezes teria acertado no histórico."
    )

    escolhidos = st.multiselect(
        "Seus números",
        options=list(range(1, 61)),
        format_func=lambda n: f"{n:02d}",
        max_selections=MAX_NUMEROS_JOGO,
        placeholder="Clique e escolha os números",
        key="check_nums_select",
    )
    n_sel = len(escolhidos)
    sel_ok = MIN_NUMEROS_JOGO <= n_sel <= MAX_NUMEROS_JOGO
    check_btn = st.button("Conferir jogo", type="primary", disabled=not sel_ok)
    if not sel_ok:
        st.caption(f"Selecionados: {n_sel}. Escolha pelo menos {MIN_NUMEROS_JOGO}.")
    elif n_sel > 6:
        st.caption(f"{n_sel} números = {fmt_int(apostas_equivalentes(n_sel))} apostas simples.")

    if check_btn and sel_ok:
        nums_parsed = sorted(int(n) for n in escolhidos)
        k_chk = len(nums_parsed)
        w_freq_n, w_recency_n = normalize_weights(w_freq, w_recency)
        p = build_weights(df, w_freq=w_freq_n, w_recency=w_recency_n, recency_lambda=float(recency_lambda))
        score = game_score(nums_parsed, p)
        better_than = float((random_score_sample(p, k=k_chk) < score).mean() * 100)

        # regras da barra lateral valem para jogos do mesmo tamanho; para outros, usa os padrões do tamanho
        if k_chk == k_nums:
            r_chk = {"min_impares": int(min_impares), "max_impares": int(max_impares),
                     "max_consecutivos": int(max_consecutivos), "max_por_dezena": int(max_por_dezena)}
        else:
            d = default_rules(k_chk)
            r_chk = {"min_impares": d["min_impares"], "max_impares": d["max_impares"],
                     "max_consecutivos": d["max_seguidos"] - 1, "max_por_dezena": d["max_por_dezena"]}
        ev = evaluate_game_detailed(nums_parsed, **r_chk)
        hits = historical_hits(df, nums_parsed)

        st.markdown(balls_html(ev["nums"], rows10=len(ev["nums"]) > 10), unsafe_allow_html=True)
        st.write("")
        if ev["aprovado"]:
            st.success("✅ Jogo equilibrado: passa em todos os filtros configurados.")
        else:
            st.warning("⚠️ Este jogo foge do equilíbrio configurado em pelo menos um ponto (veja abaixo).")

        if k_chk != k_nums:
            st.caption(f"Jogo de {k_chk} números: usando as regras sugeridas para esse tamanho (a barra lateral está em {k_nums}).")

        if hits["sena"]:
            datas = ", ".join(d.strftime("%d/%m/%Y") for d in hits["datas_sena"][:5])
            st.info(f"📌 Este jogo teria acertado a **sena {hits['sena']}×** no histórico" + (f" ({datas})." if datas else "."))

        st.markdown("##### Se você tivesse jogado estes números em todos os sorteios do arquivo")
        cards_row([
            ("🏆", "Sena (6 acertos)", f"{hits['sena']}×", ""),
            ("🥈", "Quina (5 acertos)", f"{hits['quina']}×", ""),
            ("🥉", "Quadra (4 acertos)", f"{hits['quadra']}×", ""),
            ("🗂️", "Sorteios conferidos", fmt_int(len(df)), ""),
        ])

        cards_row([
            ("📊", "Comparado a jogos aleatórios", f"{better_than:.0f}%",
             "dos jogos aleatórios têm pontuação menor"),
            ("➕", "Soma dos números", str(ev["soma"]),
             f"média dos sorteios: {df[BOLAS_COLS].sum(axis=1).mean():.0f}" if k_chk == 6
             else f"média esperada para {k_chk} números: {k_chk * 30.5:.0f}"),
            ("⚖️", "Ímpares / pares", f"{ev['impares']} / {ev['pares']}", ""),
            ("🔗", "Maior sequência", str(ev["max_seq"] + 1) if ev["max_seq"] else "—",
             "números seguidos" if ev["max_seq"] else "nenhum número seguido"),
        ])

        st.markdown("##### Equilíbrio do jogo")
        st.dataframe(
            pd.DataFrame(
                [{"": "✅" if c["ok"] else "❌", "Critério": c["criterio"], "Seu jogo": c["valor"], "Permitido": c["limite"]} for c in ev["checks"]]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("##### Quantas vezes cada número já saiu")
        stats = get_number_stats(df, ev["nums"])
        st.markdown(
            balls_html([s_["n"] for s_ in stats], captions=[f"{s_['count']}×" for s_ in stats]),
            unsafe_allow_html=True,
        )
        st.caption(f"Em {fmt_int(len(df))} sorteios. A média esperada para cada número é de {len(df) * 6 / 60:.0f} vezes.")

# =========================
# Relatório
# =========================
with tab_report:
    last_key = st.session_state.get("last_run_key")
    runs = st.session_state.get("runs", {})
    if not last_key or last_key not in runs:
        st.info("Gere seus jogos primeiro (botão **🎲 Gerar meus jogos**, na barra lateral) para ver o relatório.")
    else:
        result = runs[last_key]
        st.markdown("#### 📄 Resumo da geração")
        for b in build_exec_summary(result):
            st.markdown(f"- {b}")

        st.markdown('<div class="hr"></div>', unsafe_allow_html=True)
        report_text = build_report_text(result)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button(
                "📄 Relatório completo (PDF)",
                data=build_report_pdf(result),
                file_name=f"relatorio_megasena_{seed_code(result['seed'])}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "🖨️ Cartões para imprimir (PDF)",
                data=build_canhoto_pdf_visual_only_picks(result),
                file_name=f"jogos_megasena_{seed_code(result['seed'])}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key=f"dl_canhoto_report_{result['run_key']}",
            )
        with c3:
            st.download_button(
                "📝 Relatório em texto (TXT)",
                data=report_text.encode("utf-8"),
                file_name=f"relatorio_megasena_{seed_code(result['seed'])}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with st.expander("Ver o relatório em texto"):
            st.text_area("Relatório", report_text, height=380, label_visibility="collapsed")
        st.caption("Para imprimir a tela: ligue **Modo impressão** na barra lateral e use Ctrl+P.")

# =========================
# Baixar arquivos
# =========================
with tab_export:
    last_key = st.session_state.get("last_run_key")
    runs = st.session_state.get("runs", {})
    if not last_key or last_key not in runs:
        st.info("Nenhum jogo gerado ainda. Clique em **🎲 Gerar meus jogos** na barra lateral.")
    else:
        result = runs[last_key]
        k_res = int(result["params"].get("numeros_por_jogo", 6))
        dez_cols = [f"Dezena {i}" for i in range(1, k_res + 1)]
        jogos_df = pd.DataFrame([sorted(g) for g in result["games_coverage"]], columns=dez_cols)
        jogos_df.insert(0, "Jogo", [f"Jogo {i:02d}" for i in range(1, len(jogos_df) + 1)])
        extras_df = pd.DataFrame(
            [
                {"Jogo": f"Extra {i}", **dict(zip(dez_cols, sorted(t["nums"]))), "Pontuação": round(float(t["score"]), 4)}
                for i, t in enumerate(result["games_top"], 1)
            ],
            columns=["Jogo", *dez_cols, "Pontuação"],
        )

        st.markdown("#### ⬇️ Baixar arquivos")
        st.caption(f"Código do resultado: **{seed_code(result['seed'])}**")

        out = BytesIO()
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            pd.concat([jogos_df, extras_df.drop(columns=["Pontuação"])], ignore_index=True).to_excel(writer, sheet_name="Jogos", index=False)
            extras_df.to_excel(writer, sheet_name="Extras", index=False)
            pd.DataFrame(result["top_overall"]).rename(
                columns={"n": "Número", "count": "Vezes que saiu", "pct": "% das bolas"}
            ).to_excel(writer, sheet_name="Mais sorteados", index=False)
            rows = []
            for i, col in enumerate(BOLAS_COLS, 1):
                for item in result["top_position"][col]:
                    rows.append({"Ordem do sorteio": f"{i}º número", "Número": item["n"], "Vezes": item["count"], "%": item["pct"]})
            pd.DataFrame(rows).to_excel(writer, sheet_name="Por ordem de sorteio", index=False)
            pd.DataFrame({"Resumo": [b.replace("**", "").replace("*", "") for b in build_exec_summary(result)]}).to_excel(
                writer, sheet_name="Resumo", index=False
            )
            pd.json_normalize(result["params"]).to_excel(writer, sheet_name="Ajustes (técnico)", index=False)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button(
                "📊 Planilha Excel com tudo",
                data=out.getvalue(),
                file_name=f"megasena_{seed_code(result['seed'])}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                type="primary",
            )
        with c2:
            st.download_button(
                "📋 Lista de jogos (CSV)",
                data=pd.concat([jogos_df, extras_df.drop(columns=["Pontuação"])], ignore_index=True).to_csv(index=False).encode("utf-8"),
                file_name=f"jogos_megasena_{seed_code(result['seed'])}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c3:
            st.download_button(
                "🧾 Dados completos (JSON)",
                data=json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=f"megasena_result_{seed_code(result['seed'])}.json",
                mime="application/json",
                use_container_width=True,
                help="Formato para programadores e para reprocessar os dados.",
            )

# =========================
# Detalhes técnicos
# =========================
with tab_debug:
    st.markdown("#### 🛠️ Detalhes técnicos")
    st.markdown(f"- Arquivo: **{excel_name}**")
    st.markdown(f"- SHA256: `{excel_sha}`")
    st.markdown(f"- Sorteios válidos: **{len(df)}**")
    st.markdown(f"- Gerações guardadas nesta sessão: **{len(st.session_state.get('runs', {}))}**")

    with st.expander("Prévia da planilha (15 primeiras linhas)"):
        st.dataframe(df.head(15), use_container_width=True)

    last_key = st.session_state.get("last_run_key")
    if last_key and last_key in st.session_state.get("runs", {}):
        r = st.session_state["runs"][last_key]
        with st.expander("Parâmetros e métricas da última geração"):
            st.markdown(f"Seed: `{r['seed']}` • Run key: `{r['run_key']}` • Tentativas: {fmt_int(r['pool_tries'])}")
            st.json({"params": r["params"], "metricas_principais": r["coverage_metrics_20"], "metricas_total": r["coverage_metrics_total"]})
