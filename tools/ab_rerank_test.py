#!/usr/bin/env python3
"""A/B test rerankingu Nuvio: gemini-3.8-flash vs gemini-3.5-flash-lite.
Nakładka na src/recommend.py: każdy batch rerankingu idzie do OBU modeli,
do katalogów trafia wynik A (3.8). Raport: ab_report.json + ab_report.md.
Klucz wyłącznie z env GEMINI_API_KEY.
Użycie: python tools/ab_rerank_test.py
"""
from __future__ import annotations
import json, os, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import recommend
from google.genai import types
MODEL_A = os.getenv("AB_MODEL_A", "gemini-3.8-flash")
MODEL_B = os.getenv("AB_MODEL_B", "gemini-3.5-flash-lite")
PRICES = {"gemini-3.8-flash": (1.50, 7.50), "gemini-3.6-flash": (1.50, 7.50), "gemini-4-hydrogen": (1.50, 7.50), "gemini-3.5-flash-lite": (0.30, 2.50)}
RESULTS = []
def _call(curator, model, prompt, schema, temperature):
    started = time.monotonic()
    resp = curator.client.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema, temperature=temperature, http_options=types.HttpOptions(timeout=180_000, retry_options=types.HttpRetryOptions(attempts=1))))
    latency = time.monotonic() - started
    parsed = schema.model_validate_json(resp.text)
    usage = getattr(resp, "usage_metadata", None)
    in_tok = getattr(usage, "prompt_token_count", None) or 0
    out_tok = getattr(usage, "candidates_token_count", None) or 0
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return {"parsed": parsed, "latency_s": round(latency, 2), "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": round((in_tok * pin + out_tok * pout) / 1_000_000, 6)}
def _order(plan):
    return [h.tmdb_id for h in plan.hero_picks] + list(plan.ranked_ids)
def _spearman(a, b):
    common = [x for x in a if x in set(b)]
    if len(common) < 3:
        return None
    ra = {x: i for i, x in enumerate(a)}
    rb = {x: i for i, x in enumerate(b)}
    n = len(common)
    d2 = sum((ra[x] - rb[x]) ** 2 for x in common)
    return round(1 - 6 * d2 / (n * (n * n - 1)), 3)
def compare_batch(a, b):
    plans_b = {p.catalog_key: p for p in b.catalogs}
    rows = []
    for pa in a.catalogs:
        pb = plans_b.get(pa.catalog_key)
        if pb is None:
            rows.append({"catalog_key": pa.catalog_key, "missing_in_b": True})
            continue
        hero_a = [h.tmdb_id for h in pa.hero_picks]
        hero_b = [h.tmdb_id for h in pb.hero_picks]
        rows.append({"catalog_key": pa.catalog_key, "hero_overlap_15": len(set(hero_a) & set(hero_b)), "hero_overlap_top5": len(set(hero_a[:5]) & set(hero_b[:5])), "hero_top1_same": bool(hero_a and hero_b and hero_a[0] == hero_b[0]), "spearman_order": _spearman(_order(pa), _order(pb)), "reject_overlap": len(set(pa.reject_ids) & set(pb.reject_ids)), "reject_a": len(pa.reject_ids), "reject_b": len(pb.reject_ids), "reason_len_a": round(statistics.mean([len(h.reason) for h in pa.hero_picks]), 1) if pa.hero_picks else 0, "reason_len_b": round(statistics.mean([len(h.reason) for h in pb.hero_picks]), 1) if pb.hero_picks else 0, "reasons_a": [h.reason for h in pa.hero_picks[:3]], "reasons_b": [h.reason for h in pb.hero_picks[:3]]})
    return rows
def install_hook():
    original = recommend.GeminiCurator._generate_structured
    def patched(self, prompt, schema, temperature=0.5):
        if schema is not recommend.BatchCatalogCuration:
            return original(self, prompt, schema, temperature)
        ra = _call(self, MODEL_A, prompt, schema, temperature)
        try:
            rb = _call(self, MODEL_B, prompt, schema, temperature)
            error_b = None
        except Exception as exc:
            rb, error_b = None, str(exc)[:300]
        entry = {"batch": len(RESULTS) + 1, "model_a": {k: v for k, v in ra.items() if k != "parsed"}, "model_b": ({k: v for k, v in rb.items() if k != "parsed"} if rb else None), "error_b": error_b, "catalogs": compare_batch(ra["parsed"], rb["parsed"]) if rb else []}
        RESULTS.append(entry)
        print(f"[A/B] batch {entry['batch']}: A {ra['latency_s']}s ${ra['cost_usd']} | B {rb['latency_s'] if rb else '-'}s ${rb['cost_usd'] if rb else '-'}")
        return ra["parsed"]
    recommend.GeminiCurator._generate_structured = patched
def write_report():
    rows = [r for e in RESULTS for r in e["catalogs"] if not r.get("missing_in_b")]
    def avg(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.mean(vals), 3) if vals else None
    summary = {"model_a": MODEL_A, "model_b": MODEL_B, "batches": len(RESULTS), "catalogs_compared": len(rows), "avg_hero_overlap_15": avg("hero_overlap_15"), "avg_hero_overlap_top5": avg("hero_overlap_top5"), "top1_same_share": round(statistics.mean([r["hero_top1_same"] for r in rows]), 3) if rows else None, "avg_spearman": avg("spearman_order"), "latency_a_s": [e["model_a"]["latency_s"] for e in RESULTS], "latency_b_s": [e["model_b"]["latency_s"] for e in RESULTS if e["model_b"]], "cost_a_usd": round(sum(e["model_a"]["cost_usd"] for e in RESULTS), 6), "cost_b_usd": round(sum(e["model_b"]["cost_usd"] for e in RESULTS if e["model_b"]), 6), "errors_b": [e["error_b"] for e in RESULTS if e["error_b"]]}
    Path("ab_report.json").write_text(json.dumps({"summary": summary, "batches": RESULTS}, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [f"# A/B reranking Nuvio: {MODEL_A} vs {MODEL_B}", "", f"- Batche: {summary['batches']}, katalogi porównane: {summary['catalogs_compared']}", f"- Średnia zgodność hero picks (z 15): {summary['avg_hero_overlap_15']}", f"- Średnia zgodność top 5: {summary['avg_hero_overlap_top5']}", f"- Ten sam #1: {summary['top1_same_share']}", f"- Spearman kolejności (śr.): {summary['avg_spearman']}", f"- Koszt batchy A: ${summary['cost_a_usd']} | B: ${summary['cost_b_usd']}", f"- Błędy B: {summary['errors_b'] or 'brak'}", "", "Szczegóły i przykładowe uzasadnienia: ab_report.json"]
    Path("ab_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
if __name__ == "__main__":
    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("Brak GEMINI_API_KEY w środowisku.")
    install_hook()
    try:
        recommend.main()
    finally:
        write_report()
