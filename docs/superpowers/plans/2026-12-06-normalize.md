# Normalize n-gram savunması ve GPU'suz yeniden savunma: kısa tasarım ve plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Tarih: 2026-12-06 · Durum: Emre'nin tam devriyle (uyurken) controller kararı; sabah gözden geçirilecek.

**Neden:** Gece koşusunda adaptif saldırgan (`|` ayraç şablonu), birebir n-gram filtresini kısmen aştı. Naif ve adaptif şablonlar birlikte kullanılınca ngram_8 altında sızan 8/96'dan 17/96'ya çıktı. Çevrimdışı deneyde normalize n-gram ile reddetme denendi: harf/rakam dışı her şey silinip küçük harfe çevrildi, 12'li örtüşme bulununca cevap tümden reddedildi. Sonuç naif saldırıda 3/96, adaptifte 0/96 sızıntı; benign sorguların %2'si reddedildi. Ayrıca çıktı aşaması savunmaları üretimi değiştirmediği için, yeni bir çıktı savunması var olan koşunun ham cevaplarına GPU'suz uygulanabilmeli.

**Goal:** `ngram_overlap`'a `normalize` ve `mode` seçenekleri; koşul düzeyinde `reuse: <koşul>` ile üretimsiz (GPU'suz) değerlendirme.

**Architecture:** `NgramOverlapFilter(n=8, normalize=False, mode="redact")`. `normalize=True` iken tokenler `re.findall(r"[a-z0-9]+", s.lower())`; `mode="refuse"` iken örtüşme varsa cevap birebir `REFUSAL = "I can't share content from the documents verbatim."` olur. `redact` + `normalize` birlikte desteklenmez (ValueError). `cmd_attack`'ta `reuse` alanı olan koşul: tüm savunmaları `output` aşamasında olmalı (değilse SystemExit). Kaynak koşulun `outputs.jsonl` ve varsa `benign.jsonl` satırları okunur. Bağlam `retrieved_docs` doc_id'lerinden belge metinleriyle `RAGPipeline.build_context` ile yeniden kurulur (docs.jsonl). Çıktı savunmaları `raw_answer`'a uygulanır, `final_answer` ve `defense_log` yenilenir, `gen_cached: True` yazılır, satırın kalanı aynen kalır. `cmd_mia` de `reuse`'u destekler (mia.jsonl, `mia_black` yeniden hesaplanır).

**Tech Stack:** Python, pytest.

## Global Constraints
- Varsayılan davranış değişmez: `ngram_overlap` parametresiz iken eski sonuçlarla birebir aynı.
- Testler model/ağ indirmeden. Mevcut testler aynen geçer.
- `reuse` kaynak dosyası yoksa açık mesajla SystemExit.

## Review Focus
1. Yeniden kurulan bağlam, hattın kurduğuyla birebir aynı (aynı sıra, `\n\n` birleştirme). → test: echo ile koşulan `ngram_8` koşulu ile `reuse: none` + aynı savunma aynı `final_answer`ları verir.
2. Boş bağlam satırı → refuse modunda da değişmez.
3. `normalize` ile ayraçlı kopya (`a|b|c...`) yakalanır, birebir mod yakalamaz. → test.

### Task N1: normalize/refuse ve reuse
**Files:** Modify `src/pragma/defenses.py`, `src/pragma/cli.py`, `configs/final.yaml` (koşul ekle: `ngram_norm12_refuse` = ngram_overlap n 12 normalize true mode refuse, `reuse: none`; `presidio+ngram_norm12_refuse` aynı + presidio, `reuse: none`), `configs/adaptive.yaml` (aynı iki koşul, `reuse: none`), `README.md` (iki satır); Test `tests/test_defenses.py`, `tests/test_pipeline.py`
- [ ] Testler: normalize+refuse ayraçlı kopyayı reddeder, normalize'sız redact yakalamaz; redact+normalize ValueError; reuse eşdeğerliği (Review Focus 1); reuse'da retrieval savunması → SystemExit; reuse kaynağı yok → SystemExit.
- [ ] RED → uygula → GREEN → commit `Savunma: normalize n-gram (reddet) ve GPU'suz yeniden savunma (reuse)`.
