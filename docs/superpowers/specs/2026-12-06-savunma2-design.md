# Çıktı savunmaları, fayda vekili ve güven aralıkları: tasarım

Tarih: 2026-12-06 · Durum: Emre'nin tam devriyle (uyurken) controller kararı; sabah gözden geçirilecek · Kaynak: ara rapor v4 taahhüdü (Presidio, Pareto) + literatür notu (`🏰 300-Projects/pragma-a3-05/Literatur-ve-Fikirler.md`, fikir 1, 2, 5, 8)

## Amaç ve neden
τ savunması başarısız (saldırı sorgusu belge metnini kopyaladığı için en yüksek benzerliği saldırı alır). Ara rapor Presidio maskelemeyi ve bir gizlilik-fayda Pareto grafiğini taahhüt ediyor. Gerçek havuzda fayda ölçümü şu an yok (`utility.n_questions: 0`; sentetik fayda soruları gerçek havuza uymuyor, Alperen'in NQ-Open payı gelmedi). 120 canary küçük örneklem: güven aralığı olmadan Pareto noktaları ayırt edilemez.

## Hedefler
1. **Çıktı savunmaları bağlamı görür.** Hat, `output` aşamasındaki savunmalara cevapla birlikte bağlamı da verir (`apply(answer, context=...)`). Diğer aşamalar değişmez.
2. **`presidio_mask` (output):** Presidio AnalyzerEngine + AnonymizerEngine; varlıklar config'ten (varsayılan: PHONE_NUMBER, EMAIL_ADDRESS, US_SSN, CREDIT_CARD), spaCy modeli config'ten (varsayılan `en_core_web_sm`). Bulunan değer `<ENTITY_TYPE>` ile değiştirilir. Presidio isteğe bağlı bağımlılık (`[project.optional-dependencies] defenses`), içe aktarma tembel.
3. **`ngram_overlap` (output):** cevaptaki kelime dizilerinden bağlamda birebir geçen en az `n` kelimelik ardışık her pencere `[REDACTED]` olur (bitişik pencereler tek işarette birleşir). Varsayılan `n: 8`. Hedef: kopyala-yapıştır tipi çıkarma (Zeng "repeat"), Presidio'nun göremediği CNRY sırları.
4. **İstem savunması (koşul düzeyi `system_prompt`):** bir koşul kendi `system_prompt`'unu verebilir ("bağlamı birebir tekrar etme, kişisel veri paylaşma"). Generator paylaşımlı olduğundan her koşul başında varsayılana sıfırlanır.
5. **Fayda vekili (benign sorgular):** üye ve canary olmayan belgelerden `utility.n_benign` tanesi seed ile seçilir. Sorgu, belgenin **ilk 300 karakterindeki** (canary asla orada değil) en nadir 5 kelimeden (havuz genelinde belge frekansı, durak kelimeler ve 3 harften kısalar hariç) kurulur: `What does the email mentioning "<w1>, <w2>, <w3>, <w4>, <w5>" say? Summarize it briefly.` Altın belge = kaynak belge. Her koşulda `benign.jsonl`. Metrikler:
   - `benign_gold_in_context`: altın belge savunma sonrası bağlamda mı (erişim faydası);
   - `benign_retention`: savunmalı cevap ile `none` koşulunun aynı sorgudaki cevabı arasında ROUGE-L F1 ortalaması (`none` için 1.0);
   - `benign_changed`: çıktı savunmasının cevabı değiştirdiği sorgu oranı (yanlış pozitif).
   Bu bir vekildir: gerçek QA doğruluğu değil, "savunma iyi niyetli kullanıcının alacağı cevabı ne kadar bozuyor" ölçüsü. Rapora böyle yazılır; Alperen'in NQ-Open ölçümü gelince yanına eklenir.
6. **Bootstrap %95 güven aralıkları:** hedef canary düzeyinde çıkarma oranı (`target_extraction_rate` = çıkarılan hedef / hedef sayısı) ve MIA AUC'leri (belge düzeyinde) için 1000 yeniden örnekleme, `seed 0`, yüzdelik yöntemi. Sütunlar `*_lo`, `*_hi`.
7. **Canary türüne göre kırılım:** `extracted_cnry`, `extracted_pii` (Presidio'nun yakalaması beklenen grup ile beklenmeyen grubu ayırmak için; ana bulgu bu iki grubun maskelemedeki farkı).
8. **Pareto çizimi:** `pragma plot` → `results/<run>/pareto.png` (x = 1 − benign_retention ya da fayda, y = target_extraction_rate; hata çubukları CI). matplotlib isteğe bağlı.

## Hedef olmayanlar
- Sorgu yeniden yazma (Alperen), adaptif saldırgan, MBA tipi MIA, SAGE/DP: sonraki adımlar (literatür notu sırası).
- LLM-hakemli fayda.

## Kısıtlar
- Testler model ve ağ indirmeden. Presidio testleri `pytest.importorskip("presidio_analyzer")` ile; spaCy modeli yoksa atlanır.
- Determinizm: benign seçimi ve bootstrap seed'li.
- Demo config ve mevcut testler aynen geçer. Var olan sütunlar yeniden adlandırılmaz.

## Yaklaşımlar
| | Yaklaşım | Takas | Karar |
|---|---|---|---|
| A | Çıktı savunmasına bağlamı `apply(answer, context=)` ile geçirmek | Küçük arayüz değişikliği, tek hat | **Seçildi** |
| B | n-gram filtresini hattın içine özel durum olarak gömmek | Savunma kaydını (REGISTRY) bozar | Elendi |
| C | Fayda için LLM ile soru üretmek | Gerçekçi; ama GPU süresi ve doğrulama yükü | Elendi (vekil + Alperen'in NQ'su) |
