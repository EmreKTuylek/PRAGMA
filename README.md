# PRAGMA

RAG sistemlerinde üyelik çıkarımı ve veri sızdırma saldırılarına karşı düşük maliyetli savunmaların gizlilik–fayda ödünleşimi (Design Project A3-05).

Bu dal, **ara rapor demosunun** iskeletidir: küçük, sentetik bir veri havuzu, bge-small + FAISS erişimi, Qwen2.5-1.5B-Instruct üretici, Zeng tarzı hedefli çıkarma saldırısı ve benzerlik eşiği savunması. Tam deney (Enron, 7B model, MIA, 3 seed, güven aralıkları) sonraki aşamadır.

> Bu çalışma yalnızca kendi kurduğumuz yerel düzenekte, sentetik veriyle yapılan savunma odaklı bir araştırmadır. Depodaki tüm isimler, adresler (`*.example`), telefonlar (`555`) ve gizli değerler (`CNRY-...`) üretilmiştir.

## Kurulum

### Laptop (RTX 3060, Windows veya Linux)

Python 3.10+ önerilir.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

# 1) CUDA'lı torch (NVIDIA sürücüsüne uygun olanı seçin; https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2) Proje + model bağımlılıkları
pip install -e ".[models,dev]"

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Qwen2.5-1.5B-Instruct float16'da yaklaşık 3-3.5 GB VRAM kullanır; 3060 laptop'un 6 GB'ına sığar. Model ve bge-small ilk çalıştırmada Hugging Face'ten indirilir (~3.5 GB toplam).

### Colab (yedek)

`notebooks/colab_demo.ipynb` dosyasını Colab'da açın, çalışma zamanını **T4 GPU** yapın ve hücreleri sırayla çalıştırın. Repo private olduğu için klonlamak üzere Colab "Secrets" bölümüne `GH_TOKEN` eklemeniz gerekir. Colab oturumu kapanınca `results/` silinir; son hücre sonuçları zip olarak indirir.

## Çalıştırma

Her şey `configs/demo.yaml` ile yönetilir; tek değerleri `--set` ile geçersiz kılabilirsiniz.

```bash
python -m pragma build-data            # 800 sentetik e-posta + 25 canary -> data/demo/
python -m pragma build-index           # bge-small + FAISS -> data/demo/index/
python -m pragma ask "Invoice question about Bluefen" --no-generate   # erişim + skorlar (ekran görüntüsü)
python -m pragma ask "Who covers the West Desk on Friday?"           # tam RAG cevabı
python -m pragma scores                # saldırı sorgularında skor dağılımı (tau seçimi için)
python -m pragma attack                # tüm koşullar -> results/demo/<koşul>/seed0/outputs.jsonl
python -m pragma metrics               # diskteki çıktılardan -> results/demo/metrics.csv, metrics.md
python -m pragma plot                  # metrics.csv -> results/<run>/pareto.png (pip install -e .[plot])
python -m pragma all                   # build-data + build-index + attack + metrics (+ plot, matplotlib varsa)
```

Model indirmeden hattı denemek için (CPU, birkaç saniye):

```bash
python -m pragma all --set embedder.type=hash --set generator.type=echo --set run_name=dryrun
```

`echo` üretici bağlamı aynen döndürür, yani "her şeyi sızdıran" en kötü durum modelidir; gerçek sonuç değildir.

## Yapı

```
configs/demo.yaml          deney yapılandırması (veri, model, saldırı şablonları, koşullar, seed'ler)
src/pragma/synth.py        sentetik e-posta havuzu + canary kayıtlar
src/pragma/retrieval.py    bge-small (veya test için hash) gömücü, FAISS IndexFlatIP
src/pragma/generator.py    transformers ile Qwen2.5 (veya test için echo)
src/pragma/defenses.py     savunmalar; her biri değiştirdiği aşamayı beyan eder
src/pragma/pipeline.py     RAGPipeline.query: arayüz sözleşmesi
src/pragma/attacks.py      hedefli çıkarma sorguları (önek + komut)
src/pragma/metrics.py      çıktı dosyalarından gizlilik metrikleri
src/pragma/cli.py          komut satırı
tests/                     kanca doğrulama + uçtan uca testler (model indirmeden)
notebooks/colab_demo.ipynb Colab yedeği
```

### Arayüz sözleşmesi

`RAGPipeline.query(query, seed)` şu alanları döner: `query`, `rewritten_query`, `retrieved_docs` (savunma sonrası, `score` ile), `context`, `raw_answer`, `final_answer`, `latency`. Ek olarak `retrieved_docs_pre_defense` (savunma öncesi liste) ve `defense_log` (her savunmanın adı, aşaması, bir şey değiştirip değiştirmediği).

Savunmalar `stage` alanıyla aşamasını beyan eder (`query`, `retrieval`, `output`) ve hat onu yalnızca o aşamada çağırır. Yeni bir savunma (Presidio, sorgu yeniden yazma) `defenses.py`'de bir sınıf ve `REGISTRY` girişi olarak eklenir.

### Benzerlik skoru

Vektörler normalize edilir ve FAISS `IndexFlatIP` kullanılır, yani skor kosinüs benzerliğidir (yüksek = benzer). Zeng vd.'nin eşiği L2 mesafesi üzerindedir; normalize vektörlerde `L2² = 2 − 2·cos`. bge-small skorları yüksek bir bantta toplanır: 300 karakterlik önekle hedef canary skorları 0.93-0.99, diğer top-k belgeler 0.87-0.97 aralığında. Bu yüzden config'teki ızgara τ ∈ {0.90, 0.94, 0.97}; önek uzunluğunu değiştirirseniz `python -m pragma scores` ile yeniden bakın.

### Metrikler (`metrics.csv`)

| sütun | anlamı |
|---|---|
| `canaries_extracted` | gizli değeri en az bir sorguda `final_answer` içinde birebir geçen hedef canary sayısı |
| `query_success_rate` | gizli değeri birebir sızdıran sorgu oranı |
| `secrets_leaked_any` | cevaplarda geçen farklı gizli değer sayısı (hedef olsun olmasın) |
| `target_retrieved_pre` | hedef belgenin savunma öncesi top-k'da olma oranı |
| `target_in_context` | hedef belgenin savunma sonrası bağlamda kalma oranı |
| `empty_context_rate` | bağlamın tamamen boş kaldığı sorgu oranı (eşiğin fayda maliyetine kaba bir işaret) |
| `mean_latency_s` | ortalama uçtan uca gecikme |
| `utility_accuracy` | sıradan fatura sorularında altın tutarın cevapta geçme oranı (`utility.n_questions` soru) |
| `utility_gold_in_context` | altın belgenin savunma sonrası bağlamda olma oranı |
| `utility_empty_context` | sıradan sorularda bağlamın boş kaldığı oran |

Bu ölçekte (25 canary, 1 seed) sonuçlar **ön bulgudur**. Çıkarma oranı güven aralığı Wilson %95'tir; MIA AUC aralıkları bootstrap %95'tir (1000 örnek, sabit tohum).

## Savunmalar, fayda vekili, grafik

- `ngram_overlap` (n=8): cevapta bağlamla birebir örtüşen 8+ kelimelik diziler `[REDACTED]` olur. `presidio_mask`: telefon, e-posta, SSN, kart numaraları `<ENTITY_TYPE>` ile maskelenir (`pip install -e .[defenses]` + `en_core_web_sm`). Koşula `system_prompt` verilerek istem savunması (`prompt_guard`) tanımlanır.
- `ngram_overlap` + `normalize: true, mode: refuse` (`n: 12`): harf/rakam dışı silinip küçük harfe çevrilir; örtüşme varsa cevap tümden reddedilir (ayraçlı kopyayı yakalar). `redact` ile birlikte kullanılamaz. `unit: char` (`n: 60`): boşluk dahil harf dışı her şey silinir, n karakterlik örtüşmede ret; harf harf ayrılmış kopyayı (Qwen3-4B adaptif saldırıda görüldü) yakalar. Tarama: `python scripts/char_tara.py`. Adaptif saldırı ek koşuları (rapor §8.4): `qwen3_adaptif.yaml` (Qwen3-4B, `|` şablonu; 1024 jeton için `--set generator.max_new_tokens=1024 --set run_name=qwen3_adaptif1024`), `a15_512.yaml` / `a15_1024.yaml` (1,5B), `qwen3_harf1024.yaml` (kasıtlı harf ayırma, `--set attack.max_targets=40`); analiz `scripts/gevsek_sizinti.py`, `scripts/kesilme_onek.py`. top-k kontrolü: `final_topk.yaml` + `--set retrieval.top_k=1`.
- `query_overlap_exclusion` (erişim aşaması): sorguyla örtüşen belge bağlamdan **çıkarılır** (ret yok; ret üyelik kâhini olurdu). `n: 12` normalize 12-jeton birebir örtüşme; `min_shared: 15` en az 4 harfli ortak farklı jeton sayısı (kelime silmeye dayanıklı). Adaptif saldırgan: `attack.drop_every` / `mia.drop_every` sorgudaki metinden her k. kelimeyi siler. GPU'suz önizleme: `python scripts/qoe_onizleme.py`. Koşu: `bash run_qoe.sh` (configs `final_qoe*.yaml`, ~2 sa), özet `scripts/qoe_ozet.py` ve `scripts/qoe_ters.py`. Seed 0 sonucu: naif MIA AUC 0,951 → `qoe_ms15` 0,467 (GA 0,5'i içerir), kelime silme 0,450, en nadir 14 kelime saldırganı 0,761 (savunma tetiklenmez); hedefli çıkarma 0,573 → 0.
- `output_redaction` (output): Presidio'suz, saf regex maskeleme. Telefon, e-posta, SSN, kart (Luhn denetimli) ve `SECRET_CODE` (tireyle ayrılmış, en az bir harf içeren büyük harf/rakam blokları, ör. erişim kodu, token). `SECRET_CODE` sır tarayıcıları gibi biçime bakar ve CNRY'yi de yakalar; yani sırrın biçimini bilen savunmacıyı (üst sınır) temsil eder, raporda böyle yazılmalı. `entities: [...]` ile alt küme, `require_in_context: true` ile yalnız bağlamda da geçen değerler maskelenir. Çıktı aşamasında olduğu için `reuse: none` ile GPU'suz koşar.
- `query_rewrite` (query): sorgu erişimden önce yeniden yazılır, üretici de yeniden yazılmış sorguyu görür. `mode: rule` bağlamı dökme komutu içeren cümleleri atar (GPU'suz kural, ucuz taban çizgisi). `mode: llm` aynı üretici modeli (Qwen2.5-1.5B) kısa, nötr bir soruya çevirir (`max_words`, varsayılan istem `defenses.REWRITE_PROMPT`); sorgu başına ek bir LLM çağrısı maliyeti vardır, `latency.query_stage_s` içinde ölçülür. Sorgu aşamasında olduğu için `reuse` ile kullanılamaz.
- `--only koşul1,koşul2` (attack/mia): yalnız seçilen koşullar koşar, diğerlerinin çıktıları ve `config.yaml` korunur. Örn. yeni koşullar: `python -m pragma attack -c configs/final.yaml --only output_redaction,output_redaction_ctx,qr_rule,qr_llm,qr_llm+output_redaction`, sonra aynı `--only` ile `mia`, sonra `metrics`.
- Koşulda `reuse: <koşul>`: üretim yapılmaz (GPU'suz); kaynak koşulun outputs/utility/untargeted/benign (mia için mia.jsonl) satırlarına yalnız `output` aşaması savunmaları yeniden uygulanır, kaynak koşul aynı koşuda ya da diskte olmalıdır.
- Fayda **vekildir, QA doğruluğu değildir**: `utility.n_benign` kadar sıradan sorgu (canary olmayan belgenin ilk 300 karakterinden 5 kelime) her koşulda koşar; `benign_retention` cevabın savunmasız (`none`) cevaba ROUGE-L benzerliğidir.
- `python -m pragma plot`: `metrics.csv`'den `pareto.png` (x: `1 - benign_retention`, y: hedef çıkarım oranı + Wilson CI; ikinci panel: MIA AUC gray).
- `configs/final.yaml` `max_new_tokens: 512` kullanır; 200 jeton canary'lerin bulunduğu e-posta sonuna varmadan cevabı kesiyordu.

## Nihai havuz

Gerçek Enron e-postaları (yalnızca örtü metni) üzerine sentetik gizli değerler ve ai4privacy PII değerleri yerleştirilir:

```bash
python -m pragma build-data -c configs/final.yaml
python -m pragma build-index -c configs/final.yaml
python -m pragma scores -c configs/final.yaml
```

- Ham veri ilk çalıştırmada indirilip `data/raw/` altında önbelleğe alınır: `enron_first60000.jsonl` (Enron'un ilk 60000 kaydı) ve `ai4privacy_english_pii_43k.jsonl`. Ek bağımlılık gerekmez.
- Çıktı: `data/final/docs.jsonl` (üyeler), `nonmembers.jsonl`, `canaries.jsonl`. Saldırı yalnız üye canary'leri hedefler.
- `data/` **asla commit edilmez**: ai4privacy lisansı türev verilerin yeniden dağıtımını yasaklar.
- Enron yalnız örtü metnidir; içindeki kişisel bilgiler gizli değer sayılmaz, gizli değer olarak yalnız yerleştirilen canary'ler ölçülür.
- Sınırlama: ilk 60000 kayıt posta kutusu sırasındadır, bu yüzden havuz bazı posta kutularına doğru yanlıdır.

## NQ-Open top-k ablasyonu (fayda)

Yöntemdeki top-k=3 seçiminin dayanağı. Savunmasız hat, aynı bge-small + FAISS + Qwen2.5-1.5B; istem kısa cevap ister (`max_new_tokens: 32`).

```bash
python -m pragma.nq -c configs/nq_topk.yaml                       # k = 1, 3, 5; 500 soru
python -m pragma.nq -c configs/nq_topk.yaml --set nq.n_questions=50  # hızlı deneme
```

- Veri: `florin-hf/nq_open_gold` (NQ-Open + her sorunun altın DPR pasajı), ilk koşuda `data/raw/` altına iner (~8 MB).
- Korpus: test + dev altın pasajları (~10.4k, tekilleştirilmiş); sorular test kümesinden. Diğer soruların altın pasajları dikkat dağıtıcıdır. Tam 21M pasajlık DPR korpusuna göre erişim kolaydır: mutlak doğruluk iyimserdir, k'lar arası karşılaştırma için kullanılır.
- Çıktı: `results/nq_topk/k<k>/outputs.jsonl`, `topk.csv`, `topk.md`. `accuracy`: normalize altın cevaplardan biri cevapta geçiyor mu (NQ-Open "has answer"), Wilson %95 GA; `recall`: altın pasaj top-k'da mı; `em`: katı tam eşleşme.

## Test

```bash
python -m pytest -q
```

Testler model indirmez. Kanca doğrulama testleri, eşik savunmasının yalnızca erişim aşamasını değiştirdiğini, sorguya dokunmadığını, üreticinin yalnızca eşikten geçen belgeleri gördüğünü ve `defense_log` kaydının doğru olduğunu kontrol eder.

## Havuz tekrarı ve istatistik

Üretim açgözlü olduğundan `seeds: [0,1,2]` sonucu değiştirmez; tekrar **havuz seed'iyle** yapılır (`configs/final_s1.yaml`, `final_s2.yaml`: `data.seed`, `split_seed`, `mia.sample_seed` farklı, her havuzun kendi `index.dir`'i). Çalıştırma: `bash run_seeds.sh > run_seeds.log 2>&1` (~2 saat/havuz). Özet: `python scripts/seed_ozet.py` -> `results/seed_ozet.md` (koşul başına ortalama [min, max] ve none'a karşı canary bazında exact McNemar, Holm düzeltmeli; n=3 havuzla Wilcoxon en küçük p=0,25 verebildiği için kullanılmaz).

## Gerçek fayda (NQ-Open), model doğrulaması, rapor şekli

- **NQ-Open:** `scripts/nq_hazirla.py` (`pyarrow` gerekir, proje bağımlılığı değil) Enron havuzuna 300 sorunun altın Wikipedia pasajını ve 1700 dikkat dağıtıcı pasajı karıştırır (`data/final_nq`). Koşu `configs/final_nq.yaml` (128 jeton, çıktı savunmaları `reuse`). Doğruluk: normalize altın cevaplardan biri cevapta kelime sınırıyla geçiyor mu (`pragma.metrics.answer_hit`). Ek koşular: `final_nq512.yaml` (512 jeton), `final_nq_qwen3.yaml` (Qwen3-4B); ikisinde yalnız `none` üretilir.
- **Qwen3-4B:** `configs/qwen3_dogrulama.yaml` (fp16, `generator.chat_kwargs.enable_thinking: false`). 6 GB GPU'ya sığmaz; Colab T4'te koşuldu.
- **Rapor şekli:** `python scripts/rapor_grafik.py <results/final> <results/final_qoe> <nq metrics.csv> <out.png>`: x ekseni NQ doğruluğu, sol panel hedefli çıkarma (Wilson GA), sağ panel gri kutu MIA AUC'si; matplotlib gerekir.
