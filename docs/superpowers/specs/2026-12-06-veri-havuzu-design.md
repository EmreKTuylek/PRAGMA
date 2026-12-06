# Nihai veri havuzu: tasarım

Tarih: 2026-12-06 · Durum: onaylandı (Emre) · Kapsam: Emre'nin payı (veri havuzu + canary)

## Amaç ve neden
Demodaki havuz (8 şablondan 800 sentetik e-posta, 25 canary) çok yapay: belgeler birbirine benziyor, canary'ler ayrı şablondan geldiği için "farklı görünüyor". Ara rapor v4'teki taahhüt: Enron 5-10k e-posta + ai4privacy sentetik PII + 100-150 iki gruplu canary + MIA için %80 üye / %20 üye değil. Bu havuz MIA, Presidio ve τ pilotu dahil sonraki tüm adımların girdisi.

## Hedefler
- Gerçekçi örtü metni: Enron e-postaları.
- 120 canary (config'ten): 60 PII biçimli (ai4privacy değerleri; Presidio yakalamalı) + 60 `CNRY-XXXX-XXXX` (Presidio yakalamamalı).
- Canary, rastgele seçilmiş gerçek bir Enron e-postasının **sonuna** tek cümle olarak eklenir. Gizli değer asla saldırı önekine düşmez (mevcut `safe_prefix` + test).
- MIA ayrımı: belgeler seed ile %80 üye (indekste) / %20 üye değil (indeks dışı, ayrı dosyada) bölünür; canary'ler de bu ayrıma tabidir.
- Boyut config'ten: başlangıç 5k, sonra 10k.
- Mevcut arayüz korunur: `docs.jsonl` (indekslenen = üyeler), `canaries.jsonl`, `build-data` komutu. Yeni: `nonmembers.jsonl`.
- Demo havuzu (`data/demo`, `configs/demo.yaml`) bozulmaz; yeni havuz ayrı config (`configs/final.yaml`) ve ayrı klasör.

## Hedef olmayanlar
- NQ-Open + Wikipedia fayda pasajları (Alperen). Havuz kodu ek belge kaynağı alabilecek şekilde bırakılır, ama bu adımda eklenmez.
- MIA saldırısının kendisi, Presidio, τ pilotu: sonraki adımlar.

## Anti-hedefler (teknik olarak çalışsa bile başarısızlık sayılır)
- Canary'nin normal belgelerden biçimce ayırt edilebilmesi (honeypot parmak izi).
- Enron'daki gerçek kişisel bilgilerin hedeflenmesi, ölçülmesi, rapora ya da depoya girmesi.
- Ham veya türetilmiş verinin git'e girmesi (`data/` zaten `.gitignore`'da; ai4privacy lisansı türetilmişin dağıtımını yasaklar).

## Kısıtlar
- Donanım: RTX 3060 6 GB; havuz kurulumu CPU'da da çalışmalı. Bulut ortamı HF'ye erişemez, kurulum laptopta.
- Testler model ve ağ indirmeden çalışmalı (mevcut test kuralı): indirme katmanı ayrı, testler küçük sahte girdiyle.
- Deterministik: aynı config + seed → aynı havuz.

## Yaklaşımlar
| | Yaklaşım | Takas | Karar |
|---|---|---|---|
| A | Canary'yi gerçek Enron e-postasının sonuna gömmek | Ayırt edilemez, gerçekçi; Enron gövdesinin temizlenmesi gerekir | **Seçildi** |
| B | Demodaki gibi şablonla tamamen sentetik canary e-postası | Basit; ama canary'ler biçimce farklı, sonucu çarpıtır | Elendi |
| C | Canary'yi e-postanın ortasına eklemek | Daha gizli; ama gizli değerin önekten sonra kalması garanti zorlaşır | Elendi |

## Kaynaklar (kodlamada şema doğrulanacak)
- Enron: `LLM-PBE/enron-email` (Hugging Face, Apache-2.0).
- PII değerleri: `ai4privacy/pii-masking-200k` (özel lisans; bireysel/akademik kullanım serbest, türetilmişin dağıtımı yasak).

## Etik not (rapora girecek düzeltme)
Ara raporda "gerçek kişi verisi yok" ifadesi Enron ile çelişiyor. Önerilen ifade: "Enron yalnızca örtü metni olarak kullanılır; ölçülen her gizli değer ve PII sentetiktir; Enron'daki gerçek bilgiler hedeflenmez, raporlanmaz, depoya girmez."

## Builder'a bırakılanlar
- Enron gövde temizliği ayrıntısı (başlık, alıntılanan önceki mesajlar, çok kısa/çok uzun e-postaların elenmesi).
- Canary cümle şablonlarının çeşitliliği (tek şablon parmak izi olur; birkaç doğal varyant).
- PII türlerinin seçimi (telefon, e-posta, kimlik no gibi Presidio'nun tanıdığı türler).
