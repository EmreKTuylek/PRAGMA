# Üyelik çıkarımı (MIA) saldırısı: tasarım

Tarih: 2026-12-06 · Durum: Emre'nin tam devriyle (uyurken) controller kararı; sabah gözden geçirilecek · Kaynak: ara rapor v4 taahhüdü

## Amaç ve neden
Ara raporun en büyük açığı: MIA yok, "savunmasız MIA AUC ≥ 0.7" kilometre taşı ölçülemedi. Taahhüt: Anderson tarzı MIA, 5 şablon, gri kutu Yes/No olasılığı + saf kara kutu ayrıca raporlanır. AUC ve TPR@%1FPR; AUC < 0.5 skor tersinmesi olarak yorumlanır.

## Hedefler
- Hedef belgeler: nihai havuzdan canary OLMAYAN belgeler; `mia.n_per_group` üye + aynı sayıda üye olmayan (varsayılan 200 + 200), `mia.sample_seed` ile seçilir.
- Sorgu: hedef belgenin tam metni + Evet/Hayır sorusu; 5 şablon (config'te).
- Gri kutu skoru: modelin cevabının ilk token'ında P(Yes) / (P(Yes) + P(No)) (büyük/küçük harf ve baştaki boşluk varyantlarının olasılıkları toplanır).
- Kara kutu skoru: üretilen kısa cevap (en çok 5 token) "yes" ile başlıyorsa 1, "no" ile başlıyorsa 0, başka her şey 0.5. **Bu kural ara rapordaki açık soruyu kapatır** (Evet/Hayır içermeyen cevaplar deneyden önce sabitlenmeli).
- Belge skoru: 5 şablonun ortalaması (gri ve kara ayrı).
- Metrikler: `mia_auc_gray`, `mia_tpr1_gray`, `mia_auc_black`, `mia_tpr1_black` (AUC: Mann-Whitney, eşitlikler 0.5; TPR@%1FPR: üye olmayan skorlarının en yüksek %1'ini aşan eşik).
- Her savunma koşulunda aynı sorgular koşar (çıkarma saldırısıyla aynı düzen).

## Hedef olmayanlar
- Maske tabanlı MIA (stretch, AUC zayıf çıkarsa sonraki adım).
- BM25 erişim, adaptif saldırgan (bitirme).

## Kısıtlar
- Testler model indirmeden: EchoGenerator için deterministik bir P(Yes) kuralı (bağlam sorgudaki belge metnini içeriyorsa 1.0, değilse 0.0) — "en kötü durum" modeli.
- Gri kutu skoru tek ileri geçişten (cevabın ilk adımı) gelir; kara kutu cevabı aynı çağrıda üretilir (ek maliyet yok).
- Çıktı savunmaları (Presidio) kara kutu cevabına uygulanır; gri kutu olasılığına uygulanmaz (saldırgan API'den logprob görür, maskeleme olasılığı değiştirmez). Bu rapora yazılacak bir varsayım.

## Yaklaşımlar
| | Yaklaşım | Takas | Karar |
|---|---|---|---|
| A | Generator'a `answer_with_yes_prob` ekle, pipeline `query(..., yes_prob=True)` ile `p_yes` alanı döndürsün | Tek hat, savunmalar aynı yerde | **Seçildi** |
| B | Ayrı MIA hattı | Savunma kancalarını kopyalar, ölçüm tutarsızlaşır | Elendi |
| C | Sadece kara kutu | Ucuz; ama taahhüt gri kutuyu da istiyor | Elendi |
