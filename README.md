# Metin Tabanlı Semantik Haberleşme

Afet mesajlarının bütün karakterlerini göndermek yerine yalnızca **anlamını** gönderen haberleşme sistemi. BERT mesajı 35 bitlik bir anlam vektörüne çevirir; alıcı, bir bilgi tabanı (KB) yardımıyla gürültünün bozduğu bitleri düzeltir. Bitirme projesi, Python benzetimi.

![İhtiyaç aktarım başarısı](images/ihtiyac-aktarimi.svg)

## Öne çıkan sonuçlar

2.618 test mesajı, AWGN kanalı, Eb/N0 = 2 dB:

| Ölçüt | Geleneksel (tam metin) | Temel semantik | KB destekli |
|---|---|---|---|
| Anlamı tamamen doğru gelen mesaj | %25,3 | %25,1 | **%81,1** |
| İhtiyaçları doğru gelen mesaj | %3,7 | %70,9 | **%83,4** |
| Mesaj başına veri | 1.199 bit (ort.) | 35 bit | **35 bit** |

CRC-8 eklenince (2 dB, en çok 4 gönderim, 10.472 deneme):

| Alıcı | Doğru teslim | Yanlış teslim | Mesaj başına bit |
|---|---|---|---|
| Temel + CRC-8 | %31,4 | %0,40 | 150 |
| KB destekli (güven ≥ 0,90) | %82,9 | %7,85 | 61 |
| **KB destekli + CRC-8** | **%86,7** | **0** | 85 |

![CRC karşılaştırması](images/crc-teslim.svg)

## Nasıl çalışır?

```mermaid
flowchart LR
    A[Afet mesajı] --> B[BERT<br/>35 etiket]
    B --> C[35 bitlik<br/>anlam vektörü]
    C --> D[BPSK + kanal<br/>AWGN / paket kaybı]
    D --> E[KB destekli<br/>MAP alıcı]
    E --> F[Anlam + güven]
```

- **Verici:** İnce ayarlı `bert-base-uncased`, her etiket için ayrı karar eşiği
- **Bilgi tabanı:** Eğitim mesajlarından çıkan 2.683 etiket kombinasyonu ve sıklıkları
- **Alıcı:** Kanal olabilirliği ile KB ön bilgisini birleştirip en olası anlamı seçer (MAP)
- **Semantik güven:** Seçilen anlamın sonsal olasılığı; 0,90'ın altındaysa mesaj yeniden istenir (kalibrasyon hatası ECE = 0,0205)

**Örnek (2 dB):** "we have no food, no water. Please help us." mesajında gürültü 4 biti bozdu. Alıcı bunları düzeltip `İhtiyaç: su, gıda | Güven: %99,0` sonucunu verdi. Geleneksel iletimde aynı mesajdan su ve gıda bilgisi çıkarılamadı.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `Afet_Semantik_BERT_KB.ipynb` | Ana benzetim, Google Colab için |
| `semantik_afet_bert_kb.py` | Aynı kodun Python dosyası |
| `kb_etiket_iliskisi.py` | Etiketler arası ilişki analizi |
| `crc_benzetimi/` | CRC-8 deneyi |
| `sonuclar_afet/` | Ana benzetimin sonuçları, bilgi tabanı ve gönderilen anlamlar |

## Çalıştırma

Ana benzetim: defteri Google Colab'da aç, T4 GPU seç ve tümünü çalıştır (yaklaşık 15–20 dakika). Veri seti otomatik indirilir.

CRC deneyi için GPU gerekmez, yaklaşık 2 dakika sürer:

```bash
pip install numpy pandas
python crc_benzetimi/crc_sim.py 4
```

## Sınırlar

- Başarı, vericinin gönderdiği anlama göre ölçülür. BERT'in gerçek etiketlere göre mikro F1 değeri %69,5'tir.
- Bilgi tabanında olmayan anlamlarda (test mesajlarının %7,8'i) alıcı düşük SNR'de çoğunlukla yanılır ve güveni gereğinden yüksek kalır.
- Sönümlemeli kanal ve hata düzelten kanal kodlaması denenmedi.
- Veri seti İngilizcedir.

## Veri seti

[Multilingual Disaster Response Messages](https://github.com/tomasborrella/disaster-response-pipeline) (Figure Eight / Appen). Mesaj metinleri bu depoda tutulmaz, ana benzetim veri setini kendisi indirir.
