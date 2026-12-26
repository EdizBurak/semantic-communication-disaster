# -*- coding: utf-8 -*-
"""
Bitirme Projesi: Afet Mesajlarında Semantik Haberleşme ve Gürültü Dayanıklılığı
BERT + Bilgi Tabanı (Knowledge Base, KB) + Semantik Güven (Semantic Confidence)

Sistem:
  VERİCİ  : Afet mesajı -> ince ayarlı BERT (çok etiketli) -> 35 ihtiyaç/olay etiketi
            (su, gıda, barınak, tıbbi yardım, arama-kurtarma, deprem, sel ...)
            Semantik paket = 35 bitlik etiket vektörü (her bit bir anlam birimi)
  KB      : Vericinin eğitim mesajlarında gönderdiği etiket kombinasyonları ve sıklıkları.
            Verici ve alıcı aynı KB'yi paylaşır; alıcı bunu "olası anlamlar" ön bilgisi olarak kullanır.
  KANAL   : BPSK + AWGN  ve  paket kayıplı kanal
  ALICI   : (1) KB'siz: sert karar ile bitleri doğrudan etiketlere çevirir.
            (2) KB destekli: kanal olabilirliği + KB ön bilgisiyle en olası etiket kombinasyonunu seçer (MAP),
                seçilen anlam için 0-1 arası semantik güven üretir ve okunabilir çıktı verir:
                "İhtiyaç: su, barınak | Olay: deprem | Güven: %97"
  KIYAS   : Geleneksel iletim = mesajın tamamının UTF-8 bitleri; alıcı, gelen bozuk metni aynı BERT
            modeliyle sınıflandırır. Tüm kollar aynı bit enerjisinde (Eb/N0) karşılaştırılır.

Veri seti: Multilingual Disaster Response Messages (Appen / Figure Eight): 2010 Haiti ve Şili depremleri,
           2010 Pakistan selleri, 2012 Sandy Kasırgası mesajları ve haberler; İngilizce çeviriler.
Çalıştırma: Google Colab (GPU) önerilir.
"""

import os
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

# =============================================================================
# 0. AYARLAR
# =============================================================================
VERI_KOK = "https://raw.githubusercontent.com/tomasborrella/disaster-response-pipeline/master/data"
MESAJ_URL = VERI_KOK + "/disaster_messages.csv"
KATEGORI_URL = VERI_KOK + "/disaster_categories.csv"
MODEL_ADI = "bert-base-uncased"

SEED = 42
ORANLAR = (0.80, 0.10, 0.10)   # eğitim / doğrulama / test
MAX_LEN = 128
EPOCH = 3
BATCH = 32
OGRENME_ORANI = 3e-5

POS_AGIRLIK_UST = 10.0     # nadir etiketlerin eğitimdeki ağırlığının üst sınırı

SNR_DEGERLERI = np.arange(-4.0, 11.0, 2.0)     # Eb/N0 (dB)
KAYIP_ORANLARI = np.linspace(0.0, 0.40, 9)     # paket kayıp oranları
PAKET_BOYUTU = 16
PAKET_GUVENILIRLIK = 100.0 # sağlam paket bitleri hatasızdır: yüksek olabilirlik ağırlığı (kayıp paket bitleri 0 alır)
TEKRAR = 2                 # her kanal noktası için Monte Carlo tekrar sayısı
GUVEN_ESIGI = 0.90
DEMO_SNR = 2.0             # okunabilir alıcı çıktısı örneklerinin gösterileceği Eb/N0 (dB)
DEMO_SAYISI = 8
IZ_METNI = "we have no food, no water"   # adım adım izlenecek örnek cümle (test setinde bu metni içeren mesaj)
MODEL_KAYIT = "egitilmis_model"         # eğitilen model buraya kaydedilir; klasör varsa yeniden eğitilmez

CIKTI_KLASORU = "sonuclar_afet"

ETIKET_TR = {
    "related": "afetle ilgili", "request": "talep", "offer": "yardım teklifi", "aid_related": "yardımla ilgili",
    "medical_help": "tıbbi yardım", "medical_products": "tıbbi malzeme", "search_and_rescue": "arama-kurtarma",
    "security": "güvenlik", "military": "askeri", "water": "su", "food": "gıda", "shelter": "barınak",
    "clothing": "giysi", "money": "para", "missing_people": "kayıp kişi", "refugees": "mülteci",
    "death": "ölüm", "other_aid": "diğer yardım", "infrastructure_related": "altyapı", "transport": "ulaşım",
    "buildings": "bina", "electricity": "elektrik", "tools": "alet", "hospitals": "hastane", "shops": "dükkan",
    "aid_centers": "yardım merkezi", "other_infrastructure": "diğer altyapı", "weather_related": "hava olayı",
    "floods": "sel", "storm": "fırtına", "fire": "yangın", "earthquake": "deprem", "cold": "soğuk",
    "other_weather": "diğer hava olayı", "direct_report": "doğrudan bildirim",
}
IHTIYACLAR = ["water", "food", "shelter", "clothing", "medical_help", "medical_products",
              "search_and_rescue", "money", "missing_people"]
OLAYLAR = ["earthquake", "floods", "storm", "fire", "cold"]


def tohumla(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cihaz():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1. VERİ SETİ
# =============================================================================
def veri_yukle():
    mesaj = pd.read_csv(MESAJ_URL).drop_duplicates("id")
    kategori = pd.read_csv(KATEGORI_URL).drop_duplicates("id")
    df = mesaj.merge(kategori, on="id")
    parca = df["categories"].str.split(";", expand=True)
    adlar = [x.rsplit("-", 1)[0] for x in parca.iloc[0]]
    etiket = parca.apply(lambda s: s.str.rsplit("-", n=1).str[1].astype(int))
    etiket.columns = adlar
    etiket = etiket.clip(0, 1)                                  # related=2 ("belki") -> 1
    etiket = etiket.loc[:, etiket.sum() > 0]                    # hiç kullanılmayan etiket (child_alone) çıkar
    df = pd.concat([df[["id", "message", "genre"]].reset_index(drop=True), etiket.reset_index(drop=True)], axis=1)
    df["message"] = df["message"].astype(str).str.strip()
    etiketler = list(etiket.columns)
    sira = np.random.default_rng(SEED).permutation(len(df))
    n1, n2 = int(ORANLAR[0] * len(df)), int((ORANLAR[0] + ORANLAR[1]) * len(df))
    egitim, dogrulama, test = (df.iloc[sira[:n1]].reset_index(drop=True), df.iloc[sira[n1:n2]].reset_index(drop=True),
                               df.iloc[sira[n2:]].reset_index(drop=True))
    print(f"[Veri] {len(df)} mesaj | {len(etiketler)} etiket | eğitim {len(egitim)} | doğrulama {len(dogrulama)} | test {len(test)}")
    return egitim, dogrulama, test, etiketler


# =============================================================================
# 2. BERT: ÇOK ETİKETLİ ANLAM ÇIKARICI
# =============================================================================
def model_ve_tokenizer_yukle(n_etiket: int):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ADI, num_labels=n_etiket, problem_type="multi_label_classification")
    return model, tokenizer


def kodla(tokenizer, metinler):
    return tokenizer([m if m.strip() else "[UNK]" for m in metinler], truncation=True,
                     max_length=MAX_LEN, padding="max_length", return_tensors="pt")


def modeli_egit(model, enc, Y: np.ndarray):
    from transformers import get_linear_schedule_with_warmup
    dev = cihaz()
    model.to(dev).train()
    ids, mask = enc["input_ids"], enc["attention_mask"]
    y = torch.tensor(Y, dtype=torch.float32)
    n = len(y)
    adim = EPOCH * math.ceil(n / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=OGRENME_ORANI, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * adim), adim)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Nadir etiketlere daha fazla ağırlık: pos_weight = sqrt(negatif / pozitif), 1 ile POS_AGIRLIK_UST arasında
    pozitif = Y.sum(0).clip(min=1)
    pos_w = np.clip(np.sqrt((len(Y) - pozitif) / pozitif), 1.0, POS_AGIRLIK_UST)
    kayip_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, dtype=torch.float32, device=dev))
    g = torch.Generator().manual_seed(SEED)
    for ep in range(EPOCH):
        sira = torch.randperm(n, generator=g)
        toplam, t0 = 0.0, time.time()
        for i in range(0, n, BATCH):
            b = sira[i:i + BATCH]
            uz = int(mask[b].sum(1).max())                # dolgu yalnızca batch'teki en uzun mesaja kadar (hız; sonuç aynı)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logits = model(input_ids=ids[b, :uz].to(dev), attention_mask=mask[b, :uz].to(dev)).logits
            kayip = kayip_fn(logits.float(), y[b].to(dev))
            opt.zero_grad()
            scaler.scale(kayip).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            toplam += kayip.item() * len(b)
        print(f"[Eğitim] Epoch {ep + 1}/{EPOCH} | kayıp {toplam / n:.4f} | {time.time() - t0:.0f} sn")
    model.eval()
    return model


@torch.no_grad()
def olasiliklar(model, tokenizer, metinler, batch: int = 256):
    """Her mesaj için her etiketin olasılığı (sigmoid). Alıcıya ulaşan bozuk metinler için de kullanılır.
    Hız için mesajlar uzunluğa göre sıralanıp gruplanır; sonuçlar orijinal sıraya geri konur."""
    dev = cihaz()
    model.to(dev).eval()
    amp = dev.type == "cuda"
    metinler = [m if m.strip() else "[UNK]" for m in metinler]
    sira = np.argsort([len(m) for m in metinler], kind="stable")
    sonuc = np.zeros((len(metinler), model.config.num_labels), dtype=np.float32)
    for i in range(0, len(metinler), batch):
        idx = sira[i:i + batch]
        enc = tokenizer([metinler[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            logits = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits
        sonuc[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return sonuc


def esik_sec(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Her etiket için doğrulama setinde o etiketin F1'ini en yüksek yapan karar eşiği.
    Doğrulamada hiç pozitif örneği olmayan etiket için 0.5 kullanılır."""
    adaylar = np.round(np.arange(0.05, 0.951, 0.05), 2)
    esikler = np.full(P.shape[1], 0.5)
    for j in range(P.shape[1]):
        if Y[:, j].sum() == 0:
            continue
        skor = [f1_score(Y[:, j], (P[:, j] >= t).astype(int), zero_division=0) for t in adaylar]
        esikler[j] = adaylar[int(np.argmax(skor))]
    return esikler


# =============================================================================
# 3. BİLGİ TABANI (KNOWLEDGE BASE)
# =============================================================================
def kb_olustur(gonderilen_egitim: np.ndarray, gonderilen_dogrulama: np.ndarray):
    """KB = vericinin eğitim mesajlarında gönderdiği etiket kombinasyonları ve sıklıkları.
    KB dışı anlamlar: bazı mesajların anlamı KB'de olmayabilir. Bunların oranı r doğrulama setinden öğrenilir ve
    KB dışındaki bir anlamın ön olasılığı, her etiketin görülme olasılığına göre modellenir:
        KB içi : P(v) = (1 - r) * sayı(v) / N
        KB dışı: P(v) = r * prod_j p_j^v_j (1 - p_j)^(1 - v_j)"""
    kod, sayi = np.unique(gonderilen_egitim.astype(np.int8), axis=0, return_counts=True)
    kb_ici = (gonderilen_dogrulama[:, None, :] == kod[None]).all(-1).any(1)
    r = float(np.clip(1.0 - kb_ici.mean(), 1e-3, 0.5))
    p = np.clip(gonderilen_egitim.mean(0), 1e-3, 1 - 1e-3)
    kb = {"kod": kod, "sayi": sayi, "r": r,
          "log_kb": np.log((1 - r) * sayi / len(gonderilen_egitim)),
          "log_r": math.log(r), "log_p": np.log(p), "log_q": np.log(1 - p)}
    print(f"[KB] {len(kod)} farklı anlam (etiket kombinasyonu) | en sık 10'u mesajların "
          f"%{np.sort(sayi)[::-1][:10].sum() / len(gonderilen_egitim) * 100:.1f}'ini kapsıyor | "
          f"doğrulamada KB dışı anlam oranı r = %{r * 100:.1f}")
    return kb


# =============================================================================
# 4. FİZİKSEL KATMAN VE KANALLAR
# =============================================================================
def metin_to_bit(metin: str) -> np.ndarray:
    return np.unpackbits(np.frombuffer(metin.encode("utf-8"), dtype=np.uint8)).astype(np.int8)


def bit_to_metin(bitler: np.ndarray) -> str:
    n = len(bitler) - len(bitler) % 8
    return np.packbits(bitler[:n].astype(np.uint8)).tobytes().decode("utf-8", errors="ignore")


def bpsk(bitler):
    return 1.0 - 2.0 * bitler          # 0 -> +1, 1 -> -1  (Eb = 1)


def awgn(semboller, ebn0_db: float):
    sigma2 = 1.0 / (2.0 * 10 ** (ebn0_db / 10.0))
    return semboller + np.random.normal(0.0, math.sqrt(sigma2), size=semboller.shape), sigma2


def paket_kaybi(bitler, oran: float, maske_dondur: bool = False):
    """Her paket 'oran' olasılıkla kaybolur; yerine rastgele bitler gelir.
    maske_dondur=True: hangi bitlerin kayıp pakete ait olduğunu da döndürür (sıra numarası / CRC ile bilinir)."""
    bozuk = bitler.copy()
    kayip = np.zeros(len(bitler), dtype=bool)
    if oran > 0:
        for bas in range(0, len(bozuk), PAKET_BOYUTU):
            if np.random.rand() < oran:
                son = min(bas + PAKET_BOYUTU, len(bozuk))
                bozuk[bas:son] = np.random.randint(0, 2, size=son - bas)
                kayip[bas:son] = True
    return (bozuk, kayip) if maske_dondur else bozuk


# =============================================================================
# 5. SEMANTİK ÇÖZÜCÜLER VE ALICI ÇIKTISI
# =============================================================================
def _logsumexp(a, eksen):
    m = a.max(eksen, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(eksen, keepdims=True))).squeeze(eksen)


def coz_kb_destekli(Y: np.ndarray, olcek: float, kb, parca: int = 256):
    """KB destekli MAP çözme (alıcı).
    Kanal olabilirliği: log p(y | v) = olcek * <y, bpsk(v)> + sabit   (AWGN için olcek = 1/sigma^2)
    Ön bilgi (KB)    : KB içi ve KB dışı anlamlar için kb_olustur'daki karışım modeli.
    Karar            : KB'deki anlamlar ile KB dışı modelde en olası vektör (bit bazında MAP) arasından
                       sonsal olasılığı en yüksek olan.
    Semantik güven   : seçilen anlamın sonsal olasılığı. Paydaya KB'deki tüm anlamlar ve KB dışındaki TÜM
                       2^L kombinasyon girer; ikincisi kapalı biçimde hesaplanır:
                       sum_v prod_j p(v_j) exp(olcek y_j x_j) = prod_j [(1-p_j) e^(olcek y_j) + p_j e^(-olcek y_j)]."""
    kod = kb["kod"]
    x = (1.0 - 2.0 * kod).astype(np.float64)                     # (K, L) BPSK kod sözcükleri
    M, L = Y.shape
    kod_disi_onsel = kb["log_r"] + kod @ kb["log_p"] + (1 - kod) @ kb["log_q"]   # KB vektörlerinin KB dışı modeldeki payı
    secilen = np.zeros((M, L), dtype=np.int8)
    guven = np.zeros(M)
    for bas in range(0, M, parca):
        y = Y[bas:bas + parca].astype(np.float64)
        m = len(y)
        lik = olcek * (y @ x.T)                                    # (m, K)
        s_kod = np.logaddexp(kb["log_kb"] + lik, kod_disi_onsel + lik)
        v = ((-2.0 * olcek * y) + kb["log_p"] - kb["log_q"] > 0).astype(np.int8)  # KB dışı modelde bit bazında MAP
        s_v = kb["log_r"] + v @ kb["log_p"] + (1 - v) @ kb["log_q"] + olcek * (y * (1 - 2 * v)).sum(1)
        s_v = np.where((v[:, None, :] == kod[None]).all(-1).any(1), -np.inf, s_v)  # KB'deyse zaten KB adayı
        log_payda = np.logaddexp(_logsumexp(kb["log_kb"] + lik, 1),
                                 kb["log_r"] + np.logaddexp(kb["log_q"] + olcek * y, kb["log_p"] - olcek * y).sum(1))
        en_iyi = s_kod.argmax(1)
        s_en_iyi = s_kod[np.arange(m), en_iyi]
        kb_secildi = s_en_iyi >= s_v
        secilen[bas:bas + m] = np.where(kb_secildi[:, None], kod[en_iyi], v)
        guven[bas:bas + m] = np.exp(np.minimum(np.where(kb_secildi, s_en_iyi, s_v) - log_payda, 0.0))
    return secilen, guven


def aday_analizi(y: np.ndarray, olcek: float, kb, en_fazla: int = 5):
    """Tek bir alınan vektör için KB destekli alıcının karar adımlarını ayrıntılı döndürür (coz_kb_destekli ile aynı
    matematik). Her aday için: log ön olasılık, log olabilirlik (sabit hariç: olcek * <y, x>), toplam skor ve sonsal olasılık."""
    kod = kb["kod"]
    y = y.astype(np.float64)
    x = (1.0 - 2.0 * kod).astype(np.float64)
    lik = olcek * (x @ y)
    kod_disi_onsel = kb["log_r"] + kod @ kb["log_p"] + (1 - kod) @ kb["log_q"]
    onsel_kb = np.logaddexp(kb["log_kb"], kod_disi_onsel)
    skor = onsel_kb + lik
    v = ((-2.0 * olcek * y) + kb["log_p"] - kb["log_q"] > 0).astype(np.int8)
    v_kb_ici = bool((v[None, :] == kod).all(1).any())
    onsel_v = kb["log_r"] + float(v @ kb["log_p"] + (1 - v) @ kb["log_q"])
    lik_v = olcek * float(y @ (1.0 - 2.0 * v))
    kb_disi_log = kb["log_r"] + float(np.logaddexp(kb["log_q"] + olcek * y, kb["log_p"] - olcek * y).sum())
    log_payda = float(np.logaddexp(_logsumexp(kb["log_kb"] + lik, 0), kb_disi_log))
    sert = (y < 0).astype(np.int8)
    adaylar = []
    for k in np.argsort(-skor)[:en_fazla]:
        adaylar.append({"vektor": kod[k].tolist(), "kb_ici": True, "kb_sayisi": int(kb["sayi"][k]),
                        "log_onsel": float(onsel_kb[k]), "log_olabilirlik": float(lik[k]), "log_skor": float(skor[k]),
                        "sonsal": float(np.exp(min(skor[k] - log_payda, 0.0))),
                        "alinan_sert_bitlere_uzaklik": int((kod[k] != sert).sum())})
    if not v_kb_ici:
        adaylar.append({"vektor": v.tolist(), "kb_ici": False, "kb_sayisi": 0, "log_onsel": onsel_v,
                        "log_olabilirlik": lik_v, "log_skor": onsel_v + lik_v,
                        "sonsal": float(np.exp(min(onsel_v + lik_v - log_payda, 0.0))),
                        "alinan_sert_bitlere_uzaklik": int((v != sert).sum())})
    adaylar.sort(key=lambda a: -a["log_skor"])
    return {"adaylar": adaylar, "log_payda": log_payda,
            "kb_disi_model_payi": float(np.exp(min(kb_disi_log - log_payda, 0.0)))}


def alici_ciktisi(vektor, etiketler, guven=None) -> str:
    aktif = [e for e, v in zip(etiketler, vektor) if v]
    ihtiyac = [ETIKET_TR[e] for e in IHTIYACLAR if e in aktif]
    olay = [ETIKET_TR[e] for e in OLAYLAR if e in aktif]
    diger = [ETIKET_TR[e] for e in aktif if e not in IHTIYACLAR + OLAYLAR]
    s = f"İhtiyaç: {', '.join(ihtiyac) or '-'} | Olay: {', '.join(olay) or '-'} | Diğer: {', '.join(diger) or '-'}"
    return s + (f" | Güven: %{guven * 100:.1f}" if guven is not None else "")


def f1(Y, P, sutunlar=None):
    if sutunlar is not None:
        Y, P = Y[:, sutunlar], P[:, sutunlar]
    return f1_score(Y, P, average="micro", zero_division=0)


# =============================================================================
# 6. ANA AKIŞ
# =============================================================================
def calistir():
    tohumla()
    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    print(f"[Cihaz] {cihaz()}" + ("" if torch.cuda.is_available() else
          "  (UYARI: GPU yok, eğitim çok uzun sürer. Colab'da Çalışma zamanı > GPU seçin.)"))

    # --- Veri ve model ---
    egitim, dogrulama, test, etiketler = veri_yukle()
    L = len(etiketler)
    ihtiyac_sutun = [etiketler.index(e) for e in IHTIYACLAR if e in etiketler]
    Y_e, Y_d, Y_t = (d[etiketler].to_numpy().astype(int) for d in (egitim, dogrulama, test))
    if os.path.isdir(MODEL_KAYIT):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        print(f"[Model] Kayıtlı model bulundu ({MODEL_KAYIT}); yeniden eğitilmiyor.")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_KAYIT)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_KAYIT)
    else:
        model, tokenizer = model_ve_tokenizer_yukle(L)
        model = modeli_egit(model, kodla(tokenizer, egitim["message"].tolist()), Y_e)
        model.save_pretrained(MODEL_KAYIT)
        tokenizer.save_pretrained(MODEL_KAYIT)
        print(f"[Model] Eğitilen model kaydedildi: {os.path.abspath(MODEL_KAYIT)}")
    P_d = olasiliklar(model, tokenizer, dogrulama["message"].tolist())
    esik = esik_sec(P_d, Y_d)
    P_t = olasiliklar(model, tokenizer, test["message"].tolist())
    tx = (P_t >= esik).astype(np.int8)                            # vericinin gönderdiği anlam
    model_f1, model_ihtiyac_f1 = f1(Y_t, tx), f1(Y_t, tx, ihtiyac_sutun)
    etiket_f1 = {e: round(f1_score(Y_t[:, i], tx[:, i], zero_division=0) * 100, 2) for i, e in enumerate(etiketler)}
    print(f"[Model] etiket eşikleri {esik.min():.2f}-{esik.max():.2f} | sıfır F1'li etiket "
          f"{sum(v == 0 for v in etiket_f1.values())} | test mikro-F1 %{model_f1 * 100:.2f} | ihtiyaç F1 %{model_ihtiyac_f1 * 100:.2f}")

    # --- KB: vericinin eğitim mesajlarında gönderdiği anlamlar ---
    tx_egitim = (olasiliklar(model, tokenizer, egitim["message"].tolist()) >= esik).astype(np.int8)
    kb = kb_olustur(tx_egitim, (P_d >= esik).astype(np.int8))
    tam_bitler = [metin_to_bit(m) for m in test["message"]]
    ort_tam_bit = float(np.mean([len(b) for b in tam_bitler]))
    print(f"[Paket] Geleneksel ort. {ort_tam_bit:.0f} bit | Semantik {L} bit (%{(1 - L / ort_tam_bit) * 100:.2f} tasarruf)")

    # İhtiyaç aktarım başarısı: vericinin en az bir ihtiyaç (su, gıda, barınak ...) gönderdiği mesajlarda,
    # alıcının ihtiyaçların tamamını eksiksiz ve fazlasız doğru anladığı mesajların oranı
    ihtiyacli = tx[:, ihtiyac_sutun].any(1)
    print(f"[İhtiyaç] Test mesajlarının {ihtiyacli.sum()} tanesinde (%{ihtiyacli.mean() * 100:.1f}) en az bir ihtiyaç gönderiliyor")

    def ihtiyac_aktarim(rx):
        return (rx[ihtiyacli][:, ihtiyac_sutun] == tx[ihtiyacli][:, ihtiyac_sutun]).all(1).mean()

    def gel_rx(alinan):
        return (olasiliklar(model, tokenizer, alinan) >= esik).astype(np.int8)

    def geleneksel(alinan):
        rx = gel_rx(alinan)
        return f1(Y_t, rx), f1(Y_t, rx, ihtiyac_sutun), (rx == tx).all(1).mean(), ihtiyac_aktarim(rx)

    # Adım adım izlenecek mesaj ve mesaj bazında güven kaydı
    kb_ici_test = (tx[:, None, :] == kb["kod"][None]).all(-1).any(1)
    iz_aday = [i for i in range(len(test)) if IZ_METNI.lower() in test["message"][i].lower()]
    iz_no = iz_aday[0] if iz_aday else int(np.flatnonzero(ihtiyacli)[0])
    iz, guven_detay = None, []

    def semantik(rx):
        return f1(Y_t, rx), f1(Y_t, rx, ihtiyac_sutun), (rx == tx).all(1).mean(), ihtiyac_aktarim(rx)

    # --- AWGN ---
    anahtar = ["gel_f1", "gel_ihtiyac", "gel_aktarim", "gel_ih_aktarim", "kbsiz_f1", "kbsiz_ihtiyac", "kbsiz_aktarim",
               "kbsiz_ih_aktarim", "kb_f1", "kb_ihtiyac", "kb_aktarim", "kb_ih_aktarim", "kb_guven", "kb_kabul",
               "kb_kabul_aktarim"]
    awgn_sonuc = {k: [] for k in anahtar}
    tum_guven, tum_dogru, demo = [], [], []
    print("\n[AWGN] Eb/N0 | ihtiyaç aktarımı: Geleneksel | KB'siz | KB destekli | Güven / gerçek aktarım")
    for snr in SNR_DEGERLERI:
        b = {k: [] for k in anahtar}
        for tekrar in range(TEKRAR):
            alinan, gel_hata = [], []
            for bit in tam_bitler:
                y, _ = awgn(bpsk(bit), snr)
                gel_hata.append(int(((y < 0).astype(np.int8) != bit).sum()))
                alinan.append(bit_to_metin((y < 0).astype(np.int8)))
            rx_gel = gel_rx(alinan)
            for k, v in zip(["gel_f1", "gel_ihtiyac", "gel_aktarim", "gel_ih_aktarim"],
                            (f1(Y_t, rx_gel), f1(Y_t, rx_gel, ihtiyac_sutun), (rx_gel == tx).all(1).mean(),
                             ihtiyac_aktarim(rx_gel))):
                b[k].append(v)
            Y, sigma2 = awgn(bpsk(tx.astype(np.float32)), snr)
            kbsiz = (Y < 0).astype(np.int8)
            for k, v in zip(["kbsiz_f1", "kbsiz_ihtiyac", "kbsiz_aktarim", "kbsiz_ih_aktarim"], semantik(kbsiz)):
                b[k].append(v)
            kbli, guven = coz_kb_destekli(Y, 1.0 / sigma2, kb)
            for k, v in zip(["kb_f1", "kb_ihtiyac", "kb_aktarim", "kb_ih_aktarim"], semantik(kbli)):
                b[k].append(v)
            dogru = (kbli == tx).all(1)
            kabul = guven >= GUVEN_ESIGI
            b["kb_guven"].append(guven.mean()); b["kb_kabul"].append(kabul.mean())
            b["kb_kabul_aktarim"].append(dogru[kabul].mean() if kabul.any() else np.nan)
            tum_guven.append(guven); tum_dogru.append(dogru)
            guven_detay.append(pd.DataFrame({"snr_db": snr, "tekrar": tekrar, "mesaj_no": np.arange(len(test)),
                                             "kb_ici": kb_ici_test, "ihtiyacli": ihtiyacli, "guven": guven,
                                             "kb_dogru": dogru, "kbsiz_dogru": (kbsiz == tx).all(1)}))
            if tekrar == 0 and abs(snr - DEMO_SNR) < 1e-9:
                i = iz_no
                analiz = aday_analizi(Y[i], 1.0 / sigma2, kb)
                for a in analiz["adaylar"]:
                    a["anlam"] = alici_ciktisi(np.array(a.pop("vektor")), etiketler)
                iz = {
                    "mesaj": test["message"][i], "snr_db": float(snr), "sigma2": float(sigma2), "olcek_1_bolu_sigma2": 1.0 / sigma2,
                    "kb_disi_oran_r": kb["r"], "kb_anlam_sayisi": int(len(kb["kod"])), "egitim_mesaj_sayisi": int(kb["sayi"].sum()),
                    "etiketler": [{"etiket": e, "tr": ETIKET_TR[e], "bert_olasilik": float(P_t[i, j]), "esik": float(esik[j]),
                                   "gonderilen_bit": int(tx[i, j]), "bpsk": float(1 - 2 * tx[i, j]), "alinan_y": float(Y[i, j]),
                                   "gurultu": float(Y[i, j] - (1 - 2 * tx[i, j])), "kbsiz_bit": int(kbsiz[i, j]),
                                   "kb_bit": int(kbli[i, j]), "gercek_etiket": int(Y_t[i, j]),
                                   "etiket_sikligi_p": float(np.exp(kb["log_p"][j]))} for j, e in enumerate(etiketler)],
                    "gonderilen": alici_ciktisi(tx[i], etiketler), "gercek": alici_ciktisi(Y_t[i], etiketler),
                    "gonderilen_kb_ici": bool(kb_ici_test[i]),
                    "kbsiz": {"anlam": alici_ciktisi(kbsiz[i], etiketler), "bozulan_bit": int((kbsiz[i] != tx[i]).sum()),
                              "dogru": bool((kbsiz[i] == tx[i]).all())},
                    "kb_destekli": {"anlam": alici_ciktisi(kbli[i], etiketler), "guven": float(guven[i]),
                                    "dogru": bool(dogru[i])},
                    "karar_adimlari": analiz,
                    "geleneksel": {"bit_sayisi": int(len(tam_bitler[i])), "hatali_bit": gel_hata[i],
                                   "alinan_metin": alinan[i], "anlam": alici_ciktisi(rx_gel[i], etiketler),
                                   "dogru": bool((rx_gel[i] == tx[i]).all())},
                }
            if tekrar == 0 and abs(snr - DEMO_SNR) < 1e-9:
                secim = [i for i in range(len(test)) if Y_t[i, ihtiyac_sutun].sum() >= 2][:DEMO_SAYISI]
                for i in secim:
                    demo.append({
                        "mesaj": test["message"][i],
                        "gercek_etiketler": alici_ciktisi(Y_t[i], etiketler),
                        "gonderilen": alici_ciktisi(tx[i], etiketler),
                        "geleneksel_alinan_metin": alinan[i][:200],
                        "alici_kbsiz": alici_ciktisi(kbsiz[i], etiketler),
                        "alici_kb_destekli": alici_ciktisi(kbli[i], etiketler, guven[i]),
                    })
        for k in anahtar:
            awgn_sonuc[k].append(float(np.nanmean(b[k])) * 100)
        print(f"  {snr:5.1f} dB | %{awgn_sonuc['gel_ih_aktarim'][-1]:5.1f} | %{awgn_sonuc['kbsiz_ih_aktarim'][-1]:5.1f} | "
              f"%{awgn_sonuc['kb_ih_aktarim'][-1]:5.1f} | güven {awgn_sonuc['kb_guven'][-1] / 100:.3f} / "
              f"aktarım %{awgn_sonuc['kb_aktarim'][-1]:5.1f}")

    tum_guven, tum_dogru = np.concatenate(tum_guven), np.concatenate(tum_dogru)
    kutular = np.linspace(0, 1, 11)
    kalibrasyon = []
    for a, u in zip(kutular[:-1], kutular[1:]):
        sec = (tum_guven >= a) & ((tum_guven < u) if u < 1 else (tum_guven <= u))
        if sec.any():
            kalibrasyon.append((a, u, int(sec.sum()), float(tum_guven[sec].mean()), float(tum_dogru[sec].mean())))
    ece = sum(n * abs(g - d) for _, _, n, g, d in kalibrasyon) / len(tum_guven)
    print(f"[Güven] Beklenen kalibrasyon hatası (ECE): {ece:.4f}")

    # --- Paket kaybı ---
    p_anahtar = ["gel_f1", "gel_ihtiyac", "gel_aktarim", "gel_ih_aktarim", "kbsiz_f1", "kbsiz_ihtiyac", "kbsiz_aktarim",
                 "kbsiz_ih_aktarim", "kb_f1", "kb_ihtiyac", "kb_aktarim", "kb_ih_aktarim"]
    paket_sonuc = {k: [] for k in p_anahtar}
    print("\n[Paket kaybı] Oran | ihtiyaç aktarımı: Geleneksel | KB'siz | KB destekli")
    for p in KAYIP_ORANLARI:
        b = {k: [] for k in p_anahtar}
        for _ in range(TEKRAR):
            for k, v in zip(["gel_f1", "gel_ihtiyac", "gel_aktarim", "gel_ih_aktarim"],
                            geleneksel([bit_to_metin(paket_kaybi(bit, p)) for bit in tam_bitler])):
                b[k].append(v)
            sonuc = [paket_kaybi(s, p, maske_dondur=True) for s in tx]
            sert = np.stack([r[0] for r in sonuc]); maske = np.stack([r[1] for r in sonuc])
            for k, v in zip(["kbsiz_f1", "kbsiz_ihtiyac", "kbsiz_aktarim", "kbsiz_ih_aktarim"], semantik(sert)):
                b[k].append(v)
            kbli, _ = coz_kb_destekli(bpsk(sert) * ~maske, PAKET_GUVENILIRLIK, kb)
            for k, v in zip(["kb_f1", "kb_ihtiyac", "kb_aktarim", "kb_ih_aktarim"], semantik(kbli)):
                b[k].append(v)
        for k in p_anahtar:
            paket_sonuc[k].append(float(np.mean(b[k])) * 100)
        print(f"  %{p * 100:4.1f} | %{paket_sonuc['gel_ih_aktarim'][-1]:5.1f} | %{paket_sonuc['kbsiz_ih_aktarim'][-1]:5.1f} | "
              f"%{paket_sonuc['kb_ih_aktarim'][-1]:5.1f}")

    # --- Dosyalar ---
    satir = [{"deney": "AWGN", "parametre": f"{s:.0f} dB", **{k: round(v[i], 2) for k, v in awgn_sonuc.items()}}
             for i, s in enumerate(SNR_DEGERLERI)]
    satir += [{"deney": "Paket kaybı", "parametre": f"%{p * 100:.0f}", **{k: round(v[i], 2) for k, v in paket_sonuc.items()}}
              for i, p in enumerate(KAYIP_ORANLARI)]
    pd.DataFrame(satir).to_csv(os.path.join(CIKTI_KLASORU, "sonuclar.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(kalibrasyon, columns=["alt", "ust", "mesaj_sayisi", "ort_guven", "gercek_aktarim"]) \
        .to_csv(os.path.join(CIKTI_KLASORU, "guven_kalibrasyonu.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(demo).to_csv(os.path.join(CIKTI_KLASORU, "alici_ciktisi_ornekleri.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"mesaj": test["message"], "gercek": [alici_ciktisi(v, etiketler) for v in Y_t],
                  "gonderilen": [alici_ciktisi(v, etiketler) for v in tx]}) \
        .to_csv(os.path.join(CIKTI_KLASORU, "test_mesajlari.csv"), index=False, encoding="utf-8-sig")
    en_sik = np.argsort(-kb["sayi"])[:15]
    pd.concat(guven_detay).to_csv(os.path.join(CIKTI_KLASORU, "guven_detay.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"anlam": [alici_ciktisi(v, etiketler) for v in kb["kod"]], "sayi": kb["sayi"]}) \
        .sort_values("sayi", ascending=False).to_csv(os.path.join(CIKTI_KLASORU, "kb_tam.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(CIKTI_KLASORU, "iz_ornek.json"), "w", encoding="utf-8") as f:
        json.dump(iz, f, ensure_ascii=False, indent=1)
    with open(os.path.join(CIKTI_KLASORU, "kb.json"), "w", encoding="utf-8") as f:
        json.dump({"anlam_sayisi": int(len(kb["kod"])),
                   "en_sik_anlamlar": [{"anlam": alici_ciktisi(kb["kod"][i], etiketler), "sayi": int(kb["sayi"][i])}
                                       for i in en_sik]}, f, ensure_ascii=False, indent=1)
    ozet = {
        "model": MODEL_ADI, "karar_esikleri": {e: float(t) for e, t in zip(etiketler, esik)}, "test_mikro_f1": round(model_f1 * 100, 2),
        "test_ihtiyac_f1": round(model_ihtiyac_f1 * 100, 2), "etiket_f1": etiket_f1,
        "etiket_sayisi": L, "geleneksel_ort_bit": round(ort_tam_bit, 1), "semantik_bit": L,
        "tasarruf_yuzde": round((1 - L / ort_tam_bit) * 100, 2), "kb_anlam_sayisi": int(len(kb["kod"])),
        "kb_disi_oran_dogrulama": round(kb["r"] * 100, 2),
        "test_kb_kapsama_yuzde": round(float((tx[:, None, :] == kb["kod"][None]).all(-1).any(1).mean() * 100), 2),
        "ihtiyacli_test_mesaji": int(ihtiyacli.sum()), "test_kb_disi_mesaj": int((~kb_ici_test).sum()), "ece": round(ece, 4), "guven_esigi": GUVEN_ESIGI, "demo_snr_db": DEMO_SNR,
        "egitim": len(egitim), "dogrulama": len(dogrulama), "test": len(test), "epoch": EPOCH, "max_len": MAX_LEN,
    }
    with open(os.path.join(CIKTI_KLASORU, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=1)

    print(f"\n[Alıcı çıktısı örnekleri] Eb/N0 = {DEMO_SNR:.0f} dB")
    for s in demo[:4]:
        print(f"  Mesaj      : {s['mesaj'][:110]}\n  Gönderilen : {s['gonderilen']}\n"
              f"  KB'siz     : {s['alici_kbsiz']}\n  KB destekli: {s['alici_kb_destekli']}\n")
    grafik_ciz(awgn_sonuc, paket_sonuc, kalibrasyon, ozet)
    print(f"[Bitti] Çıktılar: {os.path.abspath(CIKTI_KLASORU)}")
    return ozet, awgn_sonuc, paket_sonuc, kalibrasyon


def grafik_ciz(awgn_sonuc, paket_sonuc, kalibrasyon, ozet):
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 3, figsize=(18, 10.5))
    x, xp = SNR_DEGERLERI, KAYIP_ORANLARI * 100
    R = {"gel": "#D9731F", "kbsiz": "#8A63D2", "kb": "#1D6FB8"}

    def uc(a, xx, s, onek, baslik, xl, yl, ref=None):
        a.plot(xx, s[f"kb_{onek}"], "o-", lw=2.5, color=R["kb"], label="Semantik (KB destekli)")
        a.plot(xx, s[f"kbsiz_{onek}"], "^-.", lw=1.8, color=R["kbsiz"], label="Semantik (KB'siz)")
        a.plot(xx, s[f"gel_{onek}"], "s--", lw=2, color=R["gel"], label="Geleneksel (tam metin)")
        if ref is not None:
            a.axhline(ref, color="gray", ls=":", lw=1.2, label="Model (gürültüsüz)")
        a.set_title(baslik, fontweight="bold"); a.set_xlabel(xl, fontweight="bold"); a.set_ylabel(yl, fontweight="bold")

    # Anlam aktarım başarısı: alıcının çıkardığı anlamın vericinin gönderdiği anlamla birebir aynı olduğu mesajların oranı
    uc(ax[0, 0], x, awgn_sonuc, "aktarim", "(a) AWGN: Anlam Aktarım Başarısı", "Eb/N0 (dB)", "Anlamı doğru aktarılan mesaj (%)")
    # İhtiyaç aktarım başarısı: ihtiyaç içeren mesajlarda ihtiyaçların eksiksiz ve doğru anlaşıldığı mesajların oranı
    uc(ax[0, 1], x, awgn_sonuc, "ih_aktarim", "(b) AWGN: İhtiyaç Aktarım Başarısı", "Eb/N0 (dB)",
       "İhtiyaçları doğru anlaşılan mesaj (%)")
    a = ax[0, 2]
    a.plot(x, awgn_sonuc["kb_guven"], "o-", lw=2.5, color="#2E8B6B", label="Ortalama semantik güven")
    a.plot(x, awgn_sonuc["kb_aktarim"], "s--", lw=2, color="#14213D", label="Gerçek anlam aktarım oranı")
    a.set_title("(c) Semantik Güven ve Gerçek Başarı", fontweight="bold")
    a.set_xlabel("Eb/N0 (dB)", fontweight="bold"); a.set_ylabel("%", fontweight="bold")
    uc(ax[1, 0], xp, paket_sonuc, "ih_aktarim", "(d) Paket Kaybı: İhtiyaç Aktarım Başarısı", "Paket kayıp oranı (%)",
       "İhtiyaçları doğru anlaşılan mesaj (%)")
    a = ax[1, 1]
    a.plot([0, 100], [0, 100], ":", color="gray", label="Mükemmel uyum")
    a.plot([k[3] * 100 for k in kalibrasyon], [k[4] * 100 for k in kalibrasyon], "o-", lw=2.2, color="#2E8B6B",
           label=f"KB destekli alıcı (ECE={ozet['ece']:.3f})")
    a.set_title("(e) Semantik Güven Kalibrasyonu", fontweight="bold")
    a.set_xlabel("Semantik güven (%)", fontweight="bold"); a.set_ylabel("Gerçek aktarım (%)", fontweight="bold")
    a = ax[1, 2]
    c = a.bar(["Geleneksel\n(tam metin)", "Semantik\n(etiket vektörü)"], [ozet["geleneksel_ort_bit"], ozet["semantik_bit"]],
              color=["#64748b", "#1D6FB8"], width=0.45)
    a.set_yscale("log")
    for k in c:
        a.text(k.get_x() + k.get_width() / 2, k.get_height() * 1.15, f"{k.get_height():.0f} bit", ha="center", fontweight="bold")
    a.set_title(f"(f) Mesaj Başına Veri Yükü (%{ozet['tasarruf_yuzde']:.1f} tasarruf)", fontweight="bold")
    a.set_ylabel("Bit (log ölçek)", fontweight="bold"); a.set_ylim(10, ozet["geleneksel_ort_bit"] * 5)
    for a in ax.flat:
        a.grid(True, ls=":", alpha=0.6)
        if a is not ax[1, 2]:
            a.set_ylim(-5, 105); a.legend(fontsize=8.5, loc="best")
    plt.suptitle(f"BERT + Bilgi Tabanı ile Afet Mesajlarında Semantik Haberleşme ({ozet['test']} test mesajı)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI_KLASORU, "performans_paneli.png"), dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    calistir()
