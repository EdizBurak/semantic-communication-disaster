"""CRC karşılaştırması: 35 bitlik anlam vektörüne CRC-8 eklemek ile KB destekli alıcının semantik güveni.
Alıcılar (aynı gönderilen anlamlar, aynı kanal):
  A) Temel                : 35 bit, sert karar, hepsini kabul eder.
  B) Temel + CRC-8        : 35 + 8 bit, sert karar; CRC tutarsa kabul, tutmazsa tekrar ister.
  C) KB destekli          : 35 bit, MAP; güven >= 0,90 ise kabul, değilse tekrar ister.
  D) KB destekli + CRC-8  : 35 + 8 bit, MAP ile düzelt; çözülen vektörün CRC'si alınan CRC'yle tutarsa kabul
                            (paket kaybında CRC bitlerinden biri silindiyse ayrıca güven >= 0,90 istenir).  [kb_crc_yalniz]
  E) Sıkı birleşim        : 35 + 8 bit, MAP; güven >= 0,90 VE CRC tutarsa kabul (yalnız raporda, karşılaştırma için). [kb_crc]
Adil enerji: Eb/N0, BİLGİ biti başına enerjidir. CRC'li pakette 43 bit gönderildiği için sembol başına enerji
35/43 oranında düşer (Es/N0 = Eb/N0 · 35/43, yaklaşık −0,89 dB). Tekrar istenen mesaj yeniden gönderilir
(bağımsız gürültü, birleştirme yok), en fazla 4 gönderim."""
import json, math, sys, numpy as np, pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from yollar import sonuc, yerel
TR = {"related": "afetle ilgili", "request": "talep", "offer": "yardım teklifi", "aid_related": "yardımla ilgili",
    "medical_help": "tıbbi yardım", "medical_products": "tıbbi malzeme", "search_and_rescue": "arama-kurtarma",
    "security": "güvenlik", "military": "askeri", "water": "su", "food": "gıda", "shelter": "barınak",
    "clothing": "giysi", "money": "para", "missing_people": "kayıp kişi", "refugees": "mülteci",
    "death": "ölüm", "other_aid": "diğer yardım", "infrastructure_related": "altyapı", "transport": "ulaşım",
    "buildings": "bina", "electricity": "elektrik", "tools": "alet", "hospitals": "hastane", "shops": "dükkan",
    "aid_centers": "yardım merkezi", "other_infrastructure": "diğer altyapı", "weather_related": "hava olayı",
    "floods": "sel", "storm": "fırtına", "fire": "yangın", "earthquake": "deprem", "cold": "soğuk",
    "other_weather": "diğer hava olayı", "direct_report": "doğrudan bildirim"}
TR2I = {ad: i for i, ad in enumerate(TR.values())}
def vek(s):
    v = np.zeros(35, np.int8)
    for parca in str(s).split('|'):
        for ad in parca.split(':', 1)[1].split(','):
            ad = ad.strip()
            if ad and ad != '-': v[TR2I[ad]] = 1
    return v
kbt = pd.read_csv(sonuc('kb_tam.csv'), engine='python')
KOD = np.stack([vek(a) for a in kbt.anlam]); SAY = kbt.sayi.values; N = SAY.sum()
r = 0.0752; p = np.clip((KOD * SAY[:, None]).sum(0) / N, 1e-3, 1 - 1e-3)
kb = {"kod": KOD, "sayi": SAY, "r": r, "log_kb": np.log((1 - r) * SAY / N), "log_r": math.log(r), "log_p": np.log(p), "log_q": np.log(1 - p)}
tm = pd.read_csv(sonuc('test_mesajlari.csv'), engine='python')
TX = np.stack([vek(a) for a in tm.gonderilen]); M = len(TX)
exec(open(yerel('alici_kb.py')).read())

# ---- CRC-8 (polinom x^8+x^2+x+1 = 0x07, başlangıç 0): doğrusal olduğu için matrisle hesaplanır
def crc8_bit(bitler):
    crc = 0
    for b in bitler:
        f = ((crc >> 7) & 1) ^ int(b); crc = ((crc << 1) & 0xFF) ^ (0x07 if f else 0)
    return np.array([(crc >> (7 - i)) & 1 for i in range(8)], np.int8)
GCRC = np.stack([crc8_bit(np.eye(35, dtype=np.int8)[j]) for j in range(35)])          # (35, 8)
def crc_mat(V): return (V.astype(np.int64) @ GCRC) % 2
for _ in range(50):                                                                   # matris = bit bit hesap
    v = np.random.default_rng(_).integers(0, 2, 35); assert (crc_mat(v[None])[0] == crc8_bit(v)).all()
CTX = crc_mat(TX).astype(np.int8)
ESIK, MAXG = 0.90, 4
ALICILAR = ['temel', 'temel_crc', 'kb', 'kb_crc', 'kb_crc_yalniz']

def kanal(bitler, tur, deger, rng, olcek_bit):
    """bitler (m, n). Dönüş: KB alıcısı için y, temel alıcı için yk, MAP ölçeği."""
    if tur == 'awgn':
        s2 = 1 / (2 * 10 ** (deger / 10) * olcek_bit)               # olcek_bit = 35/n (bilgi biti başına sabit enerji)
        y = 1 - 2.0 * bitler + rng.normal(0, math.sqrt(s2), bitler.shape)
        return y, y, 1 / s2
    bz = bitler.copy(); ms = np.zeros(bitler.shape, bool)
    for bas in range(0, bitler.shape[1], 16):
        kay = rng.random(len(bitler)) < deger
        u = slice(bas, bas + 16); w = bz[:, u].shape[1]
        bz[kay, u] = rng.integers(0, 2, (kay.sum(), w)); ms[kay, u] = True
    return np.where(ms, 0.0, 1 - 2.0 * bitler), 1 - 2.0 * bz, 100.0

def tek_gonderim(idx, alici, tur, deger, rng):
    """idx: gönderilen mesajlar. Dönüş: (kabul, karar vektörü)."""
    crc = 'crc' in alici; n = 43 if crc else 35
    paket = np.concatenate([TX[idx], CTX[idx]], 1) if crc else TX[idx]
    y, yk, olcek = kanal(paket, tur, deger, rng, 35 / n)
    if alici.startswith('temel'):
        v = (yk[:, :35] < 0).astype(np.int8)
        kabul = (crc_mat(v) == (yk[:, 35:] < 0)).all(1) if crc else np.ones(len(idx), bool)
        return kabul, v
    v, g = coz_kb_destekli(y[:, :35], olcek, kb)
    if alici == 'kb_crc_yalniz':   # KB ile düzelt, CRC ile doğrula; CRC bitlerinden biri kaybolduysa güvene de bakılır
        bilinen = y[:, 35:] != 0
        tutar = ((crc_mat(v) == (y[:, 35:] < 0)) | ~bilinen).all(1)
        return tutar & (bilinen.all(1) | (g >= ESIK)), v
    kabul = g >= ESIK
    if crc:   # CRC bitleri sert kararla okunur; paket kaybında silinen CRC bitleri denetime katılmaz (bilinen bitler tutmalı)
        bilinen = y[:, 35:] != 0
        kabul &= ((crc_mat(v) == (y[:, 35:] < 0)) | ~bilinen).all(1)
    return kabul, v

def kos(tur, deger, T, rng):
    S = {}
    for alici in ALICILAR:
        n = 43 if 'crc' in alici else 35
        say = dict(ham=0, ilk_kabul=0, ilk_kabul_dogru=0, ilk_yanlis_kabul=0, son_dogru=0, son_yanlis=0, iletilemedi=0, gonderim=0, ih_son_dogru=0)
        for t in range(T):
            bekleyen = np.arange(M); sonuc = np.full(M, -1)     # -1 bekliyor, 1 doğru teslim, 0 yanlış teslim
            for g in range(1, MAXG + 1):
                if not len(bekleyen): break
                say['gonderim'] += len(bekleyen)
                kabul, v = tek_gonderim(bekleyen, alici, tur, deger, rng)
                dogru = (v == TX[bekleyen]).all(1)
                if g == 1:
                    say['ham'] += dogru.sum()
                    say['ilk_kabul'] += kabul.sum(); say['ilk_kabul_dogru'] += (kabul & dogru).sum(); say['ilk_yanlis_kabul'] += (kabul & ~dogru).sum()
                sonuc[bekleyen[kabul]] = dogru[kabul].astype(int)
                bekleyen = bekleyen[~kabul]
            say['son_dogru'] += (sonuc == 1).sum(); say['son_yanlis'] += (sonuc == 0).sum(); say['iletilemedi'] += (sonuc == -1).sum()
        tot = T * M
        S[alici] = dict(ham_dogru=100 * say['ham'] / tot, ilk_kabul=100 * say['ilk_kabul'] / tot, ilk_dogru=100 * say['ilk_kabul_dogru'] / tot,
                        ilk_yanlis_kabul=100 * say['ilk_yanlis_kabul'] / tot,
                        kabulde_dogruluk=100 * say['ilk_kabul_dogru'] / max(say['ilk_kabul'], 1),
                        son_dogru=100 * say['son_dogru'] / tot, son_yanlis=100 * say['son_yanlis'] / tot,
                        iletilemedi=100 * say['iletilemedi'] / tot, ort_gonderim=say['gonderim'] / tot,
                        bit_mesaj=n * say['gonderim'] / tot)
    return S

if __name__ == '__main__':
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rng = np.random.default_rng(2026)
    R = {'awgn': {}, 'paket': {}, 'bilgi': dict(T=T, M=M, esik=ESIK, maxg=MAXG, crc='CRC-8, polinom 0x07')}
    for snr in range(-4, 11, 2):
        R['awgn'][snr] = kos('awgn', snr, T, rng)
        print(snr, {a: {k: round(v, 2) for k, v in d.items()} for a, d in R['awgn'][snr].items()}, flush=True)
    for q in [0, 10, 20, 30, 40]:
        R['paket'][q] = kos('paket', q / 100, T, rng)
        print('%', q, {a: {k: round(v, 2) for k, v in d.items()} for a, d in R['paket'][q].items()}, flush=True)
    json.dump(R, open(yerel('sonuc_crc.json'), 'w'), ensure_ascii=False, indent=1)
