# -*- coding: utf-8 -*-
"""Etiketler ile bilgi tabanı (KB) arasındaki ilişki.

Girdi : sonuclar_afet/kb_tam.csv  (ana benzetimin kaydettiği KB: her etiket kombinasyonu ve eğitimdeki sayısı)
        sonuclar_afet/iz_ornek.json (ana benzetimin kaydettiği örnek mesaj; isteğe bağlı)
Çıktı : kb_etiket.png (koşullu olasılık ısı haritası) ve ekrana yazılan sayılar.
Çalıştırma: python kb_etiket_iliskisi.py [sonuclar_afet klasörü]
"""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

KLASOR = sys.argv[1] if len(sys.argv) > 1 else next((k for k in ['sonuclar_afet', '../sonuclar_afet'] if os.path.isdir(k)), '.')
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
ETIKETLER = list(ETIKET_TR)                     # veri setindeki sıra
TERS = {v: k for k, v in ETIKET_TR.items()}
IHTIYACLAR = ["water", "food", "shelter", "clothing", "medical_help", "medical_products", "search_and_rescue", "money", "missing_people"]
OLAYLAR = ["earthquake", "floods", "storm", "fire", "cold"]

# --- KB'yi okunur metinden 35 bitlik vektörlere geri çevir ---
kb = pd.read_csv(os.path.join(KLASOR, 'kb_tam.csv'), encoding='utf-8-sig')
V = np.zeros((len(kb), 35), dtype=int)
for i, anlam in enumerate(kb['anlam']):
    for parca in anlam.split(' | '):
        deger = parca.split(': ', 1)[1]
        if deger != '-':
            for t in deger.split(', '):
                V[i, ETIKETLER.index(TERS[t])] = 1
n = kb['sayi'].to_numpy(); N = n.sum(); w = n / N
ix = {e: i for i, e in enumerate(ETIKETLER)}
p = (V * w[:, None]).sum(0)                    # her etiketin görülme sıklığı p_j

def kosullu(a, b):
    """a etiketini taşıyan eğitim mesajlarının yüzde kaçı b etiketini de taşır."""
    s = V[:, ix[a]] == 1
    return 100 * (w[s] * V[s, ix[b]]).sum() / w[s].sum()

print(f'KB: {len(n)} anlam, {N} eğitim mesajı')
etiketli = V.sum(1) > 0
print(f'Kapsama: etiketli mesajların %{100 * (w[etiketli] * V[etiketli, 0]).sum() / w[etiketli].sum():.1f}’i "afetle ilgili"')
print(f'  olay -> hava olayı : %{min(kosullu(o, "weather_related") for o in OLAYLAR):.1f} – %{max(kosullu(o, "weather_related") for o in OLAYLAR):.1f}')
print(f'  ihtiyaç -> yardımla ilgili : %{min(kosullu(o, "aid_related") for o in IHTIYACLAR):.1f} – %{max(kosullu(o, "aid_related") for o in IHTIYACLAR):.1f}')
print(f'Birlikte: P(gıda|su) = %{kosullu("water", "food"):.1f}, P(gıda) = %{100 * p[ix["food"]]:.1f}  ({kosullu("water", "food") / (100 * p[ix["food"]]):.2f} kat)')
print(f'  P(doğrudan bildirim|talep) = %{kosullu("request", "direct_report"):.1f}, P(talep|doğrudan bildirim) = %{kosullu("direct_report", "request"):.1f}')
print(f'  P(güvenlik|askeri) = %{kosullu("military", "security"):.1f}  ({kosullu("military", "security") / (100 * p[ix["security"]]):.1f} kat)')
print(f'Nadir: P(fırtına|deprem) = %{kosullu("earthquake", "storm"):.1f}, P(fırtına) = %{100 * p[ix["storm"]]:.1f}')
hb = lambda q: -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
pc = np.clip(p, 1e-3, 1 - 1e-3)               # ana benzetimdeki kırpma ile aynı
print(f'Entropi: bağımsız etiketler {sum(hb(q) for q in pc):.2f} bit | KB dağılımı {-(w * np.log2(w)).sum():.2f} bit | paket 35 bit')
firt = V[:, ix['storm']] == 1
print(f'Fırtına etiketli {n[firt].sum()} mesajın {n[firt & (V[:, ix["weather_related"]] == 0)].sum()} tanesinde hava olayı yok')

iz_yol = os.path.join(KLASOR, 'iz_ornek.json')
if os.path.exists(iz_yol):
    iz = json.load(open(iz_yol, encoding='utf-8'))
    tx = np.array([e['gonderilen_bit'] for e in iz['etiketler']]); ks = np.array([e['kbsiz_bit'] for e in iz['etiketler']])
    say = lambda v: int(n[(V == v).all(1)].sum())
    bag = lambda v: float(np.prod(np.where(v == 1, pc, 1 - pc)))
    print(f'Örnek mesaj: gönderilen anlam KB’de {say(tx)} kez (olasılık {say(tx) / N:.4f}); bağımsız modelde {bag(tx):.3e}; oran {say(tx) / N / bag(tx):.0f} kat')
    print(f'  temel alıcının vektörü KB’de {say(ks)} kez')

# --- Isı haritası ---
SEC = ['related', 'aid_related', 'request', 'direct_report', 'water', 'food', 'shelter', 'medical_help', 'security', 'military',
       'infrastructure_related', 'buildings', 'weather_related', 'floods', 'storm', 'earthquake']
m = len(SEC); M = np.array([[kosullu(a, b) for b in SEC] for a in SEC])
cmap = LinearSegmentedColormap.from_list('mavi', ['#F4F7FB', '#BFD6EE', '#5B9BD5', '#1D5FA0', '#0B2F57'])
f, ax = plt.subplots(figsize=(8.6, 7.4))
Mg = M.copy(); np.fill_diagonal(Mg, np.nan)
im = ax.imshow(Mg, cmap=cmap, vmin=0, vmax=100)
for a in range(m):
    ax.add_patch(plt.Rectangle((a - .5, a - .5), 1, 1, color='#D9DDE3'))
    for b in range(m):
        if a != b:
            ax.text(b, a, f'{M[a, b]:.0f}', ha='center', va='center', fontsize=9.5, color='white' if M[a, b] > 55 else '#1f2937')
ad = [ETIKET_TR[e] for e in SEC]
ax.set_xticks(range(m)); ax.set_xticklabels(ad, rotation=55, ha='right'); ax.set_yticks(range(m)); ax.set_yticklabels(ad)
ax.set_xticks(np.arange(-.5, m), minor=True); ax.set_yticks(np.arange(-.5, m), minor=True)
ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='both', length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel('… mesajın bu etiketi de taşıma olasılığı'); ax.set_ylabel('Mesaj bu etiketi taşıyorsa …')
cb = f.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('Koşullu olasılık (%)'); cb.outline.set_visible(False)
f.tight_layout(); f.savefig('kb_etiket.png', dpi=180, facecolor='white')
print('Kaydedildi: kb_etiket.png')
