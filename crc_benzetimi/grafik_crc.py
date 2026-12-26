import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os
plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False})
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sonuc_crc.json'))); OUT = sys.argv[1]
A = ['kb_crc_yalniz', 'kb', 'temel_crc', 'temel']
AD = {'kb_crc_yalniz': 'KB destekli + CRC-8', 'kb': 'KB destekli (güven ≥ 0,90)', 'temel_crc': 'Temel + CRC-8', 'temel': 'Temel (CRC yok)'}
RN = {'kb_crc_yalniz': '#0E7C66', 'kb': '#1D6FB8', 'temel_crc': '#5C6B7E', 'temel': '#8A63D2'}
ST = {'kb_crc_yalniz': ('o', '-', 3.2), 'kb': ('s', '--', 2.4), 'temel_crc': ('D', ':', 2.6), 'temel': ('^', '-.', 2.2)}
def _k(f, ad): f.tight_layout(); f.savefig(ad, dpi=180, facecolor='white'); plt.close(f)
# 1) Doğru teslim (en çok 4 gönderim) – AWGN
x = sorted(int(k) for k in R['awgn'])
f, ax = plt.subplots(figsize=(11, 6.2))
for a in A:
    m, ls, lw = ST[a]; ax.plot(x, [R['awgn'][str(s)][a]['son_dogru'] for s in x], marker=m, ls=ls, lw=lw, ms=8, color=RN[a], label=AD[a])
ax.axvline(2, color='#999', ls=':', lw=1.4)
ax.set_xlabel('Kanal kalitesi Eb/N0 (dB, bilgi biti başına)'); ax.set_ylabel('Doğru teslim edilen mesaj (%)\n(en çok 4 gönderim)')
ax.set_ylim(-3, 103); ax.set_xticks(x); ax.grid(axis='y', ls=':', alpha=.6); ax.legend(frameon=False, loc='lower right', fontsize=13)
_k(f, f'{OUT}/crc_teslim.png')
# 2) 2 dB'de mesajların akıbeti (yığılmış çubuk)
d = R['awgn']['2']
f, ax = plt.subplots(figsize=(11, 5.4))
for i, a in enumerate(A):
    v = [d[a]['son_dogru'], d[a]['son_yanlis'], d[a]['iletilemedi']]; sol = 0
    for val, renk in zip(v, ['#1D6FB8', '#D9731F', '#C9CED6']):
        ax.barh(i, val, left=sol, color=renk, height=0.62, edgecolor='white', lw=2); sol += val
    ax.text(101.5, i, f"{d[a]['bit_mesaj']:.0f} bit", va='center', fontsize=14, color='#222')
ax.set_yticks(range(len(A))); ax.set_yticklabels([AD[a] for a in A]); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel('2 dB’de mesajların sonucu (%)   ·   sağda: mesaj başına gönderilen ortalama bit')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#1D6FB8', label='Doğru teslim'), Patch(color='#D9731F', label='Yanlış teslim'), Patch(color='#C9CED6', label='4 gönderimde iletilemedi')],
          frameon=False, loc='upper center', bbox_to_anchor=(0.45, 1.13), ncol=3, fontsize=13)
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
_k(f, f'{OUT}/crc_2db.png')
# 3) Paket kaybı – doğru teslim
xp = sorted(int(k) for k in R['paket'])
f, ax = plt.subplots(figsize=(11, 6.2))
for a in A:
    m, ls, lw = ST[a]; ax.plot(xp, [R['paket'][str(s)][a]['son_dogru'] for s in xp], marker=m, ls=ls, lw=lw, ms=8, color=RN[a], label=AD[a])
ax.set_xlabel('Kaybolan paket oranı (%)'); ax.set_ylabel('Doğru teslim edilen mesaj (%)\n(en çok 4 gönderim)')
ax.set_ylim(-3, 103); ax.set_xticks(xp); ax.grid(axis='y', ls=':', alpha=.6); ax.legend(frameon=False, loc='lower left', fontsize=13)
_k(f, f'{OUT}/crc_paket.png')
