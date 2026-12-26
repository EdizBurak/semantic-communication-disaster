# Dosya yolları: ana benzetimin (Colab) çıktı klasörü 'sonuclar_afet' bu klasörün içine ya da yanına konmalıdır.
# Farklı bir yer için: SONUC_KLASORU ortam değişkeni.
import os
KOK = os.path.dirname(os.path.abspath(__file__))
_aday = [os.environ.get('SONUC_KLASORU', ''), os.path.join(KOK, 'sonuclar_afet'), os.path.join(KOK, '..', 'sonuclar_afet')]
SONUC = next((d for d in _aday if d and os.path.isfile(os.path.join(d, 'test_mesajlari.csv'))), _aday[1])
def sonuc(ad): return os.path.join(SONUC, ad)
def yerel(ad): return os.path.join(KOK, ad)
