import numpy as np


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
