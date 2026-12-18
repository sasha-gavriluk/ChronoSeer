import numpy as np
from scipy.stats import norm

from algorithms.mosaic.Formula import Formula
from core.Logger import get_logger

log = get_logger(__name__)

#==============================
# Сито мозаїки
#==============================
#
# Сито нічого не знає про ринок. Для кожної формули воно питає одне:
# «чи могло це вийти випадково?» — двома способами:
#
#   СПРАВЖНІСТЬ (struct) — у справжніх свічках формула каже «так» частіше або рідше,
#       ніж у перемішаних (ті самі свічки без порядку). Отже, порядок свічок має значення.
#   НАСЛІДОК (side, pace) — після появи патерна ціна інакше, ніж у перемішаних свічках, проходить
#       розмах своєї свічки: частіше в один бік (side) або швидше / повільніше (pace). Порівняння
#       з перемішаними, а не зі «звичайною свічкою»: там формула спрацює на таких самих свічках,
#       і все, що виходить з арифметики самої свічки, там теж є. Лишається лише те, що дає порядок.
#
# Патерн підтверджено, якщо хоча б одне з двох тримається на ВСІХ шматках перевірки
# в той самий бік, що й на зародженні. Поріг кожного шматка суворішає з кількістю спроб:
# з тисяч формул кілька неминуче «спрацюють» випадково на одному шматку, але не на трьох.
#
# Рахується не кожна свічка, а ОКРЕМА ПОЯВА: 30 свічок консолідації поспіль — одна поява.
#==============================


class Sieve:
    "Вимір формул на шматках і рішення: мозаїка чи архів"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    Z_BIRTH = 3.0           # сила на зародженні, щоб дійти до перевірки
    ALPHA = 0.05            # допустимий шанс хоч одного випадкового «відкриття» за весь прогін
    MIN_EPISODES = 10       # менше окремих появ на шматку — судити нема з чого
    SMOOTH_Z = 1.0          # сусіди при розгладженні мають тримати хоча б стільки
    SIMILAR = 0.7           # частка спільних свічок, з якої патерн — копія іншого
    COMMON = 0.95           # «так» майже на кожній свічці — формула нічого не каже

    # Причини архіву. Ці можна витягти з архіву новими даними
    REVIVABLE = ('мало даних', 'випадковість', 'тримається на одному числі')

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, pieces):
        self.pieces = pieces

    #------------------------------
    # Вимір: усі формули на всіх шматках
    #------------------------------

    def measure(self, formulas: list) -> dict:
        """
        Лічильники для кожної формули, складені по всіх активах.

        :return: {'fire', 'known': [формула, шматок], 'episodes': [формула, шматок],
                  'ep_sum', 'ep_cnt': [формула, шматок, наслідок], 'syn_fire', 'syn_known': [формула, шматок, копія],
                  'syn_sum', 'syn_cnt': [формула, шматок, копія, наслідок]}
        """
        P, M, K = self.pieces.pieces, len(self.pieces.MEASURES), self.pieces.SHUFFLES
        n = len(formulas)
        out = {'fire': np.zeros((n, P)), 'known': np.zeros((n, P)), 'episodes': np.zeros((n, P)),
               'ep_sum': np.zeros((n, P, M)), 'ep_cnt': np.zeros((n, P, M)),
               'syn_fire': np.zeros((n, P, K)), 'syn_known': np.zeros((n, P, K)),
               'syn_sum': np.zeros((n, P, K, M)), 'syn_cnt': np.zeros((n, P, K, M))}
        parsed = [Formula(t) for t in formulas]
        for item in self.pieces.data.values():
            pid1 = item['pid'].astype(np.int64) + 1          # 0 — прогрів, далі шматки
            real_cache, syn_caches = {}, [{} for _ in item['shuffled']]
            for i, f in enumerate(parsed):
                r = f.evaluate(item['candles'], real_cache)
                fire = r == 1
                out['fire'][i] += np.bincount(pid1, fire, P + 1)[1:]
                out['known'][i] += np.bincount(pid1, ~np.isnan(r), P + 1)[1:]
                episodes, total, count = self._episodes(fire, item['future'], pid1, P)
                out['episodes'][i] += episodes
                out['ep_sum'][i] += total
                out['ep_cnt'][i] += count
                for k, (candles, cache) in enumerate(zip(item['shuffled'], syn_caches)):
                    rs = f.evaluate(candles, cache)
                    out['syn_fire'][i, :, k] += np.bincount(pid1, rs == 1, P + 1)[1:]
                    out['syn_known'][i, :, k] += np.bincount(pid1, ~np.isnan(rs), P + 1)[1:]
                    _e, total, count = self._episodes(rs == 1, item['shuffled_future'][k], pid1, P)
                    out['syn_sum'][i, :, k] += total
                    out['syn_cnt'][i, :, k] += count
        return out

    @staticmethod
    def _episodes(fire: np.ndarray, future: np.ndarray, pid1: np.ndarray, P: int) -> tuple:
        "Окремі появи по шматках і сума й кількість відомих наслідків після них: (появи [шматок], сума, кількість [шматок, наслідок])"
        starts = fire & ~np.r_[False, fire[:-1]]
        sp = pid1[starts]
        vals = future[:, starts]
        ok = ~np.isnan(vals)
        vals = np.where(ok, vals, 0.0)
        total = np.stack([np.bincount(sp, v, P + 1)[1:] for v in vals], axis=1)
        count = np.stack([np.bincount(sp, k, P + 1)[1:] for k in ok], axis=1)
        return np.bincount(sp, minlength=P + 1)[1:], total, count

    #------------------------------
    # Сила на шматку
    #------------------------------

    @staticmethod
    def _sum(stats: dict, key: str, i: int, pieces: list):
        return stats[key][i][pieces].sum(0)

    def structure_z(self, stats: dict, i: int, pieces: list, with_size: bool = False):
        """
        Справжність: наскільки частка «так» у справжніх свічках відрізняється від перемішаних.

        :param with_size: повернути ще й величину — у скільки разів частіше / рідше, мінус запас на випадковість
        """
        known = self._sum(stats, 'known', i, pieces)
        share = self._sum(stats, 'fire', i, pieces) / known if known else 0.0
        syn = self._sum(stats, 'syn_fire', i, pieces) / np.maximum(self._sum(stats, 'syn_known', i, pieces), 1)
        sd = np.sqrt(syn.var(ddof=1) + share * (1 - share) / known) if known else 0.0
        z = float((share - syn.mean()) / sd) if sd > 0 else 0.0
        if not with_size:
            return z
        size = float(sd * (abs(z) - self.Z_BIRTH) / syn.mean()) if syn.mean() > 0 else 0.0
        return z, size

    def consequence_z(self, stats: dict, i: int, pieces: list) -> np.ndarray:
        "Наслідок: z кожного виміру (MEASURES) — середнє після появ у справжніх свічках проти перемішаних"
        real, syn, sd = self._consequence(stats, i, pieces)
        with np.errstate(invalid='ignore', divide='ignore'):
            z = (real - syn) / sd
        return np.where(np.isfinite(z), z, 0.0)

    def effect(self, stats: dict, i: int, m: int, pieces: list) -> float:
        "Наслідок понад перемішаний ринок: середнє після появ у справжніх свічках мінус у перемішаних"
        real, syn, _sd = self._consequence(stats, i, pieces)
        value = real[m] - syn[m]
        return float(value) if np.isfinite(value) else 0.0

    def _consequence(self, stats: dict, i: int, pieces: list) -> tuple:
        "(середнє після появ у справжніх, середнє по перемішаних копіях, розкид різниці) — для кожного наслідку. NaN — не з чого"
        _mean, std = self.pieces.baseline(pieces=pieces)
        with np.errstate(invalid='ignore', divide='ignore'):
            cnt = self._sum(stats, 'ep_cnt', i, pieces)
            real = self._sum(stats, 'ep_sum', i, pieces) / cnt
            per_copy = self._sum(stats, 'syn_sum', i, pieces) / self._sum(stats, 'syn_cnt', i, pieces)   # [копія, наслідок]
            valid = np.isfinite(per_copy)
            copies = valid.sum(0)
            syn = np.where(valid, per_copy, 0.0).sum(0) / copies
            # Розкид середнього по копіях — розкид однієї копії, поділений на кількість копій
            spread = (np.where(valid, per_copy - syn, 0.0) ** 2).sum(0) / np.maximum(copies - 1, 1) / copies
            sd = np.sqrt(spread + std ** 2 / cnt)
        return real, syn, sd

    #------------------------------
    # Зародження: хто йде на перевірку
    #------------------------------

    def screen(self, formulas: list, stats: dict) -> list:
        """
        Сила кожної формули на шматку зародження А і на самоперевірці Б.

        :return: [{'formula', 'score', 'measure', 'sign', 'struct_sign', 'z_struct', 'z_all', 'size_struct', 'size_all',
                   'z_struct_b', 'z_all_b', 'size_struct_b', 'size_all_b', 'spam'}],
                 measure — найсильніший наслідок на А, z_all — z усіх наслідків, size_* — величина для відбору,
                 *_b — те саме на Б, spam — причина не брати навіть в архів (не спрацювала / майже завжди), інакше None
        """
        rows = []
        for i, text in enumerate(formulas):
            row = {'formula': text, 'score': 0.0, 'measure': None, 'sign': 0, 'struct_sign': 0, 'spam': None}
            known, episodes = stats['known'][i, 0], stats['episodes'][i, 0]
            if episodes == 0:
                row['spam'] = 'не спрацювала'
            elif stats['fire'][i, 0] / known > self.COMMON:
                row['spam'] = 'майже завжди'
            else:
                zs, size_s, zc, size_c = self.strength(stats, i, 0)
                zs_b, size_s_b, zc_b, size_c_b = self.strength(stats, i, 1)
                m = int(np.argmax(np.abs(zc)))
                row.update(score=float(max(abs(zc[m]), abs(zs))), measure=self.pieces.MEASURES[m],
                           sign=int(np.sign(zc[m])), struct_sign=int(np.sign(zs)), z_struct=zs, z_all=zc,
                           size_struct=size_s, size_all=size_c,
                           z_struct_b=zs_b, z_all_b=zc_b, size_struct_b=size_s_b, size_all_b=size_c_b)
            rows.append(row)
        return rows

    def strength(self, stats: dict, i: int, piece: int) -> tuple:
        """
        Справжність і наслідки формули на одному шматку: (z справжності, її величина, z наслідків, їх величини).
        Величина — сила мінус запас на випадковість (що менше появ, то більший запас). За нею, а не за силою,
        обираються кращі: інакше перемагають часті розмиті формули з «або»
        """
        zc = self.consequence_z(stats, i, [piece])
        zs, size_s = self.structure_z(stats, i, [piece], with_size=True)
        size_c = (np.abs(zc) - self.Z_BIRTH) / np.sqrt(np.maximum(stats['ep_cnt'][i, piece], 1))
        return zs, size_s, zc, size_c

    @staticmethod
    def agrees(row: dict, kind: str, measures: list) -> float:
        "Сила на Б у той самий бік, що й на А (від'ємна — Б заперечує). kind — 'struct' або назва наслідку"
        if kind == 'struct':
            return row['struct_sign'] * row['z_struct_b']
        m = measures.index(kind)
        return float(np.sign(row['z_all'][m]) * row['z_all_b'][m])

    #------------------------------
    # Вердикт на шматках перевірки
    #------------------------------

    def judge(self, row: dict, stats: dict, i: int, tries: int, catalog, checks: list) -> dict:
        """
        Сито для однієї формули, що пройшла зародження.

        :param row: рядок із screen (формула, найсильніший наслідок, напрями)
        :param stats: вимір measure, i — номер формули в ньому
        :param tries: скільки формул перебрано за прогін (суворість порогу)
        :param catalog: Catalog — сусіди для розгладження
        :param checks: номери шматків перевірки
        :return: {'passed', 'reason', 'kind', 'checks': [...], 'fire'}
        """
        alpha = self.piece_alpha(tries, len(checks))
        z_crit = norm.isf(alpha)
        m = self.pieces.MEASURES.index(row['measure'])
        fire = self.firing(row['formula'])
        results = []
        for p in checks:
            start, end = self.pieces.bounds[p]
            results.append({'start': start, 'end': end, 'episodes': int(stats['episodes'][i, p]),
                            'z_struct': round(self.structure_z(stats, i, [p]), 3),
                            'z_cons': round(float(self.consequence_z(stats, i, [p])[m]), 3)})
        verdict = {'passed': False, 'reason': None, 'kind': None, 'checks': results, 'fire': fire, 'alpha': alpha}

        if min(r['episodes'] for r in results) < self.MIN_EPISODES:
            verdict['reason'] = 'мало даних'
            return verdict
        cons_ok = row['sign'] != 0 and all(row['sign'] * r['z_cons'] >= z_crit for r in results)
        struct_ok = row['struct_sign'] != 0 and all(row['struct_sign'] * r['z_struct'] >= z_crit for r in results)
        if not (cons_ok or struct_ok):
            verdict['reason'] = 'випадковість'
            return verdict
        verdict['kind'] = 'cons' if cons_ok else 'struct'

        # Розгладження: справжній патерн від трохи інших порогів слабшає, але не зникає
        neighbors = catalog.neighbors(row['formula'], 0)
        if neighbors:
            ns = self.measure(neighbors)
            for j in range(len(neighbors)):
                if verdict['kind'] == 'cons':
                    z = self.consequence_z(ns, j, checks)[m] * row['sign']
                else:
                    z = self.structure_z(ns, j, checks) * row['struct_sign']
                if z < self.SMOOTH_Z:
                    verdict['reason'] = 'тримається на одному числі'
                    return verdict
        verdict['passed'] = True
        return verdict

    #------------------------------
    # Де формула каже «так»
    #------------------------------

    def firing(self, formula: str) -> dict:
        "Стовпець «так» (bool) на кожному активі — для зсувів і новизни"
        f = Formula(formula)
        return {s: f.evaluate(item['candles']) == 1 for s, item in self.pieces.data.items()}

    #------------------------------
    # Новизна
    #------------------------------

    def similarity(self, a: dict, b: dict) -> float:
        "Частка спільних свічок «так» (перетин / об'єднання) по всіх активах і шматках"
        inter = union = 0
        for s, item in self.pieces.data.items():
            mask = item['pid'] >= 0
            x, y = a[s][mask], b[s][mask]
            inter += np.sum(x & y)
            union += np.sum(x | y)
        return float(inter / union) if union else 0.0

    #------------------------------
    # Поріг шматка
    #------------------------------

    def piece_alpha(self, tries: int, checks: int) -> float:
        "Поріг одного шматка: щоб випадкове «відкриття» за весь прогін мало шанс не більше ALPHA"
        return (self.ALPHA / max(2 * tries, 1)) ** (1 / max(checks, 1))
