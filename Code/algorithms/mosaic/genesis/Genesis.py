import json
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

from algorithms.mosaic.Formula import Formula
from algorithms.mosaic import Tools
from algorithms.mosaic.genesis.Pieces import Pieces, crypto_symbols
from algorithms.mosaic.genesis.Archive import Archive
from algorithms.mosaic.genesis.Catalog import Catalog
from algorithms.mosaic.genesis.Sieve import Sieve
from data.DataBaseManager import DataBaseManager
from core.Logger import get_logger

log = get_logger(__name__)

#==============================
# Зародження патернів мозаїки
#==============================
#
# Система нічого не знає про ринок. Вона:
#   1. складає прості формули з поточної й попередньої свічки (покоління 0);
#   2. кращі формули стають ПОДІЯМИ: з них будується наступне покоління —
#      вікна й значення від останньої появи події (max(h, F), at(c, F), ago(F)...);
#   3. добудовує кращі через «і» / «або» в довші формули;
#   4. уточнює кращі: точніший поріг, інша подія;
#   5. сито вирішує: мозаїка чи архів. Паспорт пишеться в базу (Archive).
#
# САМОБАЛАНС. Скільки поколінь подій, якої довжини формули й наскільки точні пороги —
# система вирішує сама, без чисел від людини. Будує на шматку А, а далі йде лише тоді,
# коли крок дав щось НОВЕ, що тримається на шматку Б:
#   - наступне покоління подій / довша формула — поки крок дає НЕ МЕНШЕ нових патернів, ніж
#     попередній: новий — серед кращих, пройшов би перевірку на Б і спрацьовує не там, де вже
#     знайдені (довша формула ще й краща на Б за свої частини). Віддача падає — система зупиняється;
#   - точніший поріг чи інша подія — якщо краще на А і не гірше на Б.
# Перевірочні шматки й хвіст при цьому не чіпаються. SAFETY — лише запобіжник від зависання.
#
# Поріг сита залежить від кількості спроб, тому спершу народжується все, потім суд.
#
# ЗАПУСК (з папки Code):
#   python -m algorithms.mosaic.genesis.Genesis 15m BTCUSDT        — один актив
#   python -m algorithms.mosaic.genesis.Genesis 15m ALL            — усі монети разом
#   python -m algorithms.mosaic.genesis.Genesis 15m ALL --revive   — повторна перевірка архіву
#   python -m algorithms.mosaic.genesis.Genesis 15m ALL --tools    — готові інструменти (Tools.SIGNALS) через сито
#==============================


class Genesis:
    "Зародження: формули рівнями → сито → мозаїка або архів"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    SHORTLIST = 40          # на перевірку — стільки кращих з кожного виду (справжність і кожен наслідок)
    BEST = 30               # кращі, що добудовуються в довші формули
    SIMPLE = 60             # прості формули, якими добудовують
    EVENTS = 4              # скільки кращих формул покоління стають подіями наступного
    MUTATE = 30             # стільки кращих уточнюються
    SAFETY = 12             # запобіжник: найбільше поколінь, довжина формули й кіл уточнення
    LOOKAHEAD_BARS = 800    # свічок для тесту обрізання

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, symbols, timeframe: str, db_manager: DataBaseManager = None):
        self.db_manager = db_manager or DataBaseManager(use_default=True)
        self.timeframe = timeframe
        self.pieces = Pieces(symbols, timeframe, db_manager=self.db_manager)
        self.catalog = Catalog(self.pieces)
        self.sieve = Sieve(self.pieces)
        self.archive = Archive(self.db_manager)
        self.kinds = ['struct'] + list(self.pieces.MEASURES)
        self.checks = list(range(2, self.pieces.pieces))   # 0 — А, 1 — Б
        self.batches = []       # [(формули, вимір, рядки screen)]
        self.mosaic = []        # [(номер, стовпець «так»)] — для новизни
        self.balance = {}       # що система вибрала сама: покоління, довжина, кола уточнення
        self.found = []         # стовпці «так» нових патернів, що трималися на Б, — для самобалансу

    #------------------------------
    # Головний прогін
    #------------------------------

    def run(self) -> dict:
        "Повний прогін: зародження, суд, запис паспортів. Повертає підсумок"
        started = time.time()
        self._load_mosaic()

        rows = self._birth(self.catalog.level_one(), 'покоління 0')
        gained = self._novel(rows, 'покоління 0')
        events, generation = [], 0
        while generation < self.SAFETY:
            new = [e for e in self._best(rows, 3 * self.EVENTS) if e not in events][:self.EVENTS]
            if not new:
                break
            title = f'покоління {generation + 1}'
            rows = self._birth(self.catalog.with_events(new), f'{title} (події: {len(new)})')
            events += new
            generation += 1
            gained, before = self._novel(rows, title), gained
            if gained < max(before, 1):
                break
        self.balance['покоління'] = generation

        everything = self._rows()
        simple = self._best([r for r in everything if Formula(r['formula']).comparisons() == 1], self.SIMPLE)
        best, length, gained = self._best(everything, self.BEST), 1, 1
        while length < self.SAFETY:
            title = f'довжина {length + 1}'
            rows = self._birth(Catalog.combine(best, simple, length + 1), title)
            gained, before = self._novel(rows, title, combos=True), gained
            if not gained:
                break
            best, length = self._best(rows, self.BEST), length + 1
            if gained < before:
                break
        self.balance['довжина'] = length

        self.balance['уточнень'] = self._refine(events)
        summary = self._judge()
        summary['balance'] = self.balance
        summary['seconds'] = round(time.time() - started)
        log.info('Мозаїка %s %s: %s', self.pieces.scope, self.timeframe, summary)
        return summary

    #------------------------------
    # Готові інструменти через сито
    #------------------------------

    def tools(self, signals: list = None) -> dict:
        """
        Сигнали інструментів (Tools.SIGNALS) — як патерни: той самий вимір, суд і паспорт, без добудови й уточнення.
        Судиться кожен сигнал, а не лише кращі: список не народжений перебором, а готовий
        """
        started = time.time()
        self._load_mosaic()
        rows = self._birth(signals or Tools.SIGNALS, 'інструменти')
        b = len(self.batches) - 1
        summary = self._judge([(b, i, r) for i, r in enumerate(rows) if r['spam'] is None])
        summary['spam'] = {r['formula']: r['spam'] for r in rows if r['spam'] is not None}
        summary['seconds'] = round(time.time() - started)
        log.info('Інструменти %s %s: %s', self.pieces.scope, self.timeframe, summary)
        return summary

    #------------------------------
    # Зародження однієї партії
    #------------------------------

    def _birth(self, formulas: list, title: str) -> list:
        "Вимір партії на всіх шматках і сила на А та Б"
        known = {f for batch, _s, _r in self.batches for f in batch}
        formulas = [f for f in formulas if f not in known and Formula(f).comparisons() <= self.SAFETY]
        if not formulas:
            return []
        t0 = time.time()
        stats = self.sieve.measure(formulas)
        rows = self.sieve.screen(formulas, stats)
        self.batches.append((formulas, stats, rows))
        strong = sum(r['score'] >= self.sieve.Z_BIRTH for r in rows)
        log.info('%s: %s формул, сильних на А %s, %.0f с', title, len(formulas), strong, time.time() - t0)
        return rows

    def _rows(self) -> list:
        return [r for _f, _s, rows in self.batches for r in rows]

    def _key(self, kind: str, piece: str = ''):
        "Величина рядка для виду: справжність або наслідок; piece '_b' — на Б"
        if kind == 'struct':
            return lambda r: r['size_struct' + piece]
        m = self.pieces.MEASURES.index(kind)
        return lambda r: r['size_all' + piece][m]

    def _usable(self, row: dict, kind: str) -> bool:
        "Сильна на А, і Б не заперечує (той самий бік)"
        return (row['spam'] is None and row['score'] >= self.sieve.Z_BIRTH and self._key(kind)(row) > 0
                and self.sieve.agrees(row, kind, self.pieces.MEASURES) > 0)

    def _best(self, rows: list, n: int) -> list:
        "n кращих формул за величиною на А, порівну з кожного виду, щоб справжність не затулила наслідки"
        picked = []
        per_kind = max(1, n // len(self.kinds))
        for kind in self.kinds:
            key = self._key(kind)
            got = 0
            for r in sorted((r for r in rows if self._usable(r, kind)), key=key, reverse=True):
                if got >= per_kind:
                    break
                if r['formula'] not in picked:
                    picked.append(r['formula'])
                    got += 1
        return picked

    #------------------------------
    # Самобаланс: чи варто йти далі
    #------------------------------

    def _novel(self, rows: list, title: str, combos: bool = False) -> int:
        """
        Скільки НОВИХ патернів дала партія. З кращих на А (як їх обрав би відбір) рахуються ті, що
        пройшли б перевірку на Б з поправкою на всі спроби прогону і спрацьовують не там, де вже знайдені.
        Довша формула ще має бути на Б кращою за обидві свої частини
        """
        tries = sum(len(f) for f, _s, _r in self.batches)
        z_crit = norm.isf(self.sieve.piece_alpha(tries, 1))
        by_text = {r['formula']: r for r in self._rows()}
        found = 0
        for kind in self.kinds:
            top = sorted((r for r in rows if self._usable(r, kind)), key=self._key(kind), reverse=True)
            for r in top[:self.SHORTLIST // len(self.kinds)]:
                if self.sieve.agrees(r, kind, self.pieces.MEASURES) < z_crit:
                    continue
                if combos and not self._adds(r, self._key(kind, '_b'), by_text):
                    continue
                fire = self.sieve.firing(r['formula'])
                if any(self.sieve.similarity(fire, other) >= self.sieve.SIMILAR for other in self.found):
                    continue
                self.found.append(fire)
                found += 1
        log.info('%s: нових патернів на Б %s', title, found)
        return found

    def _refine(self, events: list) -> int:
        """
        Уточнення кращих: поріг ×0.5 / ×2 (і далі від нового), подія — інша з відомих.
        Від кожної формули лишається одна, найкраща видозміна — якщо на А вона сильніша, а на Б не слабша;
        її уточнюють далі, поки покращення є. Повертає, скільки кіл знадобилось
        """
        by_text = {r['formula']: r for r in self._rows()}
        current = [(f, kind) for kind in self.kinds
                   for f in self._best([r for r in by_text.values() if self._usable(r, kind)], self.MUTATE)[:self.MUTATE // len(self.kinds)]]
        rounds = 0
        while current and rounds < self.SAFETY:
            children = {m: (f, kind) for f, kind in current for m in self.catalog.mutations(f, events)}
            rows = self._birth(list(children), f'уточнення {rounds + 1}')
            rounds += 1
            better = {}
            for r in rows:
                parent, kind = children[r['formula']]
                p, key = by_text[parent], self._key(kind)
                if (self._usable(r, kind) and key(r) > key(p) and self._key(kind, '_b')(r) >= self._key(kind, '_b')(p)
                        and (parent not in better or key(r) > key(by_text[better[parent][0]]))):
                    better[parent] = (r['formula'], kind)
                by_text[r['formula']] = r
            current = list(better.values())
        return rounds

    #------------------------------
    # Суд: усе народжене — через сито
    #------------------------------

    def _shortlist(self) -> list:
        """
        На перевірку — SHORTLIST кращих з кожного виду (вид визначає, який наслідок перевіряється).
        Місця діляться між довжинами формул за тим, скільки кожна довжина дала формул, яких Б не заперечує:
        порожня довжина місць не забирає. Кращі — серед тих, кому на шматках перевірки вистачить появ.
        Формула, що спрацьовує майже там само, де вже взята, місця не забирає: це той самий патерн іншими числами.
        Рідкісні змагаються окремо і в меншій кількості: вони йдуть в архів «мало даних» і чекають нових свічок
        """
        lengths = self.pieces.lengths()
        per_check = min(lengths[2:]) / max(lengths[0], 1)
        items = [(b, i, r) for b, (_f, _s, rows) in enumerate(self.batches) for i, r in enumerate(rows)]
        # Очікуваних появ на шматок — із запасом удвічі: появи розкидані нерівно, а судить найбідніший шматок
        enough = lambda it: self.batches[it[0]][1]['episodes'][it[1], 0] * per_check >= 2 * self.sieve.MIN_EPISODES
        by_text = {r['formula']: r for r in self._rows()}
        size = {}
        picked = {}
        taken = []          # стовпці «так» уже взятих
        # Спершу наслідки, справжність — останньою: її сито перевіряє завжди,
        # а наслідок — лише той, під яким формулу обрано. Обрана двічі лишається з першим
        for kind in list(self.pieces.MEASURES) + ['struct']:
            key = self._key(kind)
            good = sorted((it for it in items if self._usable(it[2], kind) and self._adds(it[2], key, by_text)),
                          key=lambda it: key(it[2]), reverse=True)
            for it in good:
                size.setdefault(it[2]['formula'], Formula(it[2]['formula']).comparisons())
            chosen = []
            for level, count in pd.Series([size[it[2]['formula']] for it in good], dtype=int).value_counts().sort_index().items():
                quota = max(1, round(self.SHORTLIST * count / len(good)))
                same = [it for it in good if size[it[2]['formula']] == level]
                chosen += self._diverse([it for it in same if enough(it)], quota, taken)
                chosen += self._diverse([it for it in same if not enough(it)], max(1, quota // 4), taken)
            for b, i, r in chosen:
                if r['formula'] in picked:
                    continue
                row = dict(r)
                if kind != 'struct':
                    m = self.pieces.MEASURES.index(kind)
                    row['measure'] = kind
                    row['sign'] = int(np.sign(r['z_all'][m]))
                picked[r['formula']] = (b, i, row)
        # Простіші — першими: при копіях лишається простіша
        return sorted(picked.values(), key=lambda it: (Formula(it[2]['formula']).comparisons(), -it[2]['score']))

    def _diverse(self, items: list, n: int, taken: list) -> list:
        "До n кращих з items, що спрацьовують не там, де вже взяті (taken поповнюється). Переглядається не більше 10 × n"
        out = []
        for it in items[:10 * n]:
            if len(out) >= n:
                break
            fire = self.sieve.firing(it[2]['formula'])
            if any(self.sieve.similarity(fire, other) >= self.sieve.SIMILAR for other in taken):
                continue
            taken.append(fire)
            out.append(it)
        return out

    @staticmethod
    def _adds(row: dict, key, by_text: dict) -> bool:
        "З'єднання через «і» / «або» має бути кращим за обидві свої частини, інакше воно нічого не додає"
        tree = Formula(row['formula']).tree
        if tree.kind not in ('and', 'or'):
            return True
        for part in tree.args:
            other = by_text.get(part.text)
            if other is not None and other['spam'] is None and key(other) >= key(row):
                return False
        return True

    def _judge(self, items: list = None) -> dict:
        "Суд над items [(партія, номер, рядок)] — за замовчуванням над кращими (_shortlist)"
        tries = sum(len(f) for f, _s, _r in self.batches)
        already = self.archive.known(self.timeframe, self.pieces.scope)
        passports = []
        next_id = self.archive.next_id()
        for b, i, row in (self._shortlist() if items is None else items):
            if row['formula'] in already:
                continue
            stats = self.batches[b][1]
            verdict = self.sieve.judge(row, stats, i, tries, self.catalog, self.checks)
            passport = self._passport(row, stats, i, verdict, tries)
            passport['id'] = next_id + len(passports)
            if passport['status'] == Archive.MOSAIC:
                self.mosaic.append((passport['id'], verdict['fire']))
            passports.append(passport)
        self.archive.add(passports)

        summary = {'scope': self.pieces.scope, 'timeframe': self.timeframe, 'tries': tries,
                   'judged': len(passports), 'mosaic': sum(p['status'] == Archive.MOSAIC for p in passports)}
        reasons = pd.Series([p['reason'] for p in passports if p['reason']]).value_counts().to_dict()
        summary['archive'] = reasons
        return summary

    #------------------------------
    # Паспорт
    #------------------------------

    def _passport(self, row: dict, stats: dict, i: int, verdict: dict, tries: int) -> dict:
        m = self.pieces.MEASURES.index(row['measure'])
        status, reason, original = Archive.ARCHIVE, verdict['reason'], None
        if verdict['passed']:
            if not self._honest(row['formula']):
                status, reason = Archive.FOREVER, 'підглядає'
            else:
                original = self._copy_of(verdict['fire'])
                if original is not None:
                    status, reason = Archive.FOREVER, 'копія'
                else:
                    status = Archive.MOSAIC
        passport = {
            'formula': row['formula'],
            'level': Formula(row['formula']).comparisons(),
            'scope': self.pieces.scope,
            'timeframe': self.timeframe,
            'birth_start': self.pieces.bounds[0][0],
            'birth_end': self.pieces.bounds[1][1],
            'checks': verdict['checks'],
            'episodes': int(stats['episodes'][i].sum()),
            'kind': verdict['kind'],
            'measure': row['measure'],
            'direction': row['sign'],
            'struct_dir': row['struct_sign'],
            'reality': round(self.sieve.structure_z(stats, i, self.checks), 3),
            'consequence': round(self.sieve.effect(stats, i, m, self.checks), 4),
            'per_asset': self._per_asset(verdict['fire'], m, row['formula']) if len(self.pieces.symbols) > 1 else None,
            'status': status,
            'reason': reason,
            'original_id': original,
            'tries': tries,
            'checked_until': self.pieces.bounds[-1][1],
        }
        return passport

    def _per_asset(self, fire: dict, m: int, formula: str) -> dict:
        "Наслідок понад перемішаний ринок і кількість появ на шматках перевірки — окремо по кожному активу"
        f = Formula(formula)
        out = {}
        for s, item in self.pieces.data.items():
            mask = np.isin(item['pid'], self.checks)
            means, episodes = [], 0
            runs = [(fire[s], item['future'])] + [(f.evaluate(c) == 1, fu) for c, fu in zip(item['shuffled'], item['shuffled_future'])]
            for fired, future in runs:
                x = fired & mask
                starts = x & ~np.r_[False, x[:-1]]
                values = future[m][starts]
                values = values[~np.isnan(values)]
                means.append(values.mean() if len(values) else np.nan)
                episodes = episodes or int(starts.sum())
            syn = [x for x in means[1:] if not np.isnan(x)]
            known = not np.isnan(means[0]) and syn
            out[s] = {'episodes': episodes, 'consequence': round(float(means[0] - np.mean(syn)), 4) if known else None}
        return out

    #------------------------------
    # Підглядання і новизна
    #------------------------------

    def _honest(self, formula: str) -> bool:
        "Тест обрізання на справжніх свічках шматка зародження"
        from core.LookaheadTest import LookaheadTest
        item = next(iter(self.pieces.data.values()))
        idx = np.flatnonzero(item['pid'] == 0)[-self.LOOKAHEAD_BARS:]
        data = pd.DataFrame({k: v[idx] for k, v in item['candles'].items()})
        f = Formula(formula)
        result = LookaheadTest.check(lambda d: pd.DataFrame({'f': f.evaluate(d)}), data)
        return result['honest']

    def _copy_of(self, fire: dict):
        "Номер патерна мозаїки, з яким ця формула спрацьовує майже в тих самих місцях, або None"
        for pattern_id, other in self.mosaic:
            if self.sieve.similarity(fire, other) >= self.sieve.SIMILAR:
                return pattern_id
        return None

    def _load_mosaic(self):
        "Уже підтверджені патерни цього набору й ТФ — щоб не записати їх удруге іншими словами"
        df = self.archive.get(self.timeframe, self.pieces.scope, Archive.MOSAIC)
        for _, p in df.iterrows():
            self.mosaic.append((int(p['id']), self.sieve.firing(p['formula'])))

    #------------------------------
    # Повторна перевірка архіву на нових даних
    #------------------------------

    def revive(self) -> dict:
        """
        Архівні патерни (причини Sieve.REVIVABLE) перевіряються лише на даних, яких вони ще не бачили:
        від checked_until до початку прихованого хвоста. Вирішують тільки нові дані
        """
        df = self.archive.get(self.timeframe, self.pieces.scope, Archive.ARCHIVE)
        df = df[df['reason'].isin(Sieve.REVIVABLE) & (df['checked_until'] < self.pieces.bounds[-1][1])]
        # Паспорти старих наслідків (до 05.11.2026: dir_*, range_*) теперішнє сито не міряє
        old = ~df['measure'].isin(self.pieces.MEASURES)
        if old.any():
            log.info('Архів %s %s: пропущено паспортів зі старими наслідками: %s', self.pieces.scope, self.timeframe, int(old.sum()))
            df = df[~old]
        summary = {'scope': self.pieces.scope, 'timeframe': self.timeframe, 'candidates': len(df), 'revived': 0, 'waiting': 0}
        self._load_mosaic()
        for until, group in df.groupby('checked_until'):
            new = Pieces(self.pieces.symbols, self.timeframe, bounds=[(int(until) + 1, self.pieces.bounds[-1][1])],
                         db_manager=self.db_manager)
            sieve, catalog = Sieve(new), Catalog(new)
            formulas = list(group['formula'])
            stats = sieve.measure(formulas)
            for i, (_, p) in enumerate(group.iterrows()):
                if stats['episodes'][i, 0] < Sieve.MIN_EPISODES:
                    summary['waiting'] += 1
                    continue
                row = {'formula': p['formula'], 'measure': p['measure'],
                       'sign': int(p['direction']), 'struct_sign': int(p['struct_dir'])}
                verdict = sieve.judge(row, stats, i, len(group), catalog, [0])
                checks = (json.loads(p['checks']) if p['checks'] else []) + verdict['checks']
                values = {'checks': checks, 'checked_until': new.bounds[-1][1], 'reason': verdict['reason']}
                if verdict['passed'] and self._honest(p['formula']):
                    original = self._copy_of(self.sieve.firing(p['formula']))
                    if original is None:
                        values.update(status=Archive.MOSAIC, reason=None, kind=verdict['kind'])
                        summary['revived'] += 1
                    else:
                        values.update(status=Archive.FOREVER, reason='копія', original_id=original)
                self.archive.update(int(p['id']), **values)
        log.info('Архів %s %s: %s', self.pieces.scope, self.timeframe, summary)
        return summary

    #------------------------------
    # Оркестратор фабрики («оновлення мозку»)
    #------------------------------

    VALID_MODES = ('run', 'tools', 'revive')

    @classmethod
    def process_data(
        cls,
        symbols=None,
        timeframe: str = None,
        mode=None,
        signals: list = None,
        db_manager: DataBaseManager = None,
    ) -> dict:
        """
        Єдиний програмний вхід до фабрики Мозаїки для «днів оновлення мозку».

        :param symbols: 'ALL', назва одного активу ('BTCUSDT') або список активів
        :param timeframe: таймфрейм ('15m', '1h', '4h', '1d')
        :param mode: 'run' | 'tools' | 'revive' або список режимів по черзі (напр. ['revive', 'run'])
        :param signals: власний список сигналів для режиму 'tools' (None — Tools.SIGNALS)
        :param db_manager: менеджер БД (None — основна база за замовчуванням)
        :return: {'summaries': {...}, 'succeeded': int, 'facts': [...], 'error': [...]}
        """
        facts = []
        errors = []
        summaries = {}
        succeeded = 0

        if not isinstance(timeframe, str) or not timeframe.strip():
            return {
                'summaries': summaries,
                'succeeded': 0,
                'facts': facts,
                'error': [{'genesis': 'timeframe', 'message': 'не вказано timeframe для фабрики Мозаїки'}],
            }

        if mode is None:
            return {
                'summaries': summaries,
                'succeeded': 0,
                'facts': facts,
                'error': [{'genesis': 'mode', 'message': "не вказано режим фабрики (mode: 'run', 'tools' або 'revive')"}],
            }

        modes = [mode] if isinstance(mode, str) else list(mode) if isinstance(mode, (list, tuple)) else None
        if not modes:
            return {
                'summaries': summaries,
                'succeeded': 0,
                'facts': facts,
                'error': [{'genesis': 'mode', 'message': 'mode має бути непорожнім рядком або списком режимів'}],
            }

        db = db_manager or DataBaseManager(use_default=True)
        resolved_symbols = symbols if symbols is not None else 'ALL'
        if resolved_symbols == 'ALL' or resolved_symbols == ['ALL']:
            resolved_symbols = crypto_symbols(timeframe, db_manager=db)
            if not resolved_symbols:
                return {
                    'summaries': summaries,
                    'succeeded': 0,
                    'facts': facts,
                    'error': [{'genesis': 'symbols', 'message': f'у базі не знайдено таблиць активів для ТФ {timeframe}'}],
                }

        for current_mode in modes:
            if current_mode not in cls.VALID_MODES:
                errors.append({
                    'genesis': str(current_mode),
                    'message': f"невідомий режим фабрики '{current_mode}' (допустимі: {', '.join(cls.VALID_MODES)})",
                })
                continue

            try:
                engine = cls(resolved_symbols, timeframe, db_manager=db)
                if current_mode == 'run':
                    summary = engine.run()
                elif current_mode == 'tools':
                    summary = engine.tools(signals=signals)
                else:
                    summary = engine.revive()

                summaries[current_mode] = summary
                facts.append({'mode': current_mode, **summary})
                succeeded += 1
            except Exception as e:
                errors.append({
                    'genesis': current_mode,
                    'message': f'{type(e).__name__}: {e}',
                })

        return {
            'summaries': summaries,
            'succeeded': succeeded,
            'facts': facts,
            'error': errors,
        }


if __name__ == '__main__':
    tf = sys.argv[1] if len(sys.argv) > 1 else '15m'
    names = [a for a in sys.argv[2:] if not a.startswith('--')] or ['ALL']
    symbols = crypto_symbols(tf) if names == ['ALL'] else names
    genesis = Genesis(symbols, tf)
    print(genesis.revive() if '--revive' in sys.argv else genesis.tools() if '--tools' in sys.argv else genesis.run())
