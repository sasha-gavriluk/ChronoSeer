import numpy as np

from data.DataBaseManager import DataBaseManager
from algorithms.mosaic.Formula import evaluate_node
from core.Logger import get_logger

log = get_logger(__name__)

#==============================
# Шматки історії для мозаїки
#==============================
#
# Історія ділиться ЗА ЧАСОМ (спільно для всіх активів):
#   50% — зародження, у ньому два шматки:
#         А (шматок 0) — тут народжуються формули й підбираються пороги;
#         Б (шматок 1) — самоперевірка: система сама вирішує, чи варто добудовувати далі
#                        (довшу формулу, нове покоління подій, точніший поріг) — лише якщо
#                        добудоване тримається на Б;
#   35% — три шматки перевірки: суддя, якого зародження не бачило;
#   15% — хвіст: модуль його НЕ ЧИТАЄ взагалі, лишається для чесного вердикту наступних модулів.
#
# Для кожного активу тримаються:
#   - справжні свічки і SHUFFLES перемішаних копій (рухи свічок переставлені
#     всередині кожного шматка — ринок без порядку, але з тими самими свічками);
#   - наслідки ДО ПОДІЇ, без фіксованих горизонтів і «звичайної свічки»: від закриття свічки —
#     що станеться раніше, ціна пройде розмах цієї ж свічки вгору чи вниз (side: 1 / -1),
#     і за скільки свічок (pace, log2). Мірило — сама свічка. Наслідок не виходить за межі шматка.
#     Ті самі наслідки рахуються й у перемішаних копіях: сито порівнює з ними, бо частина наслідку —
#     проста арифметика (від великої свічки межа далі), а не пам'ять ринку.
#
# Кілька активів разом («усі») — це той самий набір шматків, просто довший.
#==============================


def crypto_symbols(timeframe: str, db_manager: DataBaseManager = None) -> list:
    "Монети, для яких у базі є свічки цього ТФ (таблиці XXXUSDT_ТФ)"
    db_manager = db_manager or DataBaseManager(use_default=True)
    tail = f'USDT_{timeframe}'
    return sorted(t[:-len(f'_{timeframe}')] for t in db_manager.get_all_tables()
                  if t.endswith(tail) and '_' not in t[:-len(tail)])


class Pieces:
    "Свічки одного таймфрейму для одного чи кількох активів, поділені на шматки"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    BIRTH = 0.50            # частка історії для зародження (А і Б разом)
    CONFIRM = 0.40          # частка зародження для самоперевірки (шматок Б)
    CHECKS = 3              # скільки шматків перевірки
    HIDDEN = 0.15           # хвіст, якого модуль не читає
    SHUFFLES = 8            # перемішаних копій на актив
    WARMUP = 200            # свічок історії перед шматком, якщо шматок не з початку (повторна перевірка архіву)
    SEED = 11

    MEASURES = ['side', 'pace']     # куди ціна пройде розмах свічки раніше, і за скільки свічок

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, symbols, timeframe: str, bounds: list = None, db_manager: DataBaseManager = None):
        """
        :param symbols: актив або список активів (назви таблиць без ТФ: 'BTCUSDT')
        :param timeframe: '15m', '1h', '4h', '1d'
        :param bounds: [(start_ms, end_ms), ...] — свої шматки (повторна перевірка архіву).
                       None — звичайний поділ: А, Б (50% разом), три шматки перевірки (35%), хвіст 15%
        """
        self.symbols = [symbols] if isinstance(symbols, str) else list(symbols)
        self.timeframe = timeframe
        self.db_manager = db_manager or DataBaseManager(use_default=True)
        self.bounds = bounds or self._default_bounds()
        self.data = {}
        for symbol in self.symbols:
            item = self._load(symbol)
            if item is not None:
                self.data[symbol] = item
        self.symbols = list(self.data)
        if not self.data:
            raise ValueError(f'Не прочитано жодних свічок {timeframe} для {symbols}')
        self._baselines()

    @property
    def scope(self) -> str:
        "Як записати набір активів у паспорт"
        return self.symbols[0] if len(self.symbols) == 1 else 'ALL:' + ','.join(self.symbols)

    @property
    def pieces(self) -> int:
        return len(self.bounds)

    def lengths(self) -> np.ndarray:
        "Скільки свічок у кожному шматку (усі активи разом)"
        return sum(np.bincount(item['pid'][item['pid'] >= 0], minlength=self.pieces) for item in self.data.values())

    def table(self, symbol: str) -> str:
        return f'{symbol}_{self.timeframe}'

    #------------------------------
    # Поділ історії
    #------------------------------

    def _default_bounds(self) -> list:
        "Межі шматків за часом по всіх активах разом"
        starts, ends = [], []
        for symbol in self.symbols:
            ts = self.db_manager.get_range(self.table(symbol), columns=['timestamp'])
            ts = ts.dropna() if ts is not None else None
            if ts is not None and len(ts):
                starts.append(int(ts['timestamp'].iloc[0]))
                ends.append(int(ts['timestamp'].iloc[-1]))
        if not starts:
            raise ValueError(f'Немає свічок {self.timeframe} для {self.symbols}')
        t0, t1 = min(starts), max(ends)
        span = t1 - t0
        cuts = [t0, t0 + span * self.BIRTH * (1 - self.CONFIRM), t0 + span * self.BIRTH]
        step = span * (1 - self.BIRTH - self.HIDDEN) / self.CHECKS
        cuts += [cuts[2] + step * (i + 1) for i in range(self.CHECKS)]
        cuts = [int(c) for c in cuts]
        return [(cuts[i], cuts[i + 1] - 1) for i in range(len(cuts) - 1)]

    @property
    def hidden_start(self) -> int:
        "З якої миті починається хвіст, якого модуль не читає"
        return self.bounds[-1][1] + 1

    #------------------------------
    # Завантаження
    #------------------------------

    def _load(self, symbol: str) -> dict | None:
        start, end = self.bounds[0][0], self.bounds[-1][1]
        # Таблиця читається повністю й ріжеться тут: у main.duckdb умова «timestamp <= X» у запиті
        # повертає не всі рядки (збій статистики DuckDB у 42 таблицях), повне читання — правильне
        df = self.db_manager.get_range(self.table(symbol), columns=['open', 'high', 'low', 'close', 'volume'])
        if df is not None:
            df = df[df['timestamp'] <= end]
            # Погані дані: рядок без часу чи цін (такі є в базі) — пропускається
            bad = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].isna().any(axis=1)
            if bad.any():
                log.warning('%s: пропущено рядків без часу чи цін: %s', self.table(symbol), int(bad.sum()))
                df = df[~bad].reset_index(drop=True)
        if df is None or not len(df):
            log.warning('Немає свічок %s', self.table(symbol))
            return None
        first = int(np.searchsorted(df['timestamp'].to_numpy(), start))
        df = df.iloc[max(0, first - self.WARMUP):].reset_index(drop=True)

        candles = {k: df[k].to_numpy(dtype='int64' if k == 'timestamp' else float)
                   for k in ('timestamp', 'open', 'high', 'low', 'close', 'volume')}
        pid = np.full(len(df), -1, dtype=np.int8)
        for i, (a, b) in enumerate(self.bounds):
            pid[(candles['timestamp'] >= a) & (candles['timestamp'] <= b)] = i

        rng = np.random.default_rng([self.SEED, sum(map(ord, symbol))])
        shuffled = [self._shuffle(candles, pid, rng) for _ in range(self.SHUFFLES)]
        return {
            'candles': candles,
            'pid': pid,
            'future': self._future(candles, pid),
            'shuffled': shuffled,
            'shuffled_future': [self._future(s, pid) for s in shuffled],
        }

    @staticmethod
    def _future(candles: dict, pid: np.ndarray) -> np.ndarray:
        """
        Наслідки (MEASURES × свічки). Від закриття свічки ціна має пройти розмах цієї свічки (h - l):
        side — куди раніше (1 вгору, -1 вниз), pace — log2 кількості свічок до цього.
        NaN — свічка без руху, не встигло до кінця шматка; side NaN — обидва боки в одній свічці
        """
        h, l, c = candles['high'], candles['low'], candles['close']
        n = len(c)
        step = h - l
        up, down = c + step, c - step
        side, pace = np.full(n, np.nan), np.full(n, np.nan)
        active = np.flatnonzero((step > 0) & (pid >= 0))
        k = 1
        while len(active):
            ahead = active + k
            keep = ahead < n
            active, ahead = active[keep], ahead[keep]
            keep = pid[ahead] == pid[active]
            active, ahead = active[keep], ahead[keep]
            hit_up, hit_down = h[ahead] >= up[active], l[ahead] <= down[active]
            done = hit_up | hit_down
            hit = active[done]
            side[hit] = np.where(hit_up[done] & hit_down[done], np.nan, np.where(hit_up[done], 1.0, -1.0))
            pace[hit] = np.log2(k)
            active = active[~done]
            k += 1
        return np.vstack([side, pace])

    @staticmethod
    def _shuffle(candles: dict, pid: np.ndarray, rng) -> dict:
        "Копія свічок, де рухи переставлено всередині кожного шматка. Час лишається на місці"
        o, h, l, c, v = (candles[k] for k in ('open', 'high', 'low', 'close', 'volume'))
        prev = np.r_[o[0], c[:-1]]
        order = np.arange(len(c))
        for p in np.unique(pid[pid >= 0]):
            idx = np.flatnonzero(pid == p)
            order[idx] = rng.permutation(idx)
        seg = np.flatnonzero(pid >= 0)
        out = {k: candles[k].copy() for k in candles}
        if not len(seg):
            return out
        moved = order[seg]
        closes = prev[seg[0]] * np.cumprod(c[moved] / prev[moved])
        prevs = np.r_[prev[seg[0]], closes[:-1]]
        out['close'][seg] = closes
        out['open'][seg] = o[moved] / prev[moved] * prevs
        out['high'][seg] = h[moved] / prev[moved] * prevs
        out['low'][seg] = l[moved] / prev[moved] * prevs
        out['volume'][seg] = v[moved]
        return out

    #------------------------------
    # Звичайна поведінка ринку (з чим порівнює сито)
    #------------------------------

    def _baselines(self):
        "Сума, сума квадратів і кількість кожного наслідку по шматках — на актив"
        for item in self.data.values():
            base = np.zeros((self.pieces, len(self.MEASURES), 3))
            for p in range(self.pieces):
                block = item['future'][:, item['pid'] == p]
                known = ~np.isnan(block)
                vals = np.where(known, block, 0.0)
                base[p, :, 0] = vals.sum(1)
                base[p, :, 1] = (vals ** 2).sum(1)
                base[p, :, 2] = known.sum(1)
            item['baseline'] = base

    def baseline(self, symbols: list = None, pieces: list = None) -> tuple:
        "Середнє і розкид наслідків (MEASURES) по вибраних активах і шматках"
        total = sum(self.data[s]['baseline'][pieces if pieces is not None else slice(None)].sum(0)
                    for s in (symbols or self.symbols))
        count = np.maximum(total[:, 2], 1)
        mean = total[:, 0] / count
        std = np.sqrt(np.maximum(total[:, 1] / count - mean ** 2, 1e-12))
        return mean, std

    #------------------------------
    # Значення на шматку
    #------------------------------

    def values(self, formula_node, piece: int = 0, caches: dict = None) -> np.ndarray:
        "Значення вузла формули на шматку piece по всіх активах разом (для порогів)"
        parts = []
        for symbol, item in self.data.items():
            cache = caches.setdefault(symbol, {}) if caches is not None else {}
            arr = np.broadcast_to(evaluate_node(formula_node, item['candles'], cache), item['pid'].shape)
            parts.append(arr[item['pid'] == piece])
        return np.concatenate(parts) if parts else np.array([])
