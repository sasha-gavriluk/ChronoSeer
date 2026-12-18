import re
import numpy as np
import pandas as pd

from algorithms.mosaic import Tools

#==============================
# Мова формул мозаїки
#==============================
#
# Формула — питання до кожної свічки, відповідь «так» (1), «ні» (0) або «невідомо» (NaN).
# Текст формули — єдиний запис патерна: його друкує зародження, його зберігає паспорт,
# з нього ж рахується стовпець. Читає текст власний розбирач, не Python (eval немає).
#
# Цеглинки:
#   o h l c v            — відкриття, максимум, мінімум, закриття, обсяг
#   hour dow             — година (UTC) і день тижня (0 — понеділок)
#   c[2]                 — зсув назад на 2 свічки. Зсуву вперед у мові немає
#   max(x, N) min(x, N) mean(x, N) — за N свічок назад, поточна включно
#   max(x, y) min(x, y)  — більше / менше з двох (другий аргумент не ціле число)
#   count(умова, N)      — скільки з останніх N свічок сказали «так»
#   abs(x)  + - * /  > < >= <= =  і або не
#   RSI_14 SMA_20 Hammer BOS ... — стовпці готових інструментів (Tools.COLUMNS), зі зсувом теж: BOS[1]
#
# Вікна від подій (подія F — будь-яка умова; її поява — свічка, де F стало «так»):
#   max(x, F) min(x, F) mean(x, F) count(умова, F) — від останньої появи F до поточної свічки
#   at(x, F)             — значення x на свічці останньої появи F
#   ago(F)               — скільки свічок минуло від останньої появи F (0 — поява зараз)
#   Довжину вікна задає ринок: де F з'являється часто — вікно коротке, де рідко — довге.
#
# Невідомо: перші свічки, де вікну бракує історії, ділення на нуль (свічка без руху).
# Невідоме в будь-якій частині робить невідомою всю відповідь.
#==============================

NAMES = {'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'}
TIME_NAMES = ('hour', 'dow')
FUNCS = ('max', 'min', 'mean', 'count', 'abs', 'at', 'ago')
EVENT_FUNCS = ('max', 'min', 'mean', 'count', 'at', 'ago')
CMP = ('>=', '<=', '>', '<', '=')
LOGIC = {'і': 'and', 'або': 'or', 'не': 'not'}

_TOKEN = re.compile(r'\s*(?:(\d+\.?\d*(?:e[-+]?\d+)?)|([A-Za-zА-Яа-яІіЇїЄєҐґ_][A-Za-zА-Яа-яІіЇїЄєҐґ_0-9]*)|(>=|<=|[-+*/()\[\],<>=]))')

# Сила зв'язку: що більше, то тісніше (для друку дужок)
_PRIORITY = {'or': 1, 'and': 2, 'not': 3, 'cmp': 4, '+': 5, '-': 5, '*': 6, '/': 6, 'neg': 7}


def format_number(value: float) -> str:
    "Число для тексту формули: 4 значущі цифри"
    text = f'{value:.4g}'
    return '0' if text == '-0' else text


class Node:
    "Вузол дерева формули. text — канонічний текст вузла (ключ кешу)"

    __slots__ = ('kind', 'op', 'args', 'value', 'text', 'pure')

    def __init__(self, kind: str, op=None, args=(), value=None):
        self.kind = kind        # num, name, call, bin, neg, cmp, and, or, not
        self.op = op            # назва цеглинки, функції або оператора
        self.args = tuple(args)
        self.value = value      # число; для name — зсув; для call з вікном — N
        self.text = _print(self)
        # «Чисте» значення — без порогів і умов: лише такі кешуються (порогів тисячі, значень — сотні).
        # Подія у вікні не робить значення нечистим: подій мало, і кожна теж кешується
        values = self.args[:-1] if self.has_event else self.args
        self.pure = kind not in ('num', 'cmp', 'and', 'or', 'not') and all(a.pure for a in values)

    @property
    def has_event(self) -> bool:
        "Вузол — вікно від події: останній аргумент — умова"
        return (self.kind == 'call' and self.op in EVENT_FUNCS and self.value is None
                and bool(self.args) and self.args[-1].is_condition and (self.op != 'count' or len(self.args) == 2))

    @property
    def is_condition(self) -> bool:
        return self.kind in ('cmp', 'and', 'or', 'not')


#------------------------------
# Друк
#------------------------------

def _priority(node: Node) -> int:
    if node.kind in ('bin',):
        return _PRIORITY[node.op]
    return _PRIORITY.get(node.kind, 9)


def _wrap(node: Node, text: str, parent_priority: int, right: bool = False) -> str:
    p = _priority(node)
    if p < parent_priority or (right and p == parent_priority and parent_priority in (5, 6)):
        return f'({text})'
    return text


def _print(node: Node, subs: dict = None) -> str:
    "Канонічний текст вузла. subs — {id(вузла): вузол-заміна} для видозмін"
    if subs and id(node) in subs:
        return _print(subs[id(node)], subs)
    k = node.kind
    if k == 'num':
        return format_number(node.value)
    if k == 'name':
        return node.op if not node.value else f'{node.op}[{node.value}]'
    if k == 'call':
        args = [_print(a, subs) for a in node.args]
        if node.value is not None:
            args.append(str(node.value))
        return f"{node.op}({', '.join(args)})"
    if k == 'neg':
        return '-' + _wrap(node.args[0], _print(node.args[0], subs), 7)
    if k == 'not':
        return 'не ' + _wrap(node.args[0], _print(node.args[0], subs), 3)
    word = {'bin': node.op, 'cmp': node.op, 'and': 'і', 'or': 'або'}[k]
    p = _priority(node)
    left = _wrap(node.args[0], _print(node.args[0], subs), p)
    right = _wrap(node.args[1], _print(node.args[1], subs), p, right=True)
    return f'{left} {word} {right}'


#------------------------------
# Розбір тексту
#------------------------------

class _Parser:
    "Розбирач за граматикою: або -> і -> не -> порівняння -> +- -> */ -> мінус -> цеглинка"

    def __init__(self, text: str):
        self.tokens = []
        pos = 0
        text = text.strip()
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m or m.end() == pos:
                raise ValueError(f'Незрозумілий символ у формулі: {text[pos:pos + 10]!r}')
            num, word, sym = m.groups()
            self.tokens.append(('num', float(num)) if num else ('word', word) if word else ('sym', sym))
            pos = m.end()
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def take(self, expected=None):
        tok = self.peek()
        if tok[0] is None or (expected is not None and tok[1] != expected):
            raise ValueError(f'Очікувалось {expected!r}, а є {tok[1]!r}')
        self.i += 1
        return tok

    def parse(self) -> Node:
        node = self.logic_or()
        if self.peek()[0] is not None:
            raise ValueError(f'Зайве в кінці формули: {self.peek()[1]!r}')
        return node

    def logic_or(self):
        node = self.logic_and()
        while self.peek() == ('word', 'або'):
            self.take()
            node = Node('or', args=(node, self.logic_and()))
        return node

    def logic_and(self):
        node = self.logic_not()
        while self.peek() == ('word', 'і'):
            self.take()
            node = Node('and', args=(node, self.logic_not()))
        return node

    def logic_not(self):
        if self.peek() == ('word', 'не'):
            self.take()
            return Node('not', args=(self.logic_not(),))
        return self.compare()

    def compare(self):
        node = self.sum()
        tok = self.peek()
        if tok[0] == 'sym' and tok[1] in CMP:
            self.take()
            node = Node('cmp', tok[1], (node, self.sum()))
        return node

    def sum(self):
        node = self.product()
        while self.peek()[0] == 'sym' and self.peek()[1] in '+-':
            op = self.take()[1]
            node = Node('bin', op, (node, self.product()))
        return node

    def product(self):
        node = self.unary()
        while self.peek()[0] == 'sym' and self.peek()[1] in '*/':
            op = self.take()[1]
            node = Node('bin', op, (node, self.unary()))
        return node

    def unary(self):
        if self.peek() == ('sym', '-'):
            self.take()
            inner = self.unary()
            if inner.kind == 'num':
                return Node('num', value=-inner.value)
            return Node('neg', args=(inner,))
        return self.atom()

    def atom(self):
        kind, val = self.take()
        if kind == 'num':
            return Node('num', value=val)
        if kind == 'sym' and val == '(':
            node = self.logic_or()
            self.take(')')
            return node
        if kind == 'word' and (val in NAMES or val in TIME_NAMES or Tools.has(val)):
            shift = 0
            if self.peek() == ('sym', '['):
                self.take()
                shift = self._whole(self.take()[1], 'Зсув')
                self.take(']')
            return Node('name', val, value=shift)
        if kind == 'word' and val in FUNCS:
            return self.call(val)
        raise ValueError(f'Невідома цеглинка: {val!r}')

    def call(self, func: str):
        self.take('(')
        args = [self.logic_or()]
        window = None
        while self.peek() == ('sym', ','):
            self.take()
            tok = self.peek()
            nxt = self.tokens[self.i + 1] if self.i + 1 < len(self.tokens) else (None, None)
            if tok[0] == 'num' and nxt == ('sym', ')') and func != 'abs':
                window = self._whole(self.take()[1], 'Вікно')
                if window < 1:
                    raise ValueError('Вікно має бути від 1')
            else:
                args.append(self.logic_or())
        self.take(')')
        event = window is None and len(args) >= 2 and args[-1].is_condition
        if func == 'abs' and (len(args) != 1 or window is not None):
            raise ValueError('abs(x) — один аргумент')
        if func in ('mean', 'count') and not (len(args) == 1 and window is not None or len(args) == 2 and event):
            raise ValueError(f'{func}(x, N) або {func}(x, подія) — потрібне вікно')
        if func in ('max', 'min') and len(args) + (window is not None) != 2:
            raise ValueError(f'{func}(x, N), {func}(x, y) або {func}(x, подія)')
        if func == 'count' and not args[0].is_condition:
            raise ValueError('count рахує лише умову')
        if func == 'at' and not (len(args) == 2 and event and not args[0].is_condition):
            raise ValueError('at(x, подія)')
        if func == 'ago' and not (len(args) == 1 and window is None and args[0].is_condition):
            raise ValueError('ago(подія)')
        if func in ('max', 'min', 'mean', 'at') and args[0].is_condition:
            raise ValueError(f'{func} рахує значення, а не умову')
        return Node('call', func, args, value=window)

    @staticmethod
    def _whole(value, what: str) -> int:
        if not isinstance(value, float) or value != int(value) or value < 0:
            raise ValueError(f'{what} — ціле число від 0')
        return int(value)


#------------------------------
# Обчислення
#------------------------------

def _shift(arr: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return arr
    out = np.full(len(arr), np.nan)
    if k < len(arr):
        out[k:] = arr[:-k]
    return out


def _rolling(arr: np.ndarray, window: int, how: str) -> np.ndarray:
    roll = pd.Series(arr).rolling(window, min_periods=window)
    return getattr(roll, {'count': 'sum'}.get(how, how))().to_numpy(copy=True)


def _event_last(event: np.ndarray) -> np.ndarray:
    "Номер свічки останньої появи події (свічка, де умова стала «так»); -1 — ще не було"
    on = event == 1
    start = on & ~np.r_[False, on[:-1]]
    return np.maximum.accumulate(np.where(start, np.arange(len(on)), -1))


def _since(arr: np.ndarray, last: np.ndarray, how: str) -> np.ndarray:
    "max / min / mean / count від останньої появи події до поточної свічки включно"
    groups = pd.Series(arr).groupby(last)
    if how == 'max':
        out = groups.cummax()
    elif how == 'min':
        out = groups.cummin()
    else:
        total = groups.cumsum()
        out = total / (groups.cumcount() + 1) if how == 'mean' else total
    out = out.to_numpy(dtype=float, copy=True)
    out[last < 0] = np.nan
    return out


def _column(candles, name: str, cache: dict) -> np.ndarray:
    if Tools.has(name):
        return Tools.column(candles, name, cache)
    if name in TIME_NAMES:
        ts = np.asarray(candles['timestamp'], dtype='int64')
        if name == 'hour':
            return ((ts // 3_600_000) % 24).astype(float)
        return (((ts // 86_400_000) + 3) % 7).astype(float)   # 01.01.1970 — четвер
    return np.asarray(candles[NAMES[name]], dtype=float)


def evaluate_node(node: Node, candles, cache: dict) -> np.ndarray:
    "Значення вузла на свічках. cache — {текст вузла: масив}, щоб не рахувати те саме двічі"
    hit = cache.get(node.text)
    if hit is not None:
        return hit
    k = node.kind
    if k == 'num':
        return np.float64(node.value)
    if k == 'name':
        out = _shift(_column(candles, node.op, cache), node.value)
    elif k == 'call' and node.has_event:
        n = len(candles['timestamp'])
        key = 'подія: ' + node.args[-1].text
        last = cache.get(key)
        if last is None:
            last = cache[key] = _event_last(np.broadcast_to(evaluate_node(node.args[-1], candles, cache), (n,)))
        if node.op == 'ago':
            out = np.where(last >= 0, np.arange(n) - last, np.nan).astype(float)
        else:
            x = np.broadcast_to(evaluate_node(node.args[0], candles, cache), (n,)).astype(float)
            if node.op == 'at':
                out = np.where(last >= 0, x[np.maximum(last, 0)], np.nan)
            else:
                out = _since(x, last, node.op)
    elif k == 'call':
        args = [evaluate_node(a, candles, cache) for a in node.args]
        if node.op == 'abs':
            out = np.abs(args[0])
        elif node.value is not None:
            out = _rolling(np.broadcast_to(args[0], (len(candles['timestamp']),)), node.value, node.op)
        else:
            out = (np.maximum if node.op == 'max' else np.minimum)(args[0], args[1])
    elif k == 'neg':
        out = -evaluate_node(node.args[0], candles, cache)
    elif k == 'bin':
        a, b = (evaluate_node(x, candles, cache) for x in node.args)
        with np.errstate(divide='ignore', invalid='ignore'):
            if node.op == '/':
                out = np.where(b == 0, np.nan, a / np.where(b == 0, 1, b))
            else:
                out = {'+': np.add, '-': np.subtract, '*': np.multiply}[node.op](a, b)
    elif k == 'cmp':
        n = len(candles['timestamp'])
        a, b = (np.broadcast_to(evaluate_node(x, candles, cache), (n,)) for x in node.args)
        with np.errstate(invalid='ignore'):
            res = {'>': np.greater, '<': np.less, '>=': np.greater_equal,
                   '<=': np.less_equal, '=': np.equal}[node.op](a, b).astype(float)
        res[np.isnan(a) | np.isnan(b)] = np.nan
        return res
    else:
        parts = [evaluate_node(x, candles, cache) for x in node.args]
        if k == 'not':
            return 1.0 - parts[0]
        a, b = parts
        out = np.minimum(a, b) if k == 'and' else np.maximum(a, b)   # NaN тягнеться далі
        return out
    out = np.asarray(out, dtype=float)
    if node.pure:
        cache[node.text] = out
    return out


#==============================
# Формула
#==============================

class Formula:
    "Формула патерна: текст -> дерево -> стовпець «так / ні / невідомо» на свічках"

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, text: str):
        self.tree = _Parser(text).parse()
        if not self.tree.is_condition:
            raise ValueError('Формула має бути умовою (порівняння, і, або, не)')
        self.text = self.tree.text

    def __repr__(self):
        return f'Formula({self.text!r})'

    #------------------------------
    # Обчислення
    #------------------------------

    def evaluate(self, candles, cache: dict = None) -> np.ndarray:
        """
        Стовпець відповідей: 1.0 — так, 0.0 — ні, NaN — невідомо.

        :param candles: DataFrame або словник з timestamp, open, high, low, close, volume
        :param cache: словник для повторного використання значень між формулами на тих самих свічках
        """
        return evaluate_node(self.tree, candles, {} if cache is None else cache)

    def comparisons(self) -> int:
        "Скільки порівнянь у формулі (довжина формули). Порівняння всередині подій — частина значення, не формули"
        return len(self.parts())

    def parts(self) -> list:
        "Порівняння самої формули зліва направо, без порівнянь усередині подій"
        found, stack = [], [self.tree]
        while stack:
            node = stack.pop()
            if node.kind == 'cmp':
                found.append(node)
            stack.extend(reversed(node.args[:-1] if node.has_event else node.args))
        return found

    def events(self) -> list:
        "Тексти подій, від яких рахуються вікна у формулі (без повторів)"
        return list(dict.fromkeys(n.args[-1].text for n in self.nodes() if n.has_event))

    def nodes(self):
        "Усі вузли дерева зверху вниз"
        stack = [self.tree]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.args))

    def replaced(self, subs: dict) -> 'Formula':
        "Нова формула, де вузли замінено: {id(вузла): новий вузол}"
        return Formula(_print(self.tree, subs))

    #------------------------------
    # Перевірка пропорцій
    #------------------------------

    def scale_free(self, candles, tolerance: float = 1e-4) -> bool:
        "Ціни ×10 і окремо обсяги ×10 не змінюють відповідей (допуск — частка свічок на межі порогу)"
        base = self.evaluate(candles)
        for columns in (('open', 'high', 'low', 'close'), ('volume',)):
            scaled = {key: np.asarray(candles[key]) * (10 if key in columns else 1)
                      for key in ('timestamp', 'open', 'high', 'low', 'close', 'volume')}
            other = self.evaluate(scaled)
            differs = ~((base == other) | (np.isnan(base) & np.isnan(other)))
            if differs.mean() > tolerance:
                return False
        return True
