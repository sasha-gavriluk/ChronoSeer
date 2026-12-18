import math
import re
import numpy as np

from algorithms.mosaic.Formula import Formula, Node
from algorithms.mosaic import Tools

#==============================
# Каталог значень мозаїки
#==============================
#
# Значення — число, яке рахується на кожній свічці. У кожного є ВИД:
#   price  — ціна: o, h, l, c, межі тіла max(o, c) / min(o, c) поточної й попередньої свічки
#   move   — різниця двох цін. Каталог їх не перелічує: система складає всі різниці сама,
#            звідти розмах, тіло, тіні, розриви між свічками й те, чого ми не придумали.
#            Позначка «додатне» береться з даних (значення ніколи не від'ємне) — на нього можна ділити
#   volume — обсяг поточної й попередньої свічки
#   count  — скільки свічок минуло від події: ago(F)
#   time   — година, день тижня
#
# Фіксованих вікон і зсувів немає. Далі попередньої свічки система дивиться лише через
# ПОДІЇ — кращі формули попереднього покоління: max(h, F), at(c, F), mean(v, F), ago(F)...
# Довжину вікна задає ринок (де подія частіша — вікно коротше).
#
# ЄДИНЕ ПРАВИЛО З'ЄДНАННЯ: порівнюються лише значення одного виду (A > k × B).
# Звідси пропорції: ціна з ціною, розмах з розмахом — формула однакова на BTC і XRP.
#
# Поріг k система не вгадує: стартує з часток свічок SHARES, де формула каже «так»,
# а точне число уточнює сама (Genesis, видозміни порогів).
#==============================

SHARES = (0.02, 0.10, 0.40)
PRICES = ('o', 'h', 'l', 'c', 'max(o, c)', 'min(o, c)')


def _shifted(text: str) -> str:
    "Та сама ціна попередньої свічки: h -> h[1], max(o, c) -> max(o[1], c[1])"
    return re.sub(r'\b([ohlc])\b', r'\1[1]', text)


class Catalog:
    "Каталог значень з видами і формули, складені з нього"

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, pieces):
        self.pieces = pieces
        self.caches = {}        # значення на справжніх свічках: {актив: {текст: масив}}
        self._base = None

    #------------------------------
    # Значення за видами
    #------------------------------

    def values(self) -> dict:
        "Значення без подій: {вид: [(текст значення, додатне)]}"
        if self._base is None:
            price = list(PRICES) + [_shifted(p) for p in PRICES]
            move, seen = [], set()
            for i, a in enumerate(price):
                for b in price[i + 1:]:
                    item = self._difference(a, b, seen)
                    if item is not None:
                        move.append(item)
            self._base = {'price': [(p, True) for p in price], 'move': move,
                          'volume': [('v', True), ('v[1]', True)]}
        return self._base

    def _difference(self, a: str, b: str, seen: set):
        "Різниця двох цін: однакові за значенням і завжди нульові відкидаються, додатна — у додатному напрямі"
        text = f'{a} - {b}'
        vals = self.pieces.values(Formula(f'{text} > 0').tree.args[0], 0, self.caches)
        vals = vals[np.isfinite(vals)]
        if not len(vals) or np.all(vals == 0):
            return None
        key = tuple(np.round(np.abs(vals[:2000]), 12))
        if key in seen:
            return None
        seen.add(key)
        if vals.min() >= 0:
            return text, True
        if vals.max() <= 0:
            return f'{b} - {a}', True
        return text, False

    @staticmethod
    def event_values(event: str) -> dict:
        "Значення, що рахуються від останньої появи події: {вид: [(текст, додатне)]}"
        e = event
        return {'price': [(f'max(h, {e})', True), (f'min(l, {e})', True), (f'mean(c, {e})', True),
                          (f'at(c, {e})', True), (f'at(h, {e})', True), (f'at(l, {e})', True)],
                'move': [(f'max(h, {e}) - min(l, {e})', True), (f'c - at(c, {e})', False),
                         (f'mean(h - l, {e})', True), (f'mean(abs(c - o), {e})', True)],
                'volume': [(f'mean(v, {e})', True), (f'at(v, {e})', True)],
                'count': [(f'ago({e})', True)]}

    @staticmethod
    def _pairs(old: list, new: list):
        "Пари (A, B) одного виду, де хоч одне значення нове. B завжди додатне; дві додатні — без повтору у зворотному порядку"
        items = [(t, pos, False) for t, pos in old] + [(t, pos, True) for t, pos in new]
        for i, (a, a_pos, a_new) in enumerate(items):
            for j, (b, b_pos, b_new) in enumerate(items):
                if i == j or not b_pos or (a_pos and j < i) or not (a_new or b_new):
                    continue
                yield a, b

    #------------------------------
    # Поріг за часткою свічок
    #------------------------------

    @staticmethod
    def _threshold(values: np.ndarray, op: str, share: float) -> str | None:
        "Поріг k, за якого «так» на частці share свічок. Найменше цифр, що тримають частку"
        values = values[np.isfinite(values)]
        if len(values) < 20:
            return None
        k = np.quantile(values, 1 - share if op in ('>', '>=') else share)
        for digits in range(3, 9):
            text = f'{k:.{digits}g}'
            got = np.mean(values > float(text)) if op in ('>', '>=') else np.mean(values < float(text))
            if abs(got - share) <= 0.1 * share:
                break
        return '0' if text == '-0' else text

    def _ratio(self, left: Node, right: Node, piece: int) -> np.ndarray:
        a = self.pieces.values(left, piece, self.caches)
        b = self.pieces.values(right, piece, self.caches)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

    #------------------------------
    # Покоління 0: одне порівняння без подій
    #------------------------------

    def level_one(self) -> list:
        "Усі прості формули з поточної й попередньої свічки: пари значень × напрям × частка, плюс час"
        texts = []
        for kind, items in self.values().items():
            texts += self._compare(self._pairs([], items))
        texts += self._time()
        return self._unique(texts)

    def _compare(self, pairs) -> list:
        "A op k × B для кожної пари, напряму й стартової частки"
        texts = []
        for a, b in pairs:
            ratio = self._ratio(Formula(f'{a} > 0').tree.args[0], Formula(f'{b} > 0').tree.args[0], 0)
            for op in ('>', '<'):
                for share in SHARES:
                    k = self._threshold(ratio, op, share)
                    if k is not None:
                        texts.append(f'{a} {op} {k} * ({b})')
        return texts

    def _time(self) -> list:
        "Година й день тижня — лише ті, що реально різні на цьому таймфреймі"
        texts = []
        for name in ('hour', 'dow'):
            seen = np.unique(self.pieces.values(Formula(f'{name} > 0').tree.args[0], 0, self.caches))
            if len(seen) > 1:
                texts += [f'{name} = {int(x)}' for x in seen]
        return texts

    #------------------------------
    # Наступні покоління: значення від подій
    #------------------------------

    def with_events(self, events: list) -> list:
        "Формули зі значеннями від кожної події: нове значення проти старих того ж виду і проти нових"
        texts = []
        base = self.values()
        for event in events:
            added = self.event_values(event)
            for kind in ('price', 'move', 'volume'):
                texts += self._compare(self._pairs(base[kind], added[kind]))
            texts += self._plain(added['count'][0][0])
        return self._unique(texts)

    def _plain(self, value: str) -> list:
        "value >= k і value <= k (кількість свічок) за стартовими частками"
        values = self.pieces.values(Formula(f'{value} > 0').tree.args[0], 0, self.caches)
        values = values[np.isfinite(values)]
        if len(values) < 20:
            return []
        texts = []
        for share in SHARES:
            hi, lo = math.ceil(np.quantile(values, 1 - share)), math.floor(np.quantile(values, share))
            if hi > 0:
                texts.append(f'{value} >= {hi}')
            texts.append(f'{value} <= {lo}')
        return texts

    #------------------------------
    # Добудова: з'єднання через «і» / «або»
    #------------------------------

    @staticmethod
    def combine(best: list, simple: list, limit: int) -> list:
        "Кожна з best + кожна з simple через «і» та «або», не довші за limit порівнянь"
        texts, seen = [], set()
        for a in best:
            fa = Formula(a)
            for b in simple:
                if a == b or b in a:
                    continue
                if fa.comparisons() + Formula(b).comparisons() > limit:
                    continue
                for word in ('і', 'або'):
                    text = f'({a}) {word} ({b})'
                    # «A або B» і «B або A» (і перестановки довших) — одна формула: лишається перша
                    key = Catalog._chain(Formula(text).tree)
                    if key not in seen:
                        seen.add(key)
                        texts.append(text)
        return Catalog._unique(texts)

    @staticmethod
    def _chain(node: Node) -> tuple:
        "Ключ формули без порядку частин в одному «і» / «або»: (з'єднання, відсортовані частини)"
        if node.kind not in ('and', 'or'):
            return node.text
        parts, stack = [], [node]
        while stack:
            n = stack.pop()
            if n.kind == node.kind:
                stack.extend(n.args)
            else:
                parts.append(Catalog._chain(n))
        return node.kind, tuple(sorted(parts, key=str))

    #------------------------------
    # Пороги вузлів (для розгладження і видозмін)
    #------------------------------

    def _number_of(self, cmp: Node):
        "Для порівняння A op k × B, count(...) op k, ago(...) op k або інструмент op k: (вузол числа, значення на шматку) або None"
        left, right = cmp.args
        if right.kind == 'bin' and right.op == '*' and right.args[0].kind == 'num':
            return right.args[0], ('ratio', left, right.args[1])
        if right.kind == 'num' and left.kind == 'call' and left.op in ('count', 'ago'):
            return right, ('plain', left, None)
        # Поріг інструмента (RSI_14 < 30): ціле, як і в теханалізі. Нуль — це знак (MACD > 0), а «=» — значення, не поріг
        if right.kind == 'num' and right.value != 0 and cmp.op != '=' and left.kind == 'name' and Tools.has(left.op):
            return right, ('plain', left, None)
        return None

    def _share_values(self, how, piece: int) -> np.ndarray:
        kind, left, right = how
        if kind == 'ratio':
            return self._ratio(left, right, piece)
        values = self.pieces.values(left, piece, self.caches)
        return values[np.isfinite(values)]

    def _refit(self, cmp: Node, how, share: float, piece: int) -> Node | None:
        values = self._share_values(how, piece)
        if how[0] == 'plain':
            q = np.quantile(values, 1 - share if cmp.op in ('>', '>=') else share) if len(values) else None
            return None if q is None else Node('num', value=float(round(q)))
        k = self._threshold(values, cmp.op, share)
        return None if k is None else Node('num', value=float(k))

    def _share(self, cmp: Node, num: Node, how, piece: int) -> float | None:
        values = self._share_values(how, piece)
        values = values[np.isfinite(values)]
        if not len(values):
            return None
        return float(np.mean(values > num.value) if cmp.op in ('>', '>=') else np.mean(values < num.value))

    def neighbors(self, formula: str, piece: int = 0, factors=(0.7, 1.4)) -> list:
        "Розгладження: кожен поріг окремо зсунуто так, щоб частка «так» стала ×0.7 і ×1.4"
        f = Formula(formula)
        texts = []
        # Лише пороги самої формули: поріг усередині події — це вже інша подія
        for node in f.parts():
            found = self._number_of(node)
            if found is None:
                continue
            num, how = found
            share = self._share(node, num, how, piece)
            if not share:
                continue
            for factor in factors:
                new = self._refit(node, how, min(max(share * factor, 0.002), 0.95), piece)
                if how[0] == 'plain' and (new is None or new.value == num.value):
                    # Кількість свічок — ціле: частка не зрушила число, тоді крок на одиницю в той самий бік
                    fewer = (factor < 1) == (node.op in ('>', '>='))
                    new = Node('num', value=num.value + (1 if fewer else -1))
                if new is not None and new.value != num.value:
                    texts.append(f.replaced({id(num): new}).text)
        return self._unique([t for t in texts if t != f.text])

    #------------------------------
    # Видозміни
    #------------------------------

    def mutations(self, formula: str, events: list, piece: int = 0) -> list:
        "Сусідні формули: подію замінено іншою або частку «так» змінено ×0.5 / ×2. Пороги підігнано"
        f = Formula(formula)
        nodes = list(f.nodes())
        texts = []
        swaps = [Formula(e).tree for e in events]
        for event in f.events():
            # Подія міняється всюди, де вона є у формулі: max(h, F) - min(l, F) лишається від однієї події
            places = [n.args[-1] for n in nodes if n.has_event and n.args[-1].text == event]
            for other in swaps:
                if other.text != event:
                    texts.append(self._refitted(f, nodes, {id(p): other for p in places}, piece))
        texts += self.neighbors(formula, piece, factors=(0.5, 2.0))
        return self._unique([t for t in texts if t and t != f.text])

    def _refitted(self, f: Formula, nodes: list, subs: dict, piece: int) -> str | None:
        "Видозміна з порогами, підігнаними до тих самих часток «так», що й у вихідній формулі"
        try:
            mutated = f.replaced(subs)
        except ValueError:
            return None
        fixes = {}
        # Порівняння самої формули (не подій): при заміні події решта дерева зміщується
        for old, new in zip(f.parts(), mutated.parts()):
            found_old, found_new = self._number_of(old), self._number_of(new)
            right = found_new[1][2] if found_new else new.args[1]
            if right is not None and new.args[0].text == right.text:
                return None     # значення порівнюється саме з собою
            if found_old is None or found_new is None:
                continue
            share = self._share(old, found_old[0], found_old[1], piece)
            if share:
                refit = self._refit(new, found_new[1], share, piece)
                if refit is not None:
                    fixes[id(found_new[0])] = refit
        return mutated.replaced(fixes).text if fixes else mutated.text

    #------------------------------
    # Допоміжне
    #------------------------------

    @staticmethod
    def _unique(texts: list) -> list:
        "Канонічний текст, без повторів, порядок збережено"
        seen, out = set(), []
        for t in texts:
            if t is None:
                continue
            canon = Formula(t).text
            if canon not in seen:
                seen.add(canon)
                out.append(canon)
        return out
