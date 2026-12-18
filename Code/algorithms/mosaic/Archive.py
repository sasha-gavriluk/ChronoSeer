import json
import time
import pandas as pd

from data.DataBaseManager import DataBaseManager
from core.Logger import get_logger

log = get_logger(__name__)

#==============================
# Паспорти патернів: мозаїка й архів
#==============================
#
# Одна таблиця в базі, статус каже, де патерн:
#   mosaic  — підтверджений, іде до наступного модуля;
#   archive — не пройшов сито; з причиною, ніколи не видаляється. Причини з
#             Sieve.REVIVABLE система перевіряє знову, коли з'являються нові дані;
#   forever — архів назавжди: формула підглядає в майбутнє або є копією вже відомого.
#
# Запобіжник від сміття: у таблицю потрапляє лише те, що пройшло зародження й дійшло
# до перевірки. Формули, які не спрацювали, спрацьовують майже завжди або слабкі вже на
# зародженні, не записуються — каталог однаковий, вони народжуються знову самі.
#==============================


class Archive:
    "Паспорти патернів у базі"

    #------------------------------
    # Constants (Можна змінювати)
    #------------------------------

    TABLE = 'mosaic_patterns'
    SCHEMA = (
        'id INTEGER, formula VARCHAR, level INTEGER, scope VARCHAR, timeframe VARCHAR, '
        'birth_start BIGINT, birth_end BIGINT, checks VARCHAR, episodes INTEGER, '
        'kind VARCHAR, measure VARCHAR, direction INTEGER, struct_dir INTEGER, '
        'reality DOUBLE, consequence DOUBLE, per_asset VARCHAR, '
        'status VARCHAR, reason VARCHAR, original_id INTEGER, tries INTEGER, '
        'created_ms BIGINT, checked_ms BIGINT, checked_until BIGINT'
    )

    MOSAIC = 'mosaic'
    ARCHIVE = 'archive'
    FOREVER = 'forever'

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, db_manager: DataBaseManager = None):
        self.db_manager = db_manager or DataBaseManager(use_default=True)
        self.db_manager.create_table(self.TABLE, self.SCHEMA)

    #------------------------------
    # Читання
    #------------------------------

    def get(self, timeframe: str = None, scope: str = None, status: str = None) -> pd.DataFrame:
        "Паспорти з фільтрами. Порожня таблиця — порожній DataFrame"
        df = self.db_manager.get_data_as_dataframe(self.TABLE)
        if df is None:
            return pd.DataFrame()
        for column, value in (('timeframe', timeframe), ('scope', scope), ('status', status)):
            if value is not None:
                df = df[df[column] == value]
        return df.reset_index(drop=True)

    def known(self, timeframe: str, scope: str) -> set:
        "Формули, що вже мають паспорт для цього набору активів і ТФ"
        df = self.get(timeframe, scope)
        return set(df['formula']) if len(df) else set()

    #------------------------------
    # Запис
    #------------------------------

    def add(self, passports: list) -> list:
        "Записує нові паспорти, повертає їхні номери"
        if not passports:
            return []
        next_id = self.next_id()
        now = int(time.time() * 1000)
        rows = []
        for p in passports:
            row = {k: p.get(k) for k in self.columns()}
            if row['id'] is None:
                row['id'] = next_id
            next_id = max(next_id, row['id']) + 1
            row['created_ms'] = row['checked_ms'] = now
            for key in ('checks', 'per_asset'):
                if not isinstance(row[key], str) and row[key] is not None:
                    row[key] = json.dumps(row[key], ensure_ascii=False)
            rows.append(row)
        df = pd.DataFrame(rows, columns=self.columns())
        self.db_manager.insert_data_from_pandas_append(self.TABLE, df)
        log.info('Записано паспортів: %s', len(rows))
        return [r['id'] for r in rows]

    def next_id(self) -> int:
        "Номер для наступного паспорта"
        existing = self.db_manager.get_data_as_dataframe(self.TABLE)
        return int(existing['id'].max()) + 1 if existing is not None and len(existing) else 1

    def update(self, pattern_id: int, **values):
        "Змінює поля одного паспорта (статус, причина, перевірки...)"
        for key in ('checks', 'per_asset'):
            if key in values and not isinstance(values[key], str):
                values[key] = json.dumps(values[key], ensure_ascii=False)
        values['checked_ms'] = int(time.time() * 1000)
        self.db_manager.update_rows(self.TABLE, values, {'id': int(pattern_id)})

    @classmethod
    def columns(cls) -> list:
        return [part.split()[0] for part in cls.SCHEMA.split(', ')]
