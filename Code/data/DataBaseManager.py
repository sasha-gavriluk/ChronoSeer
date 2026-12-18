import duckdb
import os
import pandas as pd
import threading

from core.Logger import get_logger

log = get_logger(__name__)

_db_lock = threading.RLock()
_connections = {}

class DataBaseManager:

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, db_path=None, use_default=False):

        from core.PathManager import PathManager
        
        # Рубильник: якщо передано use_default=True або не вказано шлях взагалі,
        # використовуємо стандартну єдину базу даних.
        if use_default or not db_path:
            self.db_path = PathManager.get_db_path()
        else:
            if os.path.isabs(db_path):
                self.db_path = db_path
            else:
                # Якщо просто ім'я, зберігаємо в папку користувача
                self.db_path = os.path.join(PathManager.get_user_data_dir(), db_path)

        if not os.path.exists(self.db_path):
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        self.connect()

    #------------------------------
    # Підключення та відключення
    #------------------------------

    
    def connect(self):
        with _db_lock:
            if self.db_path not in _connections:
                _connections[self.db_path] = {"conn": duckdb.connect(self.db_path), "ref_count": 0}
            self.conn = _connections[self.db_path]["conn"]
            _connections[self.db_path]["ref_count"] += 1

    
    def disconnect(self):
        with _db_lock:
            if hasattr(self, 'conn') and self.conn:
                if self.db_path in _connections:
                    _connections[self.db_path]["ref_count"] -= 1
                    if _connections[self.db_path]["ref_count"] <= 0:
                        self.conn.close()
                        del _connections[self.db_path]
                self.conn = None

    def _get_conn(self):
        if not getattr(self, 'conn', None):
            self.connect()
        if not getattr(self, 'conn', None):
            raise RuntimeError("Database connection could not be established.")
        return self.conn

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()

    #------------------------------
    # Валідація
    #------------------------------
    
    def _validate_table_name(self, table_name: str):
        """Перевіряє чи назва таблиці безпечна (проти SQL Injection)"""
        import re
        if not re.match(r'^[a-zA-Z0-9_]+$', table_name):
            raise ValueError(f"Недійсна назва таблиці: {table_name}. Дозволені лише літери, цифри та підкреслення.")

    def _validate_column_name(self, column: str):
        """Перевіряє чи назва колонки безпечна — вона потрапляє в запит"""
        import re
        if not re.match(r'^[a-zA-Z0-9_]+$', str(column)):
            raise ValueError(f"Недійсна назва колонки: {column}. Дозволені лише літери, цифри та підкреслення.")

    #------------------------------
    # Створення таблиці
    #------------------------------
    
    
    def create_table(self, table_name, schema):
        "Параметри: table_name - назва таблиці, schema - рядок з описом стовпців (наприклад: 'id INTEGER, name TEXT')"
        self._validate_table_name(table_name)
        query = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({schema})'
        with _db_lock:
            self._get_conn().cursor().execute(query)

    #------------------------------
    # Підготовка DataFrame до запису
    #------------------------------

    @staticmethod
    def _normalize_timestamp(df: pd.DataFrame) -> pd.DataFrame:
        "timestamp завжди BIGINT — мілісекунди UTC. Дати перетворюються в мс, повтори прибираються"
        if 'timestamp' not in df.columns:
            return df
        df = df.copy()
        ts = df['timestamp']
        if pd.api.types.is_datetime64_any_dtype(ts):
            if getattr(ts.dt, 'tz', None) is not None:
                ts = ts.dt.tz_convert('UTC').dt.tz_localize(None)
            df['timestamp'] = ts.astype('datetime64[ms]').astype('int64')
        else:
            df['timestamp'] = pd.to_numeric(ts, errors='coerce').astype('Int64')
            df = df[df['timestamp'].notna()]
            df['timestamp'] = df['timestamp'].astype('int64')
        return df.drop_duplicates(subset='timestamp', keep='last')

    def _has_primary_key(self, table_name: str) -> bool:
        "Чи є в таблиці первинний ключ (нові таблиці — так, старі бази — ні)"
        with _db_lock:
            row = self._get_conn().cursor().execute(
                "SELECT COUNT(*) FROM duckdb_constraints() "
                "WHERE table_name = ? AND constraint_type = 'PRIMARY KEY'", [table_name]).fetchone()
        return bool(row and row[0])

    #------------------------------
    # Вставка даних з pandas DataFrame в таблицю новостворенную
    #------------------------------

    
    def insert_data_from_pandas(self, table_name, df: pd.DataFrame):
        "Параметри: table_name - назва таблиці, df - pandas DataFrame. Таблиця з timestamp отримує первинний ключ"
        self._validate_table_name(table_name)
        df = self._normalize_timestamp(df)

        temp_view = f"temp_df_{id(df)}"
        with _db_lock:
            cur = self._get_conn().cursor()
            try:
                cur.register(temp_view, df)
                if 'timestamp' in df.columns:
                    # Спершу порожня таблиця з тими ж колонками, далі ключ, далі дані.
                    # Так таблиця одразу має первинний ключ на timestamp
                    cur.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" AS SELECT * FROM {temp_view} LIMIT 0')
                    cur.execute(f'ALTER TABLE "{table_name}" ADD PRIMARY KEY ("timestamp")')
                    cur.execute(f'INSERT OR IGNORE INTO "{table_name}" BY NAME SELECT * FROM {temp_view}')
                else:
                    cur.execute(f'CREATE TABLE IF NOT EXISTS "{table_name}" AS SELECT * FROM {temp_view}')
            finally:
                cur.unregister(temp_view)
                cur.close()

        log.info("Створено таблицю %s, рядків: %s", table_name, len(df))

    #-----------------------------------
    # Вставка даних з pandas DataFrame в існуючу таблицю
    #-----------------------------------

    
    def insert_data_from_pandas_append(self, table_name, df: pd.DataFrame):
        "Параметри: table_name - назва таблиці, df - pandas DataFrame. Колонки зіставляються за НАЗВАМИ, а не за порядком"
        self._validate_table_name(table_name)

        if 'timestamp' not in df.columns:
            # Для таблиць без timestamp (наприклад, результатів бектесту)
            # просто додаємо всі нові рядки
            temp_view = f"temp_df_{id(df)}"
            with _db_lock:
                cur = self._get_conn().cursor()
                try:
                    cur.register(temp_view, df)
                    cur.execute(f'INSERT INTO "{table_name}" BY NAME SELECT * FROM {temp_view}')
                finally:
                    cur.unregister(temp_view)
                    cur.close()
            log.info("Записано нових рядків у %s (без перевірки timestamp): %s", table_name, len(df))
            return

        df_to_insert = self._normalize_timestamp(df)
        has_pk = self._has_primary_key(table_name)
        temp_view = f"temp_df_in_{id(df_to_insert)}"

        with _db_lock:
            cur = self._get_conn().cursor()
            try:
                cur.register(temp_view, df_to_insert)
                before = cur.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchall()[0][0]
                if has_pk:
                    # Нова таблиця: повтори відсіює сам первинний ключ
                    cur.execute(f'INSERT OR IGNORE INTO "{table_name}" BY NAME SELECT * FROM {temp_view}').fetchall()
                else:
                    # Стара таблиця без ключа: відсіюємо повтори вручну
                    cur.execute(f"""
                        INSERT INTO "{table_name}" BY NAME
                        SELECT incoming.*
                        FROM {temp_view} AS incoming
                        WHERE NOT EXISTS (
                            SELECT 1
                            FROM "{table_name}" AS existing
                            WHERE existing.timestamp = incoming.timestamp
                        )
                    """).fetchall()
                after = cur.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchall()[0][0]
            finally:
                cur.unregister(temp_view)
                cur.close()

        added = after - before
        if added:
            log.info("Записано нових рядків у %s: %s", table_name, added)
        else:
            log.info("Нових даних для запису в %s немає", table_name)

    #-----------------------------------
    # Дописування даних за timestamp (нові колонки й нові значення)
    #-----------------------------------

    
    def insert_data_from_pandas_upsert(self, table_name, df: pd.DataFrame):
        """
        Дописує дані в таблицю за timestamp: колонки, яких немає, додаються; нові рядки
        вставляються; наявні рядки отримують нові значення. Усе однією дією бази —
        або повністю, або ніяк. Таблиці немає — створюється з первинним ключем.
        Повертає True, якщо записано.
        """
        self._validate_table_name(table_name)
        if 'timestamp' not in df.columns:
            raise ValueError("Для дописування за timestamp потрібна колонка timestamp")
        for name in df.columns:
            self._validate_column_name(name)

        if not self.table_exists(table_name):
            self.insert_data_from_pandas(table_name, df)
            return self.table_exists(table_name)

        if not self._has_primary_key(table_name):
            raise ValueError(f"Таблиця {table_name} без первинного ключа — дописування за timestamp неможливе")

        df = self._normalize_timestamp(df)
        temp_view = f"temp_df_up_{id(df)}"

        with _db_lock:
            cur = self._get_conn().cursor()
            try:
                cur.register(temp_view, df)
                existing = {row[0] for row in cur.execute(f'DESCRIBE "{table_name}"').fetchall()}
                incoming = [(row[0], row[1]) for row in cur.execute(f'DESCRIBE SELECT * FROM {temp_view}').fetchall()]
                update_columns = [name for name, _ in incoming if name != 'timestamp']

                if update_columns:
                    updates = ', '.join(f'"{name}" = EXCLUDED."{name}"' for name in update_columns)
                    on_conflict = f'DO UPDATE SET {updates}'
                else:
                    on_conflict = 'DO NOTHING'

                cur.execute('BEGIN TRANSACTION')
                try:
                    for name, column_type in incoming:
                        if name not in existing:
                            cur.execute(f'ALTER TABLE "{table_name}" ADD COLUMN "{name}" {column_type}')
                    cur.execute(f'INSERT INTO "{table_name}" BY NAME SELECT * FROM {temp_view} '
                                f'ON CONFLICT ("timestamp") {on_conflict}')
                    cur.execute('COMMIT')
                except Exception:
                    cur.execute('ROLLBACK')
                    raise
            finally:
                cur.unregister(temp_view)
                cur.close()

        log.info("Дописано в %s: рядків %s, колонки %s", table_name, len(df), update_columns)
        return True

    #------------------------------
    # Автоматичний вибрір між створення та вставкою даних
    #------------------------------

    
    def insert_data_from_pandas_auto(self, table_name, df: pd.DataFrame):
        "Параметри: table_name - назва таблиці, df - pandas DataFrame"
        self._validate_table_name(table_name)

        with _db_lock:
            exists = self._get_conn().cursor().execute(f"SELECT table_name FROM information_schema.tables WHERE table_name = '{table_name}'").fetchone() is not None
        if not exists:
            self.insert_data_from_pandas(table_name, df)
        else:
            self.insert_data_from_pandas_append(table_name, df)

    #------------------------------
    # Копія та видалення таблиці
    #------------------------------

    
    def copy_table(self, source_table: str, target_table: str, columns: list = None):
        """
        target_table стає копією source_table. З timestamp — з первинним ключем, рядки
        відсортовані за часом, рядки без часу пропускаються (ключ їх не прийме).
        columns — які колонки взяти (timestamp додається завжди). None — усі.
        Стара target_table замінюється однією дією бази — або повністю, або ніяк.
        Повертає True, якщо скопійовано.
        """
        self._validate_table_name(source_table)
        self._validate_table_name(target_table)
        existing = self.get_columns(source_table)
        if existing is None:
            raise ValueError(f"Таблиці {source_table} немає — копіювати нічого")

        select = '*'
        if columns:
            names = (['timestamp'] if 'timestamp' in existing else []) + [c for c in columns if c != 'timestamp']
            for name in names:
                self._validate_column_name(name)
            select = ', '.join(f'"{name}"' for name in names)

        with _db_lock:
            cur = self._get_conn().cursor()
            try:
                cur.execute('BEGIN TRANSACTION')
                try:
                    cur.execute(f'DROP TABLE IF EXISTS "{target_table}"')
                    if 'timestamp' in existing:
                        cur.execute(f'CREATE TABLE "{target_table}" AS SELECT {select} FROM "{source_table}" LIMIT 0')
                        cur.execute(f'ALTER TABLE "{target_table}" ADD PRIMARY KEY ("timestamp")')
                        cur.execute(f'INSERT INTO "{target_table}" SELECT {select} FROM "{source_table}" '
                                    f'WHERE timestamp IS NOT NULL ORDER BY timestamp')
                    else:
                        cur.execute(f'CREATE TABLE "{target_table}" AS SELECT {select} FROM "{source_table}"')
                    cur.execute('COMMIT')
                except Exception:
                    cur.execute('ROLLBACK')
                    raise
            finally:
                cur.close()

        log.info("Таблиця %s тепер копія %s", target_table, source_table)
        return True

    
    def add_column(self, table_name: str, column: str, column_type: str):
        "Додає колонку в наявну таблицю (старі рядки отримують NULL), якщо її ще немає"
        self._validate_table_name(table_name)
        self._validate_column_name(column)
        self._validate_column_name(column_type)
        with _db_lock:
            self._get_conn().cursor().execute(f'ALTER TABLE "{table_name}" ADD COLUMN IF NOT EXISTS "{column}" {column_type}')
        log.info("Таблиця %s: додано колонку %s", table_name, column)

    
    def drop_table(self, table_name: str):
        "Видаляє таблицю, якщо вона є. Повертає True"
        self._validate_table_name(table_name)
        with _db_lock:
            self._get_conn().cursor().execute(f'DROP TABLE IF EXISTS "{table_name}"')
        log.info("Таблицю %s видалено", table_name)
        return True

    #------------------------------
    # Зміна значень у рядках за умовою
    #------------------------------

    
    def update_rows(self, table_name: str, values: dict, where: dict):
        "UPDATE: values — {колонка: нове значення}, where — {колонка: значення} (усі умови разом). Повертає True"
        self._validate_table_name(table_name)
        for name in list(values) + list(where):
            self._validate_column_name(name)
        sets = ', '.join(f'"{k}" = ?' for k in values)
        conds = ' AND '.join(f'"{k}" = ?' for k in where)
        with _db_lock:
            self._get_conn().cursor().execute(f'UPDATE "{table_name}" SET {sets} WHERE {conds}',
                                              list(values.values()) + list(where.values()))
        return True

    #------------------------------
    # Вивід даних всіх таблиць з бази даних
    #------------------------------

    
    def get_all_tables(self):
        "Отримання списку всіх таблиць в базі даних"
        with _db_lock:
            tables = self._get_conn().cursor().execute("SELECT table_name FROM information_schema.tables").fetchall()
        return [table[0] for table in tables]
    
    #------------------------------
    # Вивід даних з таблиці в pandas DataFrame
    #------------------------------

    
    def get_data_as_dataframe(self, table_name):
        "Параметри: table_name - назва таблиці"
        self._validate_table_name(table_name)
        with _db_lock:
            df = self._get_conn().cursor().execute(f'SELECT * FROM "{table_name}"').fetchdf()
            if df is not None:
                # Робимо deep copy щоб уникнути SegFault при zero-copy Arrow коли duckdb.conn закривається
                df = df.copy(deep=True)
        return df

    #------------------------------
    # Методи які які використуваються в самому класі, але можуть бути корисними і зовні
    #------------------------------

    #------------------------------
    # Вивід останоого запису з таблиці в pandas DataFrame
    #------------------------------

    
    def _get_last_record_as_dataframe(self, table_name):
        "Параметри: table_name - назва таблиці"
        self._validate_table_name(table_name)
        with _db_lock:
            df = self._get_conn().cursor().execute(f'SELECT * FROM "{table_name}" WHERE timestamp = (SELECT MAX(timestamp) FROM "{table_name}")').fetchdf()
            if df is not None:
                df = df.copy(deep=True)
        return df
    
    #------------------------------
    # Метод для виводу певного діапазону даних з кінця таблиці в pandas DataFrame
    #------------------------------

    def table_exists(self, table_name: str) -> bool:
        try:
            with _db_lock:
                tables_df = self._get_conn().execute("SHOW TABLES;").df()
                return table_name in tables_df['name'].tolist()
        except Exception:
            return False

    
    def get_data_by_number_range(self, table_name: str, number: int) -> pd.DataFrame | None:
        "Параметри: table_name - назва таблиці, number - кількість останніх рядків для отримання"
        self._validate_table_name(table_name)
        number = int(number)  # лише ціле число потрапляє в запит
        
        # Перевіряємо, чи існує таблиця, щоб не спамити помилками для нових активів
        if not self.table_exists(table_name):
            return None
            
        try:
            with _db_lock:
                df = self._get_conn().cursor().execute(f'SELECT * FROM "{table_name}" ORDER BY timestamp DESC LIMIT {number}').fetchdf()
                if df is not None:
                    df = df.copy(deep=True)
            if df is not None and not df.empty and 'timestamp' in df.columns:
                df = df.sort_values('timestamp').reset_index(drop=True)
        except Exception as e:
            # Не принтимо помилку, щоб не спамити консоль при ініціалізації нових таблиць
            return None
        return df
    
    #------------------------------
    # Читання за діапазоном часу
    #------------------------------

    
    def get_range(self, table_name: str, start_ms: int = None, end_ms: int = None, columns: list = None) -> pd.DataFrame | None:
        """
        Свічки з таблиці лише за потрібний відрізок часу, відсортовані за timestamp.

        :param start_ms: початок (включно), мілісекунди UTC. None — від початку
        :param end_ms: кінець (включно), мілісекунди UTC. None — до кінця
        :param columns: які колонки читати (timestamp додається завжди). None — усі
        """
        self._validate_table_name(table_name)
        if not self.table_exists(table_name):
            return None

        select = '*'
        if columns:
            names = ['timestamp'] + [c for c in columns if c != 'timestamp']
            for name in names:
                self._validate_column_name(name)
            select = ', '.join(f'"{name}"' for name in names)

        conditions, params = [], []
        if start_ms is not None:
            conditions.append('timestamp >= ?')
            params.append(int(start_ms))
        if end_ms is not None:
            conditions.append('timestamp <= ?')
            params.append(int(end_ms))
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ''

        with _db_lock:
            df = self._get_conn().cursor().execute(
                f'SELECT {select} FROM "{table_name}" {where} ORDER BY timestamp', params).fetchdf()
            if df is not None:
                df = df.copy(deep=True)
        return df

    #------------------------------
    # Назви колонок таблиці
    #------------------------------

    
    def get_columns(self, table_name: str) -> list | None:
        "Назви колонок таблиці в їхньому порядку. Таблиці немає — None"
        self._validate_table_name(table_name)
        if not self.table_exists(table_name):
            return None
        with _db_lock:
            rows = self._get_conn().cursor().execute(f'DESCRIBE "{table_name}"').fetchall()
        return [row[0] for row in rows]

    #------------------------------
    # Метод для пошуку прогалин в даних за timestamp
    #------------------------------

    
    def get_time_gaps(self, table_name: str, timeframe_ms: int = 60000) -> list | None:
        """
        Знаходить прогалини (аномалії) у часових рядах бази даних.
        timeframe_ms: очікуваний крок між свічками в мілісекундах (60000 для 1 хв).
        Повертає список словників: [{'gap_start': 1600000000, 'gap_end': 1600003600}, ...]
        """
        self._validate_table_name(table_name)
        
        query = f"""
            WITH TimeCheck AS (
                SELECT 
                    timestamp AS current_time,
                    LAG(timestamp) OVER (ORDER BY timestamp) AS prev_time
                FROM "{table_name}"
                WHERE timestamp IS NOT NULL
            )
            SELECT 
                prev_time AS gap_start, 
                current_time AS gap_end
            FROM TimeCheck
            WHERE prev_time IS NOT NULL 
              AND (current_time - prev_time) > {timeframe_ms};
        """
        
        with _db_lock:
            df = self._get_conn().cursor().execute(query).fetchdf()
            if df is not None:
                df = df.copy(deep=True)
                
        if df is None:
            return []
            
        gaps_list = df.to_dict('records')

        # Відсіювання вихідних і свят — календарна логіка, вона в GapAnalyzer
        # (раніше тут був свій, грубіший дублікат: ринок вгадувався за кількістю '_')
        from data.GapAnalyzer import GapAnalyzer
        return GapAnalyzer().filter_real_gaps(gaps_list, asset_name=table_name, timeframe_ms=timeframe_ms)
    

    #------------------------------
    # Метод для перетворяння часу в нормальний формат, для всіх прогалин в даних за timestamp
    #------------------------------

    
    def get_time_gaps_human_readable(self, table_name: str, timeframe_ms: int = 60000) -> list | None:
        """
        Знаходить прогалини (аномалії) у часових рядах бази даних та перетворює їх у людський формат.
        timeframe_ms: очікуваний крок між свічками в мілісекундах (60000 для 1 хв).
        Повертає список словників: [{'gap_start': '2020-09-13 12:00:00', 'gap_end': '2020-09-13 12:10:00'}, ...]
        """
        
        gaps_list = self.get_time_gaps(table_name, timeframe_ms)
        
        if not gaps_list:
            return []
            
        for gap in gaps_list:
            gap['gap_start'] = pd.to_datetime(gap['gap_start'], unit='ms').strftime('%Y-%m-%d %H:%M:%S')
            gap['gap_end'] = pd.to_datetime(gap['gap_end'], unit='ms').strftime('%Y-%m-%d %H:%M:%S')
        
        return gaps_list
