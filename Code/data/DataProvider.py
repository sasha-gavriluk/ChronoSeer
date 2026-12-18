import re
import threading
import pandas as pd

from core.Package import Package, PACKAGE_STATUS
from core.Logger import get_logger
from data.DataBaseManager import DataBaseManager
from data.GapAnalyzer import GapAnalyzer

log = get_logger(__name__)

#==============================
# Постачальник даних для пакетів (Комірник)
#==============================
#
# Єдиний модуль бойового контуру, який звертається до DataBaseManager.
# Виконує роль «Зупинки №0» для Диспетчера:
#   1. читає свічки активу суворо <= package.as_of (захист від підглядання в майбутнє);
#   2. очищує сирі дані (прибирає рядки з NaN, дублікати часу, вирівнює індекс);
#   3. перевіряє якість даних через GapAnalyzer (справжні дірки, застарілість, нестача свічок)
#      і записує знахідки у facts для «воріт» Диспетчера;
#   4. за потреби підкладає підтверджені паспорти Мозаїки (status == 'mosaic') із бази,
#      щоб бойовий MosaicProcessor працював повністю без доступу до БД.
#==============================

_TIMEFRAME_RE = re.compile(r"^(\d+)\s*([mhdw])$", re.IGNORECASE)
_UNIT_MS = {
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 7 * 86_400_000,
}


def timeframe_to_ms(timeframe: str) -> int | None:
    "Перетворює текстовий таймфрейм ('15m', '1h', '4h', '1d', '1w') у мілісекунди"
    if not isinstance(timeframe, str):
        return None
    match = _TIMEFRAME_RE.match(timeframe.strip())
    if not match:
        return None
    amount, unit = int(match.group(1)), match.group(2).lower()
    return amount * _UNIT_MS[unit] if amount > 0 else None


class DataProvider:
    "Читає та перевіряє дані з бази за запитом у вигляді Package"

    #------------------------------
    # Назви задач та константи
    #------------------------------

    TASK_MARKET_DATA = "market_data"
    TASK_MOSAIC_PASSPORTS = "mosaic_passports"
    TASK_AVAILABLE_ASSETS = "available_assets"

    MOSAIC_TABLE = "mosaic_patterns"
    MOSAIC_CONFIRMED_STATUS = "mosaic"

    DEFAULT_COLUMNS = ["open", "high", "low", "close", "volume"]
    DEFAULT_LIMIT = 500
    DEFAULT_MAX_STALE_BARS = 2

    # Коди фактів для воріт Диспетчера
    FACT_DATA_GAPS = "DATA_GAPS_DETECTED"
    FACT_STALE_DATA = "STALE_DATA"
    FACT_INSUFFICIENT_BARS = "INSUFFICIENT_BARS"
    FACT_BAD_ROWS_DROPPED = "BAD_ROWS_DROPPED"

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(self, db_manager: DataBaseManager = None, gap_analyzer: GapAnalyzer = None):
        """
        :param db_manager: менеджер БД (None — основна база за замовчуванням)
        :param gap_analyzer: аналізатор прогалин (None — створюється автоматично)
        """
        self._external_db = db_manager
        self._gap_analyzer = gap_analyzer
        self._lock = threading.Lock()

    def _get_db(self) -> DataBaseManager:
        return self._external_db if self._external_db is not None else DataBaseManager(use_default=True)

    def _get_gap_analyzer(self) -> GapAnalyzer:
        if self._gap_analyzer is None:
            with self._lock:
                if self._gap_analyzer is None:
                    self._gap_analyzer = GapAnalyzer()
        return self._gap_analyzer

    @property
    def supported_tasks(self) -> tuple:
        return (
            self.TASK_MARKET_DATA,
            self.TASK_MOSAIC_PASSPORTS,
            self.TASK_AVAILABLE_ASSETS,
        )

    #------------------------------
    # Головний вхід для пакетів
    #------------------------------

    def process_package(self, package: Package) -> Package:
        "Приймає Package (Task), дістає потрібні дані з БД та повертає Package (Result)"
        if not isinstance(package, Package):
            raise TypeError("DataProvider очікує об'єкт класу Package")

        if not package.is_task:
            raise ValueError("На вхід DataProvider має надходити пакет-завдання (is_task=True)")

        handlers = {
            self.TASK_MARKET_DATA: self._handle_market_data,
            self.TASK_MOSAIC_PASSPORTS: self._handle_mosaic_passports,
            self.TASK_AVAILABLE_ASSETS: self._handle_available_assets,
        }

        task_name = package.task_result["task"]
        handler = handlers.get(task_name)
        if handler is None:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": task_name,
                    "message": f"задача '{task_name}' не підтримується в DataProvider",
                }],
            )

        try:
            return handler(package)
        except Exception as e:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": task_name,
                    "message": f"непередбачена помилка читання даних: {type(e).__name__}: {e}",
                }],
            )

    #------------------------------
    # Задача 1: Свічки + перевірка якості (+ паспорти Мозаїки)
    #------------------------------

    def _handle_market_data(self, package: Package) -> Package:
        """
        Готує стартовий набір даних для рейсу.

        Очікує в payload або params:
          - symbol: 'BTCUSDT' (або прямий table_name)
          - timeframe: '15m' / '1h' / '4h' / '1d'

        Необов'язкові params:
          - limit: int (за замовчуванням 500; None або <= 0 — уся історія до as_of)
          - start_ms: int (нижня межа часу в мс UTC)
          - min_bars: int (мінімум свічок; якщо менше — додається факт INSUFFICIENT_BARS)
          - columns: список колонок (за замовчуванням OHLCV, timestamp додається завжди)
          - check_gaps: bool (за замовчуванням True)
          - check_stale: bool (за замовчуванням True)
          - max_stale_bars: int (за замовчуванням 2)
          - include_mosaic_passports: bool (за замовчуванням False)
        """
        symbol = package.payload.get("symbol") or package.params.get("symbol")
        timeframe = package.payload.get("timeframe") or package.params.get("timeframe")
        table_name = package.payload.get("table_name") or package.params.get("table_name")

        if not table_name:
            if not symbol or not timeframe:
                return package.to_result(
                    status=PACKAGE_STATUS["STATUS_FAILED"],
                    error=[{
                        "target": self.TASK_MARKET_DATA,
                        "message": "потрібно вказати symbol і timeframe (або table_name)",
                    }],
                )
            table_name = f"{symbol}_{timeframe}"

        columns = package.params.get("columns") or list(self.DEFAULT_COLUMNS)
        limit = package.params.get("limit", self.DEFAULT_LIMIT)
        start_ms = package.params.get("start_ms")
        min_bars = package.params.get("min_bars")
        check_gaps = package.params.get("check_gaps", True)
        check_stale = package.params.get("check_stale", True)
        max_stale_bars = package.params.get("max_stale_bars", self.DEFAULT_MAX_STALE_BARS)
        include_passports = package.params.get("include_mosaic_passports", False)

        db = self._get_db()
        if not db.table_exists(table_name):
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": table_name,
                    "message": f"таблицю '{table_name}' не знайдено в базі даних",
                }],
            )

        # Повне читання без SQL WHERE timestamp <= X: у main.duckdb частина таблиць має
        # збій статистики DuckDB, через який SQL-фільтр за часом пропускає рядки (див. Pieces.py)
        df = db.get_range(table_name, columns=columns)
        if df is None or df.empty:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": table_name,
                    "message": f"таблиця '{table_name}' порожня",
                }],
            )

        facts = []
        errors = []

        # 1. Очищення від рядків із пропусками часу або цін
        check_cols = [c for c in ["timestamp"] + list(columns) if c in df.columns]
        bad_mask = df[check_cols].isna().any(axis=1)
        if bad_mask.any():
            dropped = int(bad_mask.sum())
            df = df[~bad_mask]
            facts.append({
                "code": self.FACT_BAD_ROWS_DROPPED,
                "severity": "info",
                "details": {"table": table_name, "dropped_rows": dropped},
            })

        # 2. Суворе обрізання за часом <= package.as_of (неможливо підглянути в майбутнє)
        if package.as_of > 0:
            df = df[df["timestamp"] <= package.as_of]
        if start_ms is not None:
            df = df[df["timestamp"] >= int(start_ms)]

        if df.empty:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": table_name,
                    "message": f"немає свічок для '{table_name}' станом на as_of={package.as_of}",
                }],
            )

        # 3. Прибирання дублікатів timestamp, сортування та обмеження вікна limit
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
        if limit is not None and int(limit) > 0:
            df = df.iloc[-int(limit):]
        df = df.reset_index(drop=True)

        # 4. Перевірка якості даних (прогалини, свіжість, мінімальна кількість свічок)
        tf_ms = timeframe_to_ms(timeframe) if timeframe else None
        if tf_ms is not None:
            if check_gaps and len(df) >= 2:
                real_gaps = self._find_slice_gaps(df, table_name, tf_ms)
                if real_gaps:
                    facts.append({
                        "code": self.FACT_DATA_GAPS,
                        "severity": "warning",
                        "details": {
                            "table": table_name,
                            "gaps_count": len(real_gaps),
                            "gaps": real_gaps[:10],
                        },
                    })

            if check_stale and package.as_of > 0:
                last_ts = int(df["timestamp"].iloc[-1])
                lag_ms = package.as_of - last_ts
                if lag_ms > int(max_stale_bars) * tf_ms:
                    expected_close = self._get_gap_analyzer().is_expected_gap(
                        last_ts, package.as_of, table_name, tf_ms
                    )
                    if not expected_close:
                        facts.append({
                            "code": self.FACT_STALE_DATA,
                            "severity": "warning",
                            "details": {
                                "table": table_name,
                                "last_timestamp": last_ts,
                                "as_of": package.as_of,
                                "lag_bars": int(lag_ms // tf_ms),
                            },
                        })

        if min_bars is not None and len(df) < int(min_bars):
            facts.append({
                "code": self.FACT_INSUFFICIENT_BARS,
                "severity": "warning",
                "details": {
                    "table": table_name,
                    "bars": len(df),
                    "min_bars": int(min_bars),
                },
            })

        result_payload = {
            "symbol": symbol,
            "timeframe": timeframe,
            "table_name": table_name,
            "bars_count": len(df),
            "first_timestamp": int(df["timestamp"].iloc[0]),
            "last_timestamp": int(df["timestamp"].iloc[-1]),
            "data": df,
        }

        # 5. За потреби — одразу додаємо підтверджені паспорти Мозаїки з БД
        if include_passports:
            try:
                passports = self._read_mosaic_passports(
                    db=db,
                    symbol=symbol,
                    timeframe=timeframe,
                    include_universal=package.params.get("include_universal", True),
                )
                result_payload["passports"] = passports
            except Exception as e:
                errors.append({
                    "target": self.MOSAIC_TABLE,
                    "message": f"не вдалося прочитати паспорти Мозаїки: {e}",
                })

        status = PACKAGE_STATUS["STATUS_PARTIAL"] if errors else PACKAGE_STATUS["STATUS_COMPLETED"]
        return package.to_result(
            status=status,
            payload=result_payload,
            facts=facts,
            error=errors,
        )

    #------------------------------
    # Задача 2: Окреме читання паспортів Мозаїки
    #------------------------------

    def _handle_mosaic_passports(self, package: Package) -> Package:
        "Повертає список підтверджених паспортів Мозаїки (status == 'mosaic') для активу й ТФ"
        symbol = package.payload.get("symbol") or package.params.get("symbol")
        timeframe = package.payload.get("timeframe") or package.params.get("timeframe")
        include_universal = package.params.get("include_universal", True)

        db = self._get_db()
        passports = self._read_mosaic_passports(
            db=db,
            symbol=symbol,
            timeframe=timeframe,
            include_universal=include_universal,
        )

        return package.to_result(
            status=PACKAGE_STATUS["STATUS_COMPLETED"],
            payload={
                "symbol": symbol,
                "timeframe": timeframe,
                "passports_count": len(passports),
                "passports": passports,
            },
            facts=[],
            error=[],
        )

    #------------------------------
    # Задача 3: Перелік доступних активів у базі
    #------------------------------

    def _handle_available_assets(self, package: Package) -> Package:
        "Повертає перелік таблиць свічок / символів у базі (за всіма або конкретним ТФ)"
        timeframe = package.payload.get("timeframe") or package.params.get("timeframe")
        db = self._get_db()
        tables = [t for t in db.get_all_tables() if t != self.MOSAIC_TABLE]

        assets = []
        suffix = f"_{timeframe}" if timeframe else None
        for tbl in sorted(tables):
            if suffix:
                if tbl.endswith(suffix):
                    assets.append(tbl[:-len(suffix)])
            else:
                assets.append(tbl)

        return package.to_result(
            status=PACKAGE_STATUS["STATUS_COMPLETED"],
            payload={
                "timeframe": timeframe,
                "count": len(assets),
                "assets": assets,
            },
            facts=[],
            error=[],
        )

    #------------------------------
    # Внутрішні помічники
    #------------------------------

    def _find_slice_gaps(self, df: pd.DataFrame, table_name: str, timeframe_ms: int) -> list:
        "Шукає справжні прогалини часу на вже завантаженому зрізі свічок (з урахуванням вихідних/свят)"
        ts = df["timestamp"].to_numpy(dtype="int64")
        diffs = ts[1:] - ts[:-1]
        gap_indices = (diffs > timeframe_ms).nonzero()[0]
        if len(gap_indices) == 0:
            return []

        raw_gaps = [
            {"gap_start": int(ts[i]), "gap_end": int(ts[i + 1])}
            for i in gap_indices
        ]
        return self._get_gap_analyzer().filter_real_gaps(
            raw_gaps,
            asset_name=table_name,
            timeframe_ms=timeframe_ms,
        )

    def _read_mosaic_passports(
        self,
        db: DataBaseManager,
        symbol: str = None,
        timeframe: str = None,
        include_universal: bool = True,
    ) -> list:
        "Читає з БД підтверджені паспорти Мозаїки без запису/створення таблиць (read-only)"
        if not db.table_exists(self.MOSAIC_TABLE):
            return []

        df = db.get_data_as_dataframe(self.MOSAIC_TABLE)
        if df is None or df.empty:
            return []

        df = df[df["status"] == self.MOSAIC_CONFIRMED_STATUS]
        if timeframe is not None and len(df):
            df = df[df["timeframe"] == timeframe]

        if symbol is not None and len(df):
            def matches(scope):
                if scope == symbol:
                    return True
                if include_universal and isinstance(scope, str) and scope.startswith("ALL:"):
                    members = [s.strip() for s in scope[4:].split(",") if s.strip()]
                    return (symbol in members) if members else True
                return False

            df = df[[matches(sc) for sc in df["scope"]]]

        if df.empty:
            return []

        records = []
        for _, row in df.iterrows():
            item = {}
            for col in df.columns:
                val = row[col]
                item[col] = None if pd.isna(val) else (val.item() if hasattr(val, "item") else val)
            records.append(item)
        return records
