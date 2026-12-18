import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#==============================
# Пакет системи (Task / Result)
#==============================
#
# Єдиний транспорт між Диспетчером і модулями («накладна + вантаж»).
# Один клас обслуговує обидва напрямки:
#   - Запит (Task):      task_result = {"task": "<назва або дія>"}
#   - Відповідь (Result): task_result = {"facts": [...], "error": [...]}
#
# У межах одного процесу payload може тримати живий pandas.DataFrame без витрат
# на перетворення. Під час серіалізації в JSON (to_json / from_json) таблиці
# DataFrame та типи NumPy автоматично пакуються у валідний JSON і відновлюються назад.
#==============================

PACKAGE_STATUS = {
    "STATUS_PENDING"             : "Pending",       # Очікує
    "STATUS_PROCESSING"          : "Processing",    # В роботі
    "STATUS_COMPLETED"           : "Completed",     # Завершено
    "STATUS_FAILED"              : "Failed",        # Помилка
    "STATUS_PARTIAL"             : "Partial",       # Частковий
}

ALLOWED_KEYS_RESULT = {"facts", "error"}
ALLOWED_KEYS_TASK = {"task"}

_DATAFRAME_TAG = "dataframe"


#------------------------------
# Пакування / розпакування даних для JSON
#------------------------------

def _encode_value(value, serialize_frames: bool):
    "Перетворює вкладені значення (DataFrame, типи NumPy, NaN) у JSON-безпечний вигляд"
    if isinstance(value, pd.DataFrame):
        if not serialize_frames:
            return value
        return _dataframe_to_dict(value)

    if isinstance(value, dict):
        return {str(k): _encode_value(v, serialize_frames) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_encode_value(v, serialize_frames) for v in value]

    if isinstance(value, np.ndarray):
        return [_encode_value(v, serialize_frames) for v in value.tolist()]

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, (float, np.floating)):
        val = float(value)
        return None if (math.isnan(val) or math.isinf(val)) else val

    if value is pd.NA:
        return None

    return value


def _decode_value(value):
    "Відновлює вкладені структури (зокрема DataFrame) після читання зі словника або JSON"
    if isinstance(value, dict):
        if value.get("__type__") == _DATAFRAME_TAG:
            return _dict_to_dataframe(value)
        return {k: _decode_value(v) for k, v in value.items()}

    if isinstance(value, list):
        return [_decode_value(v) for v in value]

    return value


def _dataframe_to_dict(df: pd.DataFrame) -> dict:
    "Пакує DataFrame у компактний JSON-сумісний словник зі збереженням колонок, типів та нестандартного індексу"
    columns = [str(c) for c in df.columns]
    dtypes = {str(c): str(df[c].dtype) for c in df.columns}
    rows = [
        [_encode_value(cell, serialize_frames=True) for cell in row]
        for row in df.itertuples(index=False, name=None)
    ]
    out = {
        "__type__": _DATAFRAME_TAG,
        "columns": columns,
        "dtypes": dtypes,
        "data": rows,
    }
    is_default_index = (
        isinstance(df.index, pd.RangeIndex)
        and df.index.start == 0
        and df.index.step == 1
    )
    if not is_default_index:
        out["index"] = [_encode_value(i, serialize_frames=True) for i in df.index.tolist()]
    return out


def _dict_to_dataframe(raw: dict) -> pd.DataFrame:
    "Відновлює DataFrame зі словника, створеного _dataframe_to_dict"
    required = {"__type__", "columns", "data"}
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"Пошкоджений блок DataFrame, бракує ключів: {missing}")

    columns = raw["columns"]
    rows = raw["data"]
    dtypes = raw.get("dtypes") or {}
    index = raw.get("index")

    df = pd.DataFrame(rows, columns=columns, index=index)
    for col, dtype_name in dtypes.items():
        if col not in df.columns:
            continue
        # Якщо в цілочисельній колонці після JSON опинився None (пропуск) — беремо Int64 або float
        if df[col].isna().any() and dtype_name.startswith(("int", "uint")):
            dtype_name = "Int64"
        try:
            df[col] = df[col].astype(dtype_name)
        except (ValueError, TypeError):
            pass
    return df


#==============================
# Клас Package
#==============================

@dataclass
class Package:
    """
    В основі системи лежить поняття ПАКЕТ.
    Пакет — це одиниця роботи системи, яка містить усі дані, необхідні для її виконання.

    Клас використовується як для Task (запит до модуля), так і для Result (відповідь модуля):
      - task_id        — ідентифікатор запиту / рейсу
      - as_of          — час зрізу даних (мілісекунди UTC)
      - status         — поточний статус пакета (значення з PACKAGE_STATUS)
      - task_result    — {"task": ...} для запиту або {"facts": [...], "error": [...]} для відповіді
      - payload        — робочі дані (символ, таймфрейм, DataFrame свічок / результатів)
      - params         — параметри виконання для модуля
      - schema_version — версія схеми пакета
    """

    task_id: str
    as_of: int
    status: str
    task_result: dict
    payload: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    schema_version: int = 1

    #------------------------------
    # Ініціалізація та валідація
    #------------------------------

    def __post_init__(self):
        self.validation()

    def validation(self):
        "Перевіряє цілісність полів і структуру пакета"
        # 1. Перевірка task_id на непорожній рядок
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id має бути непорожнім рядком")

        # 2. Перевірка as_of (у Python bool є підкласом int, тому відсікаємо bool окремо)
        if isinstance(self.as_of, bool) or not isinstance(self.as_of, int) or self.as_of < 0:
            raise ValueError("as_of має бути цілим невід'ємним числом (мілісекунди UTC)")

        # 3. Перевірка status на допустимі значення
        if self.status not in PACKAGE_STATUS.values():
            raise ValueError(f"Невідомий статус: {self.status}")

        # 4. Перевірка словників на тип dict
        if not isinstance(self.task_result, dict):
            raise TypeError("task_result має бути словником")
        if not isinstance(self.payload, dict):
            raise TypeError("payload має бути словником")
        if not isinstance(self.params, dict):
            raise TypeError("params має бути словником")

        # 5. Перевірка структури task_result (або запит, або відповідь)
        keys = self.task_result.keys()
        is_valid = (keys == ALLOWED_KEYS_RESULT) or (keys == ALLOWED_KEYS_TASK)
        if not is_valid:
            raise ValueError("У task_result має бути або ключ {'task'}, або два ключі {'facts', 'error'}")

        if keys == ALLOWED_KEYS_RESULT:
            if not isinstance(self.task_result["facts"], list):
                raise TypeError("Поле task_result['facts'] має бути списком")
            if not isinstance(self.task_result["error"], list):
                raise TypeError("Поле task_result['error'] має бути списком")
        else:
            task_name = self.task_result["task"]
            if not isinstance(task_name, str) or not task_name.strip():
                raise ValueError("Поле task_result['task'] має бути непорожнім рядком")

        # 6. Перевірка schema_version
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int) or self.schema_version < 1:
            raise ValueError("schema_version має бути цілим числом >= 1")

    #------------------------------
    # Роль пакета та зручні фабрики
    #------------------------------

    @property
    def is_task(self) -> bool:
        "True, якщо пакет є вхідним завданням для модуля"
        return self.task_result.keys() == ALLOWED_KEYS_TASK

    @property
    def is_result(self) -> bool:
        "True, якщо пакет є відповіддю модуля"
        return self.task_result.keys() == ALLOWED_KEYS_RESULT

    @classmethod
    def create_task(
        cls,
        task_id: str,
        as_of: int,
        task: str,
        payload: dict = None,
        params: dict = None,
        status: str = None,
        schema_version: int = 1,
    ) -> "Package":
        "Створює новий пакет-завдання (за замовчуванням у статусі Pending)"
        return cls(
            task_id=task_id,
            as_of=as_of,
            status=status if status is not None else PACKAGE_STATUS["STATUS_PENDING"],
            task_result={"task": task},
            payload=dict(payload) if payload is not None else {},
            params=dict(params) if params is not None else {},
            schema_version=schema_version,
        )

    def to_result(
        self,
        status: str,
        payload: dict = None,
        facts: list = None,
        error: list = None,
    ) -> "Package":
        "Формує новий пакет-відповідь на основі цього завдання без зміни вхідного пакета"
        return Package(
            task_id=self.task_id,
            as_of=self.as_of,
            status=status,
            task_result={
                "facts": list(facts) if facts is not None else [],
                "error": list(error) if error is not None else [],
            },
            payload=dict(payload) if payload is not None else {},
            params=dict(self.params),
            schema_version=self.schema_version,
        )

    #------------------------------
    # Перетворення у словник та JSON
    #------------------------------

    def to_dict(self, serialize_frames: bool = False) -> dict:
        """
        Перетворює пакет у словник.

        :param serialize_frames: False — залишає живий DataFrame у пам'яті (швидко в одному процесі);
                                 True — пакує DataFrame і типи NumPy для чистого JSON
        """
        self.validation()
        return {
            "task_id": self.task_id,
            "schema_version": self.schema_version,
            "as_of": self.as_of,
            "status": self.status,
            "task_result": _encode_value(self.task_result, serialize_frames=serialize_frames),
            "payload": _encode_value(self.payload, serialize_frames=serialize_frames),
            "params": _encode_value(self.params, serialize_frames=serialize_frames),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Package":
        "Відновлює та валідує Package зі словника (автоматично розпаковує DataFrame)"
        if not isinstance(data, dict):
            raise TypeError("Для створення Package очікувався словник (dict)")

        decoded = {k: _decode_value(v) for k, v in data.items()}
        return cls(**decoded)

    def to_json(self, indent: int = None) -> str:
        "Серіалізує пакет у строгий JSON-рядок (із підтримкою кирилиці, DataFrame та NaN -> null)"
        data = self.to_dict(serialize_frames=True)
        return json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False)

    @classmethod
    def from_json(cls, raw_json: str) -> "Package":
        "Відновлює та валідує Package із JSON-рядка"
        if not isinstance(raw_json, str):
            raise TypeError("Для створення Package очікувався JSON-рядок (str)")
        data = json.loads(raw_json)
        return cls.from_dict(data)
