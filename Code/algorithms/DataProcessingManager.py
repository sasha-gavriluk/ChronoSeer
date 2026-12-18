import pandas as pd

from core.Package import Package, PACKAGE_STATUS
from algorithms.indicators.IndicatorProcessor import IndicatorProcessor
from algorithms.patterns.PatternDetector import PatternDetector
from algorithms.smc.AlgorithmProcessor import AlgorithmProcessor
from algorithms.mosaic.combat.MosaicProcessor import MosaicProcessor

#==============================
# Міст між Диспетчером і модулями логіки (без доступу до БД)
#==============================
#
# DataProcessingManager — єдиний у папці algorithms, хто знає про Package.
# Увесь бойовий контур працює ВИКЛЮЧНО з даними, які вже передані всередині Пакета
# (жодних прямих звернень до DataBaseManager).
#
# Підтримувані бойові задачі:
#   - 'indicators' — технічні індикатори (IndicatorProcessor)
#   - 'patterns'   — свічкові патерни (PatternDetector)
#   - 'smc'        — рівні, структура, OB, FVG, WCE/NGram (AlgorithmProcessor)
#   - 'mosaic'     — бойова перевірка паспортів/формул Мозаїки (MosaicProcessor)
#==============================


class DataProcessingManager:
    "Приймає завдання у вигляді Package, викликає потрібний модуль логіки й пакує відповідь"

    #------------------------------
    # Назви задач (реєстр робочих)
    #------------------------------

    TASK_INDICATORS = "indicators"
    TASK_PATTERNS = "patterns"
    TASK_SMC = "smc"
    TASK_MOSAIC = "mosaic"
    # TASK_MOSAIC_GENESIS = "mosaic_genesis"  # зарезервовано під фабрику Мозаїки (див. закоментований метод нижче)

    def __init__(self):
        self._workers = {
            self.TASK_INDICATORS: self._run_indicators,
            self.TASK_PATTERNS: self._run_patterns,
            self.TASK_SMC: self._run_smc,
            self.TASK_MOSAIC: self._run_mosaic,
        }

    @property
    def supported_tasks(self) -> tuple:
        "Перелік задач, які зараз підтримує бойовий міст"
        return tuple(self._workers.keys())

    #------------------------------
    # Головний вхід для пакетів
    #------------------------------

    def process_package(self, package: Package) -> Package:
        "Приймає вхідний Package (Task), виконує потрібний модуль і повертає Package (Result)"
        if not isinstance(package, Package):
            raise TypeError("DataProcessingManager очікує об'єкт класу Package")

        if not package.is_task:
            raise ValueError("На вхід DataProcessingManager має надходити пакет-завдання (is_task=True)")

        task_name = package.task_result["task"]
        worker = self._workers.get(task_name)
        if worker is None:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": task_name,
                    "message": f"задача '{task_name}' не зареєстрована в DataProcessingManager",
                }],
            )

        try:
            return worker(package)
        except Exception as e:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": task_name,
                    "message": f"непередбачена помилка виконання: {type(e).__name__}: {e}",
                }],
            )

    #------------------------------
    # Бойові робочі модулі (усі дані приходять у Package)
    #------------------------------

    def _run_indicators(self, package: Package) -> Package:
        "Робочий: технічні індикатори (IndicatorProcessor)"
        items = package.params.get("indicators")
        return self._execute_dataframe_worker(
            package=package,
            error_key="indicator",
            build_processor=lambda data, out: IndicatorProcessor(
                data=data,
                processed_data=out,
                indicators_params=items,
            ),
        )

    def _run_patterns(self, package: Package) -> Package:
        "Робочий: свічкові патерни (PatternDetector)"
        items = package.params.get("patterns")
        return self._execute_dataframe_worker(
            package=package,
            error_key="pattern",
            build_processor=lambda data, out: PatternDetector(
                data=data,
                processed_data=out,
                pattern_params=items,
            ),
        )

    def _run_smc(self, package: Package) -> Package:
        "Робочий: структура ринку, рівні, OB, FVG, WCE/NGram (AlgorithmProcessor)"
        items = package.params.get("smc") if "smc" in package.params else package.params.get("algorithms")
        fractal_window = package.params.get("fractal_window", 2)
        return self._execute_dataframe_worker(
            package=package,
            error_key="algorithm",
            build_processor=lambda data, out: AlgorithmProcessor(
                data=data,
                processed_data=out,
                algorithm_params=items,
                fractal_window=fractal_window,
            ),
        )

    def _run_mosaic(self, package: Package) -> Package:
        "Робочий: бойове застосування Мозаїки на паспортах/формулах із пакета (MosaicProcessor)"
        if "mosaic" in package.params:
            mosaic_params = package.params.get("mosaic")
        elif "passports" in package.params or "formulas" in package.params:
            mosaic_params = package.params
        elif "passports" in package.payload:
            mosaic_params = {
                "passports": package.payload["passports"],
                **{k: package.params[k] for k in ("kind", "measure", "include_universal") if k in package.params},
            }
        else:
            mosaic_params = None

        symbol = package.payload.get("symbol") or package.params.get("symbol")
        timeframe = package.payload.get("timeframe") or package.params.get("timeframe")
        return self._execute_dataframe_worker(
            package=package,
            error_key="mosaic",
            exclude_payload_keys=("data", "passports"),
            extra_payload=lambda report: {"checked_patterns": report.get("checked_count", 0)},
            build_processor=lambda data, out: MosaicProcessor(
                data=data,
                processed_data=out,
                mosaic_params=mosaic_params,
                symbol=symbol,
                timeframe=timeframe,
            ),
        )

    #------------------------------
    # Фабрика Мозаїки («дні оновлення мозку») — ПОТРЕБУЄ ДОРОБКИ
    #------------------------------
    #
    # TODO: На відміну від бойових модулів вище (які працюють суто в пам'яті з одним пакетом),
    # фабрика Мозаїки (algorithms/mosaic/genesis/Genesis.py) потребує:
    #   1. прямого або сервісного доступу до бази даних (читання всієї історії багатьох монет
    #      через Pieces та запис нових/оновлених паспортів у таблицю mosaic_patterns через Archive);
    #   2. окремого режиму запуску на «дні оновлення мозку» (довгі фонові задачі run / tools / revive,
    #      контроль часу виконання, блокувань DuckDB та звітності прогресу для Диспетчера).
    # Тому метод залишено закоментованим до узгодження архітектури сервісу оновлення бази знань.
    #
    # def _run_mosaic_genesis(self, package: Package) -> Package:
    #     "Запуск фабрики Мозаїки (Genesis.process_data) під час оновлення бази патернів"
    #     from algorithms.mosaic.genesis.Genesis import Genesis
    #
    #     genesis_params = package.params.get("mosaic_genesis") if "mosaic_genesis" in package.params else package.params
    #     symbols = package.payload.get("symbols") or package.payload.get("symbol") or genesis_params.get("symbols")
    #     timeframe = package.payload.get("timeframe") or genesis_params.get("timeframe")
    #     mode = genesis_params.get("mode")
    #
    #     report = Genesis.process_data(
    #         symbols=symbols,
    #         timeframe=timeframe,
    #         mode=mode,
    #         signals=genesis_params.get("signals"),
    #     )
    #     status = self._resolve_status(report["succeeded"], report["error"])
    #     result_payload = {k: v for k, v in package.payload.items() if k != "data"}
    #     result_payload["summaries"] = report["summaries"]
    #     return package.to_result(
    #         status=status,
    #         payload=result_payload,
    #         facts=report["facts"],
    #         error=report["error"],
    #     )

    #------------------------------
    # Спільне виконання та збірка відповіді
    #------------------------------

    def _execute_dataframe_worker(
        self,
        package: Package,
        error_key: str,
        build_processor,
        exclude_payload_keys: tuple = ("data",),
        extra_payload=None,
    ) -> Package:
        "Перевіряє вхідний DataFrame, запускає process_data() робочого та формує Package (Result)"
        data = package.payload.get("data")
        if not isinstance(data, pd.DataFrame) or data.empty:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    error_key: None,
                    "message": "у payload['data'] має бути непорожній DataFrame",
                }],
            )

        output_frame = pd.DataFrame(index=data.index)
        processor = build_processor(data, output_frame)
        report = processor.process_data()

        status = self._resolve_status(report["succeeded"], report["error"])

        # Переносимо метадані рейсу (symbol, timeframe тощо), окрім вхідної таблиці
        result_payload = {k: v for k, v in package.payload.items() if k not in exclude_payload_keys}
        if extra_payload is not None:
            result_payload.update(extra_payload(report))

        # За замовчуванням у відповідь кладемо лише нові пораховані колонки,
        # а якщо передано include_source=True — повну таблицю разом із вхідними свічками
        added_frame = report["data"][report["added_columns"]].copy()
        if package.params.get("include_source", False):
            full_frame = data.copy()
            for col in added_frame.columns:
                full_frame[col] = added_frame[col]
            result_payload["data"] = full_frame
        else:
            result_payload["data"] = added_frame

        return package.to_result(
            status=status,
            payload=result_payload,
            facts=report["facts"],
            error=report["error"],
        )

    @staticmethod
    def _resolve_status(succeeded: int, errors: list) -> str:
        "Визначає підсумковий статус пакета за кількістю успішних пунктів і помилок"
        if succeeded > 0 and not errors:
            return PACKAGE_STATUS["STATUS_COMPLETED"]
        if succeeded > 0 and errors:
            return PACKAGE_STATUS["STATUS_PARTIAL"]
        return PACKAGE_STATUS["STATUS_FAILED"]
