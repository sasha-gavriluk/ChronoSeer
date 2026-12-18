import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from core.Logger import get_logger
from core.Package import Package, PACKAGE_STATUS
from core.DispatcherCommands import (
    TRIP_STATUS,
    MODE_PARALLEL,
    build_route,
    evaluate_gate,
)
from data.DataProvider import DataProvider
from algorithms.DataProcessingManager import DataProcessingManager

log = get_logger(__name__)

#==============================
# Диспетчер (Центр управління та маршрутизатор)
#==============================
#
# Чистий маршрутизатор системи:
#   - НЕ містить жодної ринкової, математичної чи SQL-логіки;
#   - знає лише реєстр підключених виконавців (хто яку task обслуговує);
#   - будує маршрут за командою з DispatcherCommands, веде рейс по етапах
#     (прямих послідовних або паралельних) і перевіряє «Ворота узгодженості»;
#   - якщо ворота блокують етап — відкидає хвіст маршруту (або перемикає на reroute),
#     щоб биті чи суперечливі дані не потрапили до «Головного мозку» або користувача.
#==============================


class Dispatcher:
    "Єдиний центр маршрутизації пакетів, контролю воріт та паралельного запуску рейсів"

    #------------------------------
    # Ініціалізація та реєстр виконавців
    #------------------------------

    def __init__(
        self,
        max_workers: int = 4,
        data_provider: DataProvider = None,
        processing_manager: DataProcessingManager = None,
    ):
        """
        :param max_workers: кількість паралельних потоків для одночасних модулів або рейсів
        :param data_provider: постачальник даних (None — створюється стандартний DataProvider)
        :param processing_manager: міст алгоритмів (None — створюється стандартний DataProcessingManager)
        """
        if not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers має бути цілим числом >= 1")

        self.max_workers = max_workers
        self._executors = {}        # {назва_виконавця: об'єкт з методом process_package}
        self._task_routing = {}     # {назва_задачі: назва_виконавця}

        self.register_executor("data_provider", data_provider or DataProvider())
        self.register_executor("algorithms", processing_manager or DataProcessingManager())

    def register_executor(self, name: str, executor):
        """
        Реєструє виконавця задач у Диспетчері.
        Виконавець має містити властивість supported_tasks і метод process_package(Package) -> Package.
        """
        if not hasattr(executor, "process_package") or not hasattr(executor, "supported_tasks"):
            raise TypeError(f"Виконавець '{name}' має реалізовувати supported_tasks і process_package()")

        self._executors[name] = executor
        for task_name in executor.supported_tasks:
            self._task_routing[task_name] = name

    @property
    def registered_tasks(self) -> dict:
        "Карта зареєстрованих задач: {task: виконавець}"
        return dict(self._task_routing)

    #------------------------------
    # Головний вхід: виконання однієї команди (рейсу)
    #------------------------------

    def execute(
        self,
        command: str,
        payload: dict = None,
        params: dict = None,
        as_of: int = None,
        strict_gates: bool = True,
        gate_options: dict = None,
        trip_id: str = None,
    ) -> dict:
        """
        Запускає повний рейс за командою та повертає зведений звіт рейсу.

        :param command: назва команди з DispatcherCommands (list_assets, get_data, run_module, analyze_asset, custom_route)
        :param payload: початкові дані рейсу (напр. {'symbol': 'BTCUSDT', 'timeframe': '1h'})
        :param params: параметри команди та модулів
        :param as_of: час зрізу в мс UTC (None — поточний час системи)
        :param strict_gates: True — бойові ворота; False — м'який режим для досліджень у Пісочниці
        :param gate_options: додаткові налаштування воріт (напр. {'ignore_facts': ['STALE_DATA']})
        :param trip_id: власний ідентифікатор рейсу (None — генерується автоматично)
        """
        trip_id = trip_id or f"trip-{uuid.uuid4().hex[:8]}"
        as_of = int(time.time() * 1000) if as_of is None else as_of
        shared_payload = dict(payload) if payload is not None else {}
        params = dict(params) if params is not None else {}

        try:
            route = build_route(command=command, payload=shared_payload, params=params)
        except Exception as e:
            return {
                "trip_id": trip_id,
                "command": command,
                "as_of": as_of,
                "status": TRIP_STATUS["FAILED"],
                "ready_for_brain": False,
                "blocked_reason": None,
                "payload": shared_payload,
                "facts": [],
                "errors": [{"step": "route_builder", "error": {"message": str(e)}}],
                "trace": [],
                "skipped_stages": [],
            }

        all_facts = []
        all_errors = []
        trace = []
        skipped_stages = []
        had_partial_or_failure = False
        blocked_reason = None

        # Базова таблиця свічок і спільні дані рейсу, які поповнюються від етапу до етапу
        base_frame = shared_payload.get("data").copy() if isinstance(shared_payload.get("data"), pd.DataFrame) else None
        extra_columns = []  # [(col_name, Series)] у порядку етапів та кроків

        stage_idx = 0
        while stage_idx < len(route):
            stage = route[stage_idx]
            mode = stage["mode"]
            steps = stage["steps"]
            gate_name = stage["gate"]

            # 1. Формуємо пакети-завдання для всіх кроків поточного етапу
            step_tasks = []
            for step_num, step in enumerate(steps, start=1):
                task_name = step["task"]
                step_params = dict(step.get("params") or {})
                step_payload = self._prepare_step_payload(shared_payload, base_frame, step_params)

                pkg_task = Package.create_task(
                    task_id=f"{trip_id}:s{stage_idx + 1}.{step_num}:{task_name}",
                    as_of=as_of,
                    task=task_name,
                    payload=step_payload,
                    params=step_params,
                )
                step_tasks.append((task_name, pkg_task))

            # 2. Виконуємо етап: паралельно або послідовно
            stage_results = self._run_stage_tasks(mode, step_tasks)

            # 3. Збираємо факти, помилки та результати етапу в контекст рейсу
            step_traces = []
            for task_name, res_pkg in stage_results:
                if res_pkg.status in (PACKAGE_STATUS["STATUS_PARTIAL"], PACKAGE_STATUS["STATUS_FAILED"]):
                    had_partial_or_failure = True

                for f in res_pkg.task_result.get("facts", []):
                    all_facts.append({"step": task_name, "fact": f})
                for err in res_pkg.task_result.get("error", []):
                    all_errors.append({"step": task_name, "error": err})

                if res_pkg.status != PACKAGE_STATUS["STATUS_FAILED"]:
                    base_frame = self._merge_step_payload(
                        task_name=task_name,
                        res_payload=res_pkg.payload,
                        shared_payload=shared_payload,
                        base_frame=base_frame,
                        extra_columns=extra_columns,
                    )

                step_traces.append({
                    "task": task_name,
                    "task_id": res_pkg.task_id,
                    "status": res_pkg.status,
                    "facts_count": len(res_pkg.task_result.get("facts", [])),
                    "errors_count": len(res_pkg.task_result.get("error", [])),
                })

            # 4. Перевірка «Воріт узгодженості» після етапу
            gate_verdict = evaluate_gate(
                gate_name=gate_name,
                stage_results=stage_results,
                strict_gates=strict_gates,
                gate_options=gate_options,
            )

            trace.append({
                "stage": stage_idx + 1,
                "mode": mode,
                "steps": step_traces,
                "gate": {k: v for k, v in gate_verdict.items() if k != "reroute"},
                "rerouted": bool(gate_verdict.get("reroute")),
            })

            # Динамічна перемаршрутизація (якщо правило воріт запропонувало інший хвіст)
            if gate_verdict.get("reroute"):
                route = route[:stage_idx + 1] + list(gate_verdict["reroute"])
                stage_idx += 1
                continue

            # Якщо ворота закриті — відкидаємо весь хвіст маршруту і зупиняємо рейс
            if not gate_verdict["allow"]:
                blocked_reason = gate_verdict["reason"]
                skipped_stages = [
                    [s["task"] for s in tail_stage["steps"]]
                    for tail_stage in route[stage_idx + 1:]
                ]
                log.info(
                    "Рейс %s (%s) зупинено на етапі %s (%s): %s",
                    trip_id, command, stage_idx + 1, gate_name, blocked_reason,
                )
                break

            stage_idx += 1

        # 5. Складаємо об'єднану таблицю свічок + усіх нових колонок
        if base_frame is not None:
            combined = base_frame.copy()
            for col_name, series in extra_columns:
                combined[col_name] = series
            shared_payload["data"] = combined

        if blocked_reason is not None:
            final_status = TRIP_STATUS["BLOCKED"]
            ready_for_brain = False
        elif had_partial_or_failure:
            final_status = TRIP_STATUS["PARTIAL"]
            ready_for_brain = True
        else:
            final_status = TRIP_STATUS["COMPLETED"]
            ready_for_brain = True

        return {
            "trip_id": trip_id,
            "command": command,
            "as_of": as_of,
            "status": final_status,
            "ready_for_brain": ready_for_brain,
            "blocked_reason": blocked_reason,
            "payload": shared_payload,
            "facts": all_facts,
            "errors": all_errors,
            "trace": trace,
            "skipped_stages": skipped_stages,
        }

    #------------------------------
    # Паралельний запуск кількох рейсів (напр. по списку монет)
    #------------------------------

    def execute_many(self, requests: list) -> list:
        """
        Виконує кілька незалежних рейсів паралельно (з обмеженням self.max_workers).

        Кожен елемент requests — словник аргументів для execute():
          {'command': 'analyze_asset', 'payload': {'symbol': 'BTCUSDT', 'timeframe': '1h'}, ...}
        Повертає список звітів у тому ж порядку, що й requests.
        """
        if not requests:
            return []
        if len(requests) == 1 or self.max_workers == 1:
            return [self.execute(**req) for req in requests]

        workers = min(self.max_workers, len(requests))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.execute, **req) for req in requests]
            return [f.result() for f in futures]

    #------------------------------
    # Внутрішня механіка відправки пакетів і злиття даних
    #------------------------------

    def _run_stage_tasks(self, mode: str, step_tasks: list) -> list:
        "Виконує кроки одного етапу послідовно або паралельно"
        if mode == MODE_PARALLEL and len(step_tasks) > 1 and self.max_workers > 1:
            workers = min(self.max_workers, len(step_tasks))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    (task_name, pool.submit(self._dispatch_single_package, pkg))
                    for task_name, pkg in step_tasks
                ]
                return [(task_name, fut.result()) for task_name, fut in futures]

        return [(task_name, self._dispatch_single_package(pkg)) for task_name, pkg in step_tasks]

    def _dispatch_single_package(self, package: Package) -> Package:
        "Маршрутизує один Package до зареєстрованого виконавця"
        task_name = package.task_result["task"]
        executor_name = self._task_routing.get(task_name)
        if executor_name is None:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": task_name,
                    "message": f"у Диспетчері немає виконавця для задачі '{task_name}'",
                }],
            )

        executor = self._executors[executor_name]
        try:
            return executor.process_package(package)
        except Exception as e:
            return package.to_result(
                status=PACKAGE_STATUS["STATUS_FAILED"],
                error=[{
                    "target": task_name,
                    "message": f"збій виконавця '{executor_name}': {type(e).__name__}: {e}",
                }],
            )

    @staticmethod
    def _prepare_step_payload(shared_payload: dict, base_frame: pd.DataFrame | None, step_params: dict) -> dict:
        "Готує ізольований payload для чергового кроку без можливості зіпсувати спільні дані"
        step_payload = {k: v for k, v in shared_payload.items() if k != "data"}
        if base_frame is not None:
            # copy(deep=False) у pandas CoW миттєвий і безпечний при паралельному читанні
            step_payload["data"] = base_frame.copy(deep=False)

        # Якщо DataProvider уже дістав паспорти Мозаїки, а в параметрах кроку їх явно не задали —
        # вони вже доступні в step_payload['passports']
        return step_payload

    @staticmethod
    def _merge_step_payload(
        task_name: str,
        res_payload: dict,
        shared_payload: dict,
        base_frame: pd.DataFrame | None,
        extra_columns: list,
    ) -> pd.DataFrame | None:
        "Акуратно переносить метадані та нові стовпці DataFrame із відповіді кроку у зведений стан рейсу"
        for key, value in res_payload.items():
            if key == "data":
                continue
            shared_payload[key] = value

        frame = res_payload.get("data")
        if isinstance(frame, pd.DataFrame):
            if base_frame is None or task_name == "market_data":
                base_frame = frame.copy()
            else:
                for col in frame.columns:
                    extra_columns.append((col, frame[col].copy()))
        return base_frame
