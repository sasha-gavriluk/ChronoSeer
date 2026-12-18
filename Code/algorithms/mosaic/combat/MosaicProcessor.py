import numpy as np
import pandas as pd

from algorithms.mosaic.Formula import Formula

#==============================
# Бойове застосування Мозаїки (без доступу до БД)
#==============================
#
# Повністю ізольований бойовий модуль (папка combat):
#   - НЕ імпортує DataBaseManager і НЕ ходить у базу даних;
#   - НЕ імпортує нічого з фабрики (mosaic/genesis);
#   - отримує свічки та список уже підтверджених паспортів (або формул) виключно з Пакета;
#   - обчислює всі формули зі спільним кешем і повертає стовпці Mosaic_* + факти
#     по патернах, які активні на останній свічці зрізу.
#==============================


class MosaicProcessor:
    "Швидка безбазова перевірка патернів Мозаїки на свічках поточного рейсу"

    #------------------------------
    # Ініціалізація
    #------------------------------

    def __init__(
        self,
        data: pd.DataFrame,
        processed_data: pd.DataFrame,
        mosaic_params=None,
        symbol: str = None,
        timeframe: str = None,
    ):
        self.data = data
        self.processed_data = processed_data
        self.mosaic_params = mosaic_params
        self.symbol = symbol
        self.timeframe = timeframe

    #------------------------------
    # Підготовка та фільтрація паспортів із пакета
    #------------------------------

    @staticmethod
    def _scope_matches(scope: str, symbol: str, include_universal: bool) -> bool:
        "Чи підходить паспорт із цим scope для вказаного активу symbol"
        if not symbol or not scope:
            return True
        if scope == symbol:
            return True
        if include_universal and isinstance(scope, str) and scope.startswith('ALL:'):
            members = [s.strip() for s in scope[4:].split(',') if s.strip()]
            return (symbol in members) if members else True
        return False

    @staticmethod
    def _opt_int(val):
        return None if val is None or pd.isna(val) else int(val)

    @staticmethod
    def _opt_float(val):
        return None if val is None or pd.isna(val) else float(val)

    def _normalize_items(self, raw_params, errors: list) -> tuple[list, bool]:
        """
        Розбирає вхідні параметри (список паспортів/формул або словник із фільтрами).

        :return: (список підготовлених кандидатів, чи був явно переданий порожній список паспортів)
        """
        if raw_params is None:
            errors.append({
                'mosaic': None,
                'message': 'не передано паспорти або формули мозаїки в параметрах пакета',
            })
            return [], False

        if isinstance(raw_params, (list, tuple)):
            items_source = list(raw_params)
            kind_filter = None
            measure_filter = None
            include_universal = True
            explicit_empty = (len(items_source) == 0)
        elif isinstance(raw_params, dict):
            has_passports = 'passports' in raw_params
            has_formulas = 'formulas' in raw_params
            if not has_passports and not has_formulas:
                errors.append({
                    'mosaic': None,
                    'message': "у параметрах mosaic очікується ключ 'passports' або 'formulas'",
                })
                return [], False

            items_source = []
            for key in ('passports', 'formulas'):
                if key not in raw_params or raw_params[key] is None:
                    continue
                if not isinstance(raw_params[key], (list, tuple)):
                    errors.append({
                        'mosaic': key,
                        'message': f"поле '{key}' має бути списком",
                    })
                else:
                    items_source.extend(raw_params[key])

            kind_filter = raw_params.get('kind')
            measure_filter = raw_params.get('measure')
            include_universal = raw_params.get('include_universal', True)
            explicit_empty = (len(items_source) == 0 and not errors)
        else:
            errors.append({
                'mosaic': None,
                'message': 'параметри mosaic мають бути списком або словником',
            })
            return [], False

        candidates = []
        custom_idx = 0

        for item in items_source:
            if isinstance(item, str):
                custom_idx += 1
                if not item.strip():
                    errors.append({
                        'mosaic': f'Mosaic_Custom_{custom_idx}',
                        'message': 'формула має бути непорожнім рядком',
                    })
                    continue
                candidates.append({
                    'pattern_id': None,
                    'column': f'Mosaic_Custom_{custom_idx}',
                    'formula': item.strip(),
                    'scope': self.symbol,
                    'timeframe': self.timeframe,
                    'kind': 'custom',
                    'measure': None,
                    'direction': None,
                    'struct_dir': None,
                    'reality': None,
                    'consequence': None,
                })
                continue

            if not isinstance(item, dict):
                errors.append({
                    'mosaic': str(item),
                    'message': 'елемент списку має бути словником паспорта або рядком формули',
                })
                continue

            # Якщо в паспорті присутній статус (напр. передали сирі рядки Archive) — беремо лише 'mosaic'
            status = item.get('status')
            if status is not None and status != 'mosaic':
                continue

            scope = item.get('scope')
            tf = item.get('timeframe')
            if self.timeframe and tf and tf != self.timeframe:
                continue
            if not self._scope_matches(scope, self.symbol, include_universal):
                continue

            kind = item.get('kind')
            measure = item.get('measure')
            if kind_filter is not None and kind != kind_filter:
                continue
            if measure_filter is not None and measure != measure_filter:
                continue

            raw_pid = item.get('id') if 'id' in item else item.get('pattern_id')
            pid = self._opt_int(raw_pid)
            if pid is not None:
                col_name = item.get('name') or f'Mosaic_{pid}'
            else:
                custom_idx += 1
                col_name = item.get('name') or f'Mosaic_Custom_{custom_idx}'

            formula_text = item.get('formula')
            if not isinstance(formula_text, str) or not formula_text.strip():
                errors.append({
                    'mosaic': f'id:{pid}' if pid is not None else col_name,
                    'message': 'у паспорті відсутній текст формули',
                })
                continue

            candidates.append({
                'pattern_id': pid,
                'column': col_name,
                'formula': formula_text.strip(),
                'scope': scope if scope is not None else self.symbol,
                'timeframe': tf if tf is not None else self.timeframe,
                'kind': kind,
                'measure': measure,
                'direction': self._opt_int(item.get('direction')),
                'struct_dir': self._opt_int(item.get('struct_dir')),
                'reality': self._opt_float(item.get('reality')),
                'consequence': self._opt_float(item.get('consequence')),
            })

        return candidates, (explicit_empty or (len(items_source) > 0 and len(candidates) == 0 and not errors))

    #------------------------------
    # Оркестратор бойової перевірки
    #------------------------------

    def process_data(self, mosaic_params=None) -> dict:
        """
        Обчислює паспорти / формули Мозаїки на свічках self.data (без звернень до БД).

        Формат mosaic_params:
          - список паспортів [{'id': 1, 'formula': 'c > SMA_20', ...}] або рядків ['RSI_14 < 30']
          - або словник {'passports': [...], 'formulas': [...], 'kind': ..., 'measure': ...}

        :return: {
            'data': self.processed_data,
            'added_columns': [назви колонок Mosaic_*],
            'checked_count': скільки патернів обчислено,
            'succeeded': кількість успішних операцій,
            'facts': [паспорти патернів, що активні на останній свічці],
            'error': [{'mosaic': ціль, 'message': причина}, ...]
        }
        """
        raw_params = mosaic_params if mosaic_params is not None else self.mosaic_params

        facts = []
        errors = []
        added_columns = []
        succeeded = 0

        candidates, valid_empty = self._normalize_items(raw_params, errors)

        # Якщо передано порожній список паспортів (для цієї монети/ТФ ще немає підтверджених патернів) —
        # це штатний завершений результат із 0 спрацювань
        if not candidates and valid_empty and not errors:
            return {
                'data': self.processed_data,
                'added_columns': [],
                'checked_count': 0,
                'succeeded': 1,
                'facts': [],
                'error': [],
            }

        shared_cache = {}
        for item in candidates:
            target_label = f"id:{item['pattern_id']}" if item['pattern_id'] is not None else item['column']
            cols_before = {c: self.processed_data[c].copy() for c in self.processed_data.columns}
            try:
                parsed = Formula(item['formula'])
                values = parsed.evaluate(self.data, shared_cache)
                col_name = item['column']
                self.processed_data[col_name] = values
                if col_name not in added_columns:
                    added_columns.append(col_name)
                succeeded += 1

                # Якщо патерн активний на останній свічці зрізу — додаємо факт для Диспетчера та ШІ
                if len(values) > 0 and not np.isnan(values[-1]) and values[-1] == 1.0:
                    episode_start = bool(len(values) < 2 or np.isnan(values[-2]) or values[-2] != 1.0)
                    facts.append({
                        'pattern_id': item['pattern_id'],
                        'column': col_name,
                        'formula': parsed.text,
                        'scope': item['scope'],
                        'timeframe': item['timeframe'],
                        'kind': item['kind'],
                        'measure': item['measure'],
                        'direction': item['direction'],
                        'struct_dir': item['struct_dir'],
                        'reality': item['reality'],
                        'consequence': item['consequence'],
                        'episode_start': episode_start,
                    })
            except KeyError as e:
                self._rollback_columns(cols_before)
                missing_col = e.args[0] if e.args else str(e)
                errors.append({
                    'mosaic': target_label,
                    'message': f'немає колонки {missing_col}',
                })
            except Exception as e:
                self._rollback_columns(cols_before)
                errors.append({
                    'mosaic': target_label,
                    'message': str(e),
                })

        return {
            'data': self.processed_data,
            'added_columns': added_columns,
            'checked_count': len(added_columns),
            'succeeded': succeeded,
            'facts': facts,
            'error': errors,
        }

    def _rollback_columns(self, cols_before: dict):
        "Відкочує частково записані колонки, якщо метод упав посеред розрахунку"
        for col in list(self.processed_data.columns):
            if col not in cols_before:
                self.processed_data.drop(columns=[col], inplace=True)
            else:
                self.processed_data[col] = cols_before[col]
