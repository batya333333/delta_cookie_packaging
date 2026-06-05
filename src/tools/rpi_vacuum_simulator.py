#!/usr/bin/env python3
"""
ЭМУЛЯТОР RPi С ПРОТОКОЛОМ SERIAL И ВАЛИДАЦИЕЙ ДЛЯ ВАКУУМНОГО ЗАХВАТА
Полноценная реализация протокола с пакетами, CRC, ACK/NACK и проверкой лимитов
"""
import serial
import struct
import time
import random
import sys
import math
from pathlib import Path
from enum import IntEnum
from typing import Optional, Tuple
from dataclasses import dataclass


# ============================================================================
# ПРОТОКОЛ ОБМЕНА
# ============================================================================

class Command(IntEnum) :
    """Типы команд протокола"""
    MOVE_TO = 0x01  # Переместиться к координатам
    VACUUM_ON = 0x02  # Включить вакуум
    VACUUM_OFF = 0x03  # Выключить вакуум
    HOME = 0x04  # Домашняя позиция
    STATUS_REQ = 0x05  # Запрос статуса
    VACUUM_CHECK = 0x06  # Проверка захвата


class Flags(IntEnum) :
    """Флаги в пакете команды"""
    VACUUM_ON = 0x01  # Включить вакуум при достижении точки
    WAIT_COMPLETE = 0x02  # Ждать завершения движения
    SAFE_Z = 0x04  # Поднять в безопасную высоту перед движением
    FORCE_MOVE = 0x08  # Принудительное движение (игнорировать некоторые проверки)


class ErrorCode(IntEnum) :
    """Коды ошибок в ответах NACK"""
    NONE = 0x00  # Нет ошибки
    CRC_ERROR = 0x01  # Ошибка контрольной суммы
    TIMEOUT = 0x02  # Таймаут приёма пакета
    INVALID_CMD = 0x03  # Неизвестная команда
    OUT_OF_RANGE = 0x04  # Координаты вне рабочей зоны
    VACUUM_FAULT = 0x05  # Ошибка вакуумного захвата
    ROBOT_BUSY = 0x06  # Робот занят
    INVALID_COORDS = 0x07  # Невалидные координаты от CV


# ============================================================================
# СТРУКТУРЫ ДАННЫХ
# ============================================================================

@dataclass
class Cookie :
    """Данные о печенье с валидацией"""
    id: int
    x: float  # мм
    y: float  # мм
    z: float  # мм (высота захвата)
    radius: float  # мм (радиус для детекции)
    confidence: float  # уверенность детекции (0.0-1.0)
    is_valid: bool = True  # прошла ли валидацию

    def validate(self, workspace: 'WorkspaceLimits') -> Tuple[bool, str] :
        """Валидация координат печенья"""
        # Проверка диапазона координат
        if not (workspace.x_min <= self.x <= workspace.x_max) :
            return False, f"X={self.x:.1f} вне диапазона [{workspace.x_min}, {workspace.x_max}]"
        if not (workspace.y_min <= self.y <= workspace.y_max) :
            return False, f"Y={self.y:.1f} вне диапазона [{workspace.y_min}, {workspace.y_max}]"
        if not (workspace.z_min <= self.z <= workspace.z_max) :
            return False, f"Z={self.z:.1f} вне диапазона [{workspace.z_min}, {workspace.z_max}]"

        # Проверка уверенности детекции
        if self.confidence < 0.6 :
            return False, f"Низкая уверенность детекции: {self.confidence:.2f}"

        # Проверка реалистичности размеров
        if not (10.0 <= self.radius <= 40.0) :
            return False, f"Нереалистичный радиус: {self.radius:.1f} мм"

        self.is_valid = True
        return True, "OK"


@dataclass
class WorkspaceLimits :
    """Границы рабочей зоны робота"""
    x_min: float = 0.0
    x_max: float = 300.0
    y_min: float = 0.0
    y_max: float = 200.0
    z_min: float = 0.0
    z_max: float = 100.0
    safe_z: float = 50.0  # безопасная высота для перемещений


# ============================================================================
# КЛАСС ЭМУЛЯТОРА
# ============================================================================

class VacuumCVSimulator :
    """Эмулятор CV-системы с протоколом обмена и валидацией"""

    def __init__(self, port='/dev/ttyACM0', baud=115200, simulate_port=False) :
        self.simulate_port = simulate_port
        self.cookies: list[Cookie] = []
        self.vacuum_active = False
        self.workspace = WorkspaceLimits()
        self.command_history = []
        self.vacuum_pressure = 0.0  # кПа (0 = атмосфера, -100 = полный вакуум)

        # Инициализация последовательного порта
        if simulate_port :
            print("🔧 Режим СИМУЛЯЦИИ порта (без подключения к Arduino)")
            self.serial = None
        else :
            try :
                self.serial = serial.Serial(port, baud, timeout=1.0)
                print(f"✓ Подключено к {port} ({baud} baud)")
                time.sleep(2)  # ожидание инициализации Arduino
                self.serial.read_all()  # очистка буфера
            except Exception as e :
                print(f"✗ Ошибка подключения: {e}")
                print("→ Переключаюсь в режим симуляции порта")
                self.simulate_port = True
                self.serial = None

        # Генерация тестовых "печенек"
        self.generate_cookies(8)

    # ------------------------------------------------------------------------
    # ВАЛИДАЦИЯ И ГЕНЕРАЦИЯ КООРДИНАТ
    # ------------------------------------------------------------------------

    def generate_cookies(self, count=5) :
        """Генерация случайных координат с реалистичными параметрами"""
        self.cookies = []
        valid_count = 0

        for i in range(count) :
            # Генерация с учётом распределения на конвейере
            x = random.uniform(50, 250)
            y = random.uniform(30, 170)
            z = random.uniform(5.0, 12.0)  # высота захвата для присоски
            radius = random.uniform(15.0, 35.0)  # радиус печенья

            # Уверенность детекции с шумом
            confidence = random.uniform(0.7, 0.98)

            cookie = Cookie(i + 1, x, y, z, radius, confidence)

            # Валидация
            is_valid, reason = cookie.validate(self.workspace)
            if not is_valid :
                print(f"⚠️ Печенье #{i + 1} отклонено: {reason}")
                cookie.is_valid = False
            else :
                valid_count += 1

            self.cookies.append(cookie)

        print(f"\n{'=' * 60}")
        print(f"Сгенерировано {count} объектов, валидных: {valid_count}/{count}")
        print(f"{'=' * 60}")

        # Вывод только валидных печений
        for cookie in self.cookies :
            status = "✓" if cookie.is_valid else "✗"
            print(f"  {status} #{cookie.id}: X={cookie.x:6.1f} Y={cookie.y:6.1f} "
                  f"Z={cookie.z:5.1f} мм | R={cookie.radius:4.1f} мм | "
                  f"conf={cookie.confidence:.2f}")

    def validate_coordinates(self, x: float, y: float, z: float) -> Tuple[bool, ErrorCode] :
        """Валидация координат перед отправкой на робот"""
        # Проверка на NaN/inf
        if not all(math.isfinite(coord) for coord in [x, y, z]) :
            return False, ErrorCode.INVALID_COORDS

        # Проверка рабочей зоны
        if not (self.workspace.x_min <= x <= self.workspace.x_max) :
            print(f"⚠️ X={x:.1f} вне рабочей зоны [{self.workspace.x_min}, {self.workspace.x_max}]")
            return False, ErrorCode.OUT_OF_RANGE

        if not (self.workspace.y_min <= y <= self.workspace.y_max) :
            print(f"⚠️ Y={y:.1f} вне рабочей зоны [{self.workspace.y_min}, {self.workspace.y_max}]")
            return False, ErrorCode.OUT_OF_RANGE

        if not (self.workspace.z_min <= z <= self.workspace.z_max) :
            print(f"⚠️ Z={z:.1f} вне рабочей зоны [{self.workspace.z_min}, {self.workspace.z_max}]")
            return False, ErrorCode.OUT_OF_RANGE

        return True, ErrorCode.NONE

    # ------------------------------------------------------------------------
    # ПРОТОКОЛ ОБМЕНА
    # ------------------------------------------------------------------------

    def crc8(self, data: bytes) -> int :
        """CRC-8 с полиномом 0x07 (CRC-8/MAXIM)"""
        crc = 0x00
        for byte in data :
            crc ^= byte
            for _ in range(8) :
                if crc & 0x80 :
                    crc = (crc << 1) ^ 0x07
                else :
                    crc <<= 1
                crc &= 0xFF
        return crc

    def build_packet(self, cmd: int, x: float, y: float, z: float, flags: int) -> bytes :
        """
        Формирование пакета команды:
        [STX][CMD][X_HI][X_LO][Y_HI][Y_LO][Z_HI][Z_LO][FLAGS][CRC][ETX]
        """
        # Преобразуем координаты в целые (×10 для точности до 0.1 мм)
        x_int = int(x * 10)
        y_int = int(y * 10)
        z_int = int(z * 10)

        # Формируем пакет без STX/ETX для подсчёта CRC
        payload = struct.pack('>BHHHBB',
                              cmd,
                              x_int & 0xFFFF,
                              y_int & 0xFFFF,
                              z_int & 0xFFFF,
                              flags,
                              0x00  # placeholder для CRC
                              )

        # Вычисляем CRC по первым 8 байтам
        crc = self.crc8(payload[:-1])

        # Формируем полный пакет с маркерами начала и конца
        packet = bytes([0x02]) + payload[:-1] + bytes([crc, 0x03])
        return packet

    def parse_response(self, response: bytes) -> Tuple[bool, int, int, int] :
        """
        Разбор ответа от робота:
        [ACK/NACK][CMD][STATUS][ERR_CODE][CRC]
        """
        if len(response) < 5 :
            return False, 0, 0, ErrorCode.TIMEOUT

        ack_nack, cmd, status, err_code, crc_rcv = response

        # Проверка CRC
        crc_check = self.crc8(response[:4])
        if crc_check != crc_rcv :
            return False, cmd, status, ErrorCode.CRC_ERROR

        # Определение типа ответа
        is_ack = (ack_nack == 0x06)  # ACK
        return is_ack, cmd, status, err_code

    def send_packet_with_retry(self, cmd: int, x: float, y: float, z: float,
                               flags: int, max_retries=3) -> bool :
        """Отправка пакета с повторными попытками и обработкой ошибок"""
        packet = self.build_packet(cmd, x, y, z, flags)

        for attempt in range(max_retries) :
            print(f"\n→ Попытка {attempt + 1}/{max_retries}: "
                  f"CMD={cmd:02X} X={x:.1f} Y={y:.1f} Z={z:.1f} FLAGS={flags:02X}")

            if self.simulate_port :
                success, err_code = self._simulate_response(cmd, x, y, z, flags)
            else :
                success, err_code = self._send_and_receive(packet, cmd)

            if success :
                print(f"✓ Команда выполнена успешно")
                self.command_history.append({
                    'cmd' : cmd, 'x' : x, 'y' : y, 'z' : z,
                    'flags' : flags, 'success' : True
                })
                return True

            # Обработка ошибок
            if err_code == ErrorCode.ROBOT_BUSY :
                print(f"⏳ Робот занят, ожидание...")
                time.sleep(0.5)
            elif err_code in [ErrorCode.CRC_ERROR, ErrorCode.TIMEOUT] :
                print(f"⚠️ Ошибка связи, повторная попытка...")
                time.sleep(0.2)
            else :
                # Критическая ошибка - прекращаем попытки
                error_msg = self._get_error_message(err_code)
                print(f"✗ Критическая ошибка: {error_msg}")
                self.command_history.append({
                    'cmd' : cmd, 'x' : x, 'y' : y, 'z' : z,
                    'flags' : flags, 'success' : False, 'error' : err_code
                })
                return False

        print(f"✗ Превышено количество попыток ({max_retries})")
        return False

    def _send_and_receive(self, packet: bytes, expected_cmd: int) -> Tuple[bool, int] :
        """Отправка пакета и ожидание ответа от реального робота"""
        try :
            # Отправка
            self.serial.write(packet)
            self.serial.flush()

            # Ожидание ответа
            start_time = time.time()
            while (time.time() - start_time) < 2.0 :  # таймаут 2 сек
                if self.serial.in_waiting >= 5 :
                    response = self.serial.read(5)
                    is_ack, cmd, status, err_code = self.parse_response(response)

                    # Проверка соответствия команды
                    if cmd != expected_cmd :
                        print(f"⚠️ Несоответствие команды в ответе: ожидаемая={expected_cmd}, полученная={cmd}")
                        return False, ErrorCode.INVALID_CMD

                    return is_ack, err_code

                time.sleep(0.01)

            return False, ErrorCode.TIMEOUT

        except Exception as e :
            print(f"✗ Исключение при обмене: {e}")
            return False, ErrorCode.TIMEOUT

    def _simulate_response(self, cmd: int, x: float, y: float, z: float,
                           flags: int) -> Tuple[bool, int] :
        """Симуляция ответа робота с реалистичным поведением"""
        time.sleep(0.15)

        # Симуляция различных сценариев
        if cmd == Command.MOVE_TO :
            print(f"← Робот: Движение к X={x:.1f} Y={y:.1f} Z={z:.1f}")

            # Симуляция ошибки при выходе за пределы (5% случаев)
            if random.random() < 0.05 :
                print("← Робот: ✗ ОШИБКА: выход за пределы рабочей зоны")
                return False, ErrorCode.OUT_OF_RANGE

            time.sleep(0.3)
            print("← Робот: ✓ Позиция достигнута")

            # Обработка флагов
            if flags & Flags.VACUUM_ON :
                time.sleep(0.1)
                success, vac_err = self._simulate_vacuum_on()
                if not success :
                    return False, vac_err

            return True, ErrorCode.NONE

        elif cmd == Command.VACUUM_ON :
            return self._simulate_vacuum_on()

        elif cmd == Command.VACUUM_OFF :
            print("← Робот: ВАКУУМ ВЫКЛ [    ]")
            time.sleep(0.1)
            print("← Робот: ✓ Объект отпущен")
            self.vacuum_active = False
            self.vacuum_pressure = 0.0
            return True, ErrorCode.NONE

        elif cmd == Command.HOME :
            print("← Робот: Возврат в домашнюю позицию...")
            time.sleep(0.4)
            print("← Робот: ✓ Домашняя позиция достигнута")
            return True, ErrorCode.NONE

        elif cmd == Command.STATUS_REQ :
            vac_status = "АКТИВЕН" if self.vacuum_active else "НЕ АКТИВЕН"
            print(f"← Робот: Статус: Вакуум={vac_status}, Давление={self.vacuum_pressure:.1f} кПа")
            return True, ErrorCode.NONE

        elif cmd == Command.VACUUM_CHECK :
            if self.vacuum_active and self.vacuum_pressure < -50.0 :
                print(f"← Робот: ✓ Захват подтверждён (давление: {self.vacuum_pressure:.1f} кПа)")
                return True, ErrorCode.NONE
            else :
                print("← Робот: ✗ СРЫВ ВАКУУМА! Объект не захвачен")
                return False, ErrorCode.VACUUM_FAULT

        return False, ErrorCode.INVALID_CMD

    def _simulate_vacuum_on(self) -> Tuple[bool, int] :
        """Симуляция включения вакуума с проверкой захвата"""
        print("← Робот: ВАКУУМ ВКЛ [~~~~]")
        time.sleep(0.15)

        # Создание разрежения
        self.vacuum_pressure = -random.uniform(60.0, 85.0)
        print(f"← Робот: Давление: {self.vacuum_pressure:.1f} кПа")

        # Проверка захвата (85% успех для демонстрации)
        if random.random() > 0.15 :
            print("← Робот: ✓ Захват ПОДТВЕРЖДЁН")
            self.vacuum_active = True
            return True, ErrorCode.NONE
        else :
            print("← Робот: ✗ СРЫВ ВАКУУМА! Объект не захвачен")
            self.vacuum_active = False
            self.vacuum_pressure = 0.0
            return False, ErrorCode.VACUUM_FAULT

    def _get_error_message(self, err_code: int) -> str :
        """Получение текстового описания ошибки"""
        messages = {
            ErrorCode.CRC_ERROR : "Ошибка контрольной суммы",
            ErrorCode.TIMEOUT : "Таймаут ожидания ответа",
            ErrorCode.INVALID_CMD : "Неизвестная команда",
            ErrorCode.OUT_OF_RANGE : "Координаты вне рабочей зоны",
            ErrorCode.VACUUM_FAULT : "Ошибка вакуумного захвата",
            ErrorCode.ROBOT_BUSY : "Робот занят выполнением команды",
            ErrorCode.INVALID_COORDS : "Невалидные координаты от CV"
        }
        return messages.get(err_code, f"Неизвестная ошибка ({err_code})")

    # ------------------------------------------------------------------------
    # ЛОГИКА ЗАХВАТА
    # ------------------------------------------------------------------------

    def capture_cookie(self, cookie: Cookie, drop_zone: Tuple[float, float] = (50.0, 150.0)) -> bool :
        """
        Полный цикл захвата одного печенья с валидацией на каждом этапе
        """
        if not cookie.is_valid :
            print(f"\n⚠️ Печенье #{cookie.id} не прошло валидацию, пропуск")
            return False

        print(f"\n{'=' * 60}")
        print(f"ЗАХВАТ ПЕЧЕНЬЯ #{cookie.id}")
        print(f"Координаты: X={cookie.x:.1f} Y={cookie.y:.1f} Z={cookie.z:.1f} мм")
        print(f"Уверенность: {cookie.confidence:.2%}")
        print(f"{'=' * 60}")

        # 1. Подход на безопасной высоте
        print("\n[1/6] Подход на безопасной высоте...")
        success = self.send_packet_with_retry(
            Command.MOVE_TO,
            cookie.x, cookie.y, self.workspace.safe_z,
            Flags.SAFE_Z
        )
        if not success :
            print("✗ Этап 1 не пройден")
            return False
        time.sleep(0.4)

        # 2. Точное снижение к объекту
        print("\n[2/6] Точное снижение к объекту...")
        success = self.send_packet_with_retry(
            Command.MOVE_TO,
            cookie.x, cookie.y, cookie.z,
            0  # без флагов
        )
        if not success :
            print("✗ Этап 2 не пройден")
            return False
        time.sleep(0.3)

        # 3. Включение вакуума
        print("\n[3/6] Включение вакуума...")
        success = self.send_packet_with_retry(
            Command.VACUUM_ON,
            0, 0, 0,
            0
        )
        if not success :
            print("✗ Этап 3 не пройден")
            return False
        time.sleep(0.3)

        # 4. КРИТИЧЕСКАЯ ПРОВЕРКА захвата
        print("\n[4/6] Проверка захвата...")
        success = self.send_packet_with_retry(
            Command.VACUUM_CHECK,
            0, 0, 0,
            0
        )
        if not success :
            print("✗ Захват не подтверждён! Отмена операции")
            # Отключаем вакуум и возвращаемся
            self.send_packet_with_retry(Command.VACUUM_OFF, 0, 0, 0, 0)
            self.send_packet_with_retry(
                Command.MOVE_TO,
                cookie.x, cookie.y, self.workspace.safe_z,
                0
            )
            return False
        time.sleep(0.2)

        # 5. Подъём с объектом
        print("\n[5/6] Подъём с объектом...")
        success = self.send_packet_with_retry(
            Command.MOVE_TO,
            cookie.x, cookie.y, self.workspace.safe_z,
            0
        )
        if not success :
            print("✗ Этап 5 не пройден")
            return False
        time.sleep(0.5)

        # 6. Перемещение в зону сброса и отпускание
        print("\n[6/6] Перемещение в зону сброса...")
        drop_x, drop_y = drop_zone
        success = self.send_packet_with_retry(
            Command.MOVE_TO,
            drop_x, drop_y, self.workspace.safe_z,
            0
        )
        if not success :
            print("✗ Этап 6 не пройден")
            return False
        time.sleep(0.4)

        print("\nОтпускание объекта...")
        self.send_packet_with_retry(Command.VACUUM_OFF, 0, 0, 0, 0)
        time.sleep(0.3)

        # Возврат в исходную позицию
        print("\nВозврат в исходную позицию...")
        self.send_packet_with_retry(
            Command.MOVE_TO,
            150.0, 100.0, self.workspace.safe_z,
            0
        )
        time.sleep(0.5)

        print(f"\n✓✓✓ Печенье #{cookie.id} успешно захвачено и перемещено!")
        return True

    def run_batch_capture(self) :
        """Захват всех валидных печенек по очереди"""
        print("\n" + "=" * 60)
        print("АВТОМАТИЧЕСКИЙ РЕЖИМ ЗАХВАТА ВСЕХ ОБЪЕКТОВ")
        print("=" * 60)

        valid_cookies = [c for c in self.cookies if c.is_valid]

        if not valid_cookies :
            print("⚠️ Нет валидных объектов для захвата!")
            return

        print(f"\nНайдено {len(valid_cookies)} валидных объектов из {len(self.cookies)}")

        success_count = 0
        for cookie in valid_cookies :
            try :
                success = self.capture_cookie(cookie)
                if success :
                    success_count += 1
                time.sleep(0.5)  # пауза между захватами
            except KeyboardInterrupt :
                print("\n\n⚠️ Операция прервана пользователем!")
                break

        print("\n" + "=" * 60)
        print(f"РЕЗУЛЬТАТ: успешно захвачено {success_count}/{len(valid_cookies)} объектов")
        print("=" * 60)

    # ------------------------------------------------------------------------
    # ИНТЕРАКТИВНЫЙ РЕЖИМ
    # ------------------------------------------------------------------------

    def interactive_mode(self) :
        """Интерактивный режим для ручного тестирования"""
        print("\n" + "=" * 60)
        print("ИНТЕРАКТИВНЫЙ РЕЖИМ УПРАВЛЕНИЯ")
        print("=" * 60)
        print("\nДоступные команды:")
        print("  move X Y Z          - Движение к координатам")
        print("  vacuum on/off       - Управление вакуумом")
        print("  capture N           - Захват печенья N")
        print("  batch               - Автоматический захват всех")
        print("  status              - Статус системы")
        print("  cookies             - Показать/обновить координаты")
        print("  validate X Y Z      - Проверить координаты")
        print("  home                - Домашняя позиция")
        print("  exit                - Выход")
        print("\nПримеры:")
        print("  move 150.5 80.0 10.0")
        print("  capture 1")
        print("  validate 150.5 80.0 10.0")

        while True :
            try :
                prompt = f"\nRPi [{self.vacuum_active and 'VACUUM ON' or 'READY'}] $ "
                cmd_input = input(prompt).strip()

                if not cmd_input :
                    continue

                parts = cmd_input.split()
                cmd = parts[0].lower()

                if cmd == 'exit' :
                    break

                elif cmd == 'move' and len(parts) == 4 :
                    try :
                        x, y, z = map(float, parts[1 :4])
                        valid, err = self.validate_coordinates(x, y, z)
                        if not valid :
                            print(f"✗ Координаты не прошли валидацию: {self._get_error_message(err)}")
                        else :
                            self.send_packet_with_retry(Command.MOVE_TO, x, y, z, 0)
                    except ValueError :
                        print("✗ Неверный формат координат")

                elif cmd == 'vacuum' :
                    if len(parts) < 2 :
                        print("Укажите on или off")
                        continue
                    if parts[1].lower() == 'on' :
                        self.send_packet_with_retry(Command.VACUUM_ON, 0, 0, 0, 0)
                    elif parts[1].lower() == 'off' :
                        self.send_packet_with_retry(Command.VACUUM_OFF, 0, 0, 0, 0)
                    else :
                        print("Укажите on или off")

                elif cmd == 'capture' and len(parts) == 2 :
                    try :
                        idx = int(parts[1]) - 1
                        if 0 <= idx < len(self.cookies) :
                            cookie = self.cookies[idx]
                            self.capture_cookie(cookie)
                        else :
                            print(f"✗ Неверный номер печенья (1-{len(self.cookies)})")
                    except ValueError :
                        print("✗ Неверный формат номера")

                elif cmd == 'batch' :
                    self.run_batch_capture()

                elif cmd == 'status' :
                    print("\n=== СТАТУС СИСТЕМЫ ===")
                    print(f"Вакуум: {'АКТИВЕН' if self.vacuum_active else 'НЕ АКТИВЕН'}")
                    print(f"Давление: {self.vacuum_pressure:.1f} кПа")
                    print(f"\nРабочая зона:")
                    print(f"  X: [{self.workspace.x_min}, {self.workspace.x_max}] мм")
                    print(f"  Y: [{self.workspace.y_min}, {self.workspace.y_max}] мм")
                    print(f"  Z: [{self.workspace.z_min}, {self.workspace.z_max}] мм")
                    print(f"  Безопасная высота: {self.workspace.safe_z} мм")
                    print(f"\nОбъекты: {len([c for c in self.cookies if c.is_valid])}/{len(self.cookies)} валидных")

                elif cmd == 'cookies' :
                    self.generate_cookies(8)
                    print("\nДетальная информация:")
                    for cookie in self.cookies :
                        val = "✓" if cookie.is_valid else "✗"
                        print(f"  {val} #{cookie.id}: X={cookie.x:6.1f} Y={cookie.y:6.1f} "
                              f"Z={cookie.z:5.1f} | R={cookie.radius:4.1f} | "
                              f"conf={cookie.confidence:.2%}")

                elif cmd == 'validate' and len(parts) == 4 :
                    try :
                        x, y, z = map(float, parts[1 :4])
                        valid, err = self.validate_coordinates(x, y, z)
                        if valid :
                            print(f"✓ Координаты валидны")
                        else :
                            print(f"✗ {self._get_error_message(err)}")
                    except ValueError :
                        print("✗ Неверный формат координат")

                elif cmd == 'home' :
                    self.send_packet_with_retry(Command.HOME, 0, 0, 0, 0)

                else :
                    print(f"✗ Неизвестная команда. Введите 'help' для справки")

            except KeyboardInterrupt :
                print("\n\nВыход по Ctrl+C")
                break
            except EOFError :
                break


# ============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# ============================================================================

def main() :
    """Основная точка входа"""
    print("\n" + "=" * 60)
    print("ЭМУЛЯТОР CV-СИСТЕМЫ ДЛЯ ВАКУУМНОГО ЗАХВАТА")
    print("С протоколом обмена, валидацией и обработкой ошибок")
    print("=" * 60)

    # Автоопределение порта Arduino
    arduino_port = None
    for path in Path('/dev').glob('ttyACM*') :
        arduino_port = str(path)
        break
    for path in Path('/dev').glob('ttyUSB*') :
        if not arduino_port :
            arduino_port = str(path)
        break

    if not arduino_port :
        arduino_port = '/dev/ttyACM0'

    # Парсинг аргументов
    import argparse
    parser = argparse.ArgumentParser(description='Эмулятор CV-системы для вакуумного захвата')
    parser.add_argument('--simulate', action='store_true',
                        help='Принудительный режим симуляции (без Arduino)')
    parser.add_argument('--port', type=str, default=arduino_port,
                        help='Последовательный порт (по умолчанию: автоопределение)')
    parser.add_argument('--baud', type=int, default=115200,
                        help='Скорость порта (по умолчанию: 115200)')
    args = parser.parse_args()

    # Создание эмулятора
    sim = VacuumCVSimulator(port=args.port, baud=args.baud, simulate_port=args.simulate)

    # Выбор режима работы
    print("\n" + "=" * 60)
    print("ВЫБЕРИТЕ РЕЖИМ РАБОТЫ:")
    print("=" * 60)
    print("  [1] Автоматический захват всех объектов")
    print("  [2] Интерактивный режим")
    print("  [3] Тестирование одного объекта")
    print("  [4] Только генерация координат")
    print("=" * 60)

    try :
        mode = input("\nРежим (1-4): ").strip()

        if mode == '1' :
            sim.run_batch_capture()
            print("\nПереход в интерактивный режим...")
            time.sleep(1)
            sim.interactive_mode()

        elif mode == '2' :
            sim.interactive_mode()

        elif mode == '3' :
            valid_cookies = [c for c in sim.cookies if c.is_valid]
            if valid_cookies :
                sim.capture_cookie(valid_cookies[0])
            else :
                print("⚠️ Нет валидных объектов!")

        elif mode == '4' :
            sim.generate_cookies(10)

        else :
            print("Неверный выбор, выход...")

    except KeyboardInterrupt :
        print("\n\n⚠️ Прервано пользователем")

    finally :
        # Гарантированное отключение вакуума при выходе
        print("\n\nЗавершение работы...")
        if not sim.simulate_port and sim.serial :
            print("Отключение вакуума...")
            sim.send_packet_with_retry(Command.VACUUM_OFF, 0, 0, 0, 0)
            time.sleep(0.3)

        print("✓ Система остановлена")


if __name__ == '__main__' :
    main()