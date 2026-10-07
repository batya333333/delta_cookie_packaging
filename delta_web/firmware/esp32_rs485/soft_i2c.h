// soft_i2c.h — программная шина I2C для датчиков платформы (VL53L0X, MPU6050).
//
// Зачем: драйвер I2C ядра ESP32 3.x (i2c_master из ESP-IDF 5) на сбоях длинной шины
// (≈1 м кабеля рядом с драйверами шаговиков) заходил в тупик: ядро 1 бесконечно ждало
// спинлок в обработчике прерывания, и сторож перезагружал плату посреди обмена — датчик
// при этом оставался в зависшем состоянии. Здесь нет ни прерываний, ни драйвера: линии
// дёргаются из цикла, у каждого ожидания свой тайм-аут в микросекундах, а прижатая
// датчиком линия SDA освобождается девятью тактами SCL (восстановление шины из спецификации).
//
// Интерфейс — то подмножество TwoWire, которым пользуются прошивка и библиотека Pololu:
// beginTransmission / write / endTransmission / requestFrom / read / available.
#pragma once
#include <Arduino.h>
#include <driver/gpio.h>

class SoftI2C {
 public:
  // Коды endTransmission — как у Wire: 0 ок, 2 нет ACK адреса, 3 нет ACK данных, 4 шина занята, 5 тайм-аут.
  bool begin(int sda, int scl, uint32_t hz = 50000) {
    sda_ = sda; scl_ = scl;
    halfUs_ = hz >= 250000 ? 2 : (uint16_t)(500000UL / hz);    // полпериода такта, мкс
    if (halfUs_ < 2) halfUs_ = 2;
    // Выводы настраиваем ОДИН раз: открытый сток + подтяжка. Дальше только уровни —
    // pinMode на каждом фронте в ядре 3.x идёт через менеджер выводов и сильно тормозит шину.
    gpio_set_level((gpio_num_t)sda_, 1); gpio_set_level((gpio_num_t)scl_, 1);
    pinMode(sda_, OUTPUT_OPEN_DRAIN | PULLUP);
    pinMode(scl_, OUTPUT_OPEN_DRAIN | PULLUP);
    release(sda_); release(scl_);
    delayMicroseconds(10);
    return recover();
  }
  void end() { release(sda_); release(scl_); pinMode(sda_, INPUT_PULLUP); pinMode(scl_, INPUT_PULLUP); }

  // Счётчики сбоев с запуска: нет ACK, датчик держал SCL дольше нормы, чужой уровень на SDA,
  // восстановления шины. Растут на ходу — значит, помехи есть, но плату они больше не роняют.
  uint32_t nacks = 0, stretchTimeouts = 0, sdaMismatch = 0, recoveries = 0;
  void setClock(uint32_t hz) { halfUs_ = hz >= 250000 ? 2 : (uint16_t)(500000UL / hz); }
  void setTimeOut(uint16_t) {}                     // тайм-ауты свои, по тактам

  // Шина свободна? Если датчик держит SDA внизу (сброшен посреди байта) — до 9 тактов SCL и STOP.
  bool recover() {
    if (read(scl_) == 0 && !waitHigh(scl_)) return false;     // SCL прижат — чинить нечем
    if (read(sda_) == 0) recoveries++;
    for (uint8_t i = 0; i < 9 && read(sda_) == 0; i++) {
      low(scl_); wait(); release(scl_); waitHigh(scl_); wait();
    }
    // чистый STOP: SCL вниз, SDA вниз, отпустить SCL, отпустить SDA
    low(scl_); wait(); low(sda_); wait();
    release(scl_); waitHigh(scl_); wait();
    release(sda_); wait();
    return read(sda_) && read(scl_);
  }

  void beginTransmission(uint8_t addr) { addr_ = addr; txLen_ = 0; txErr_ = false; }
  size_t write(uint8_t b) {
    if (txLen_ >= sizeof(tx_)) { txErr_ = true; return 0; }
    tx_[txLen_++] = b; return 1;
  }
  size_t write(const uint8_t* b, size_t n) { size_t k = 0; while (k < n && write(b[k])) k++; return k; }

  uint8_t endTransmission(bool sendStop = true) {
    if (txErr_) return 1;
    uint8_t r = xfer(addr_ << 1, tx_, txLen_);
    if (r != 0 || sendStop) { stop(); pendingRestart_ = false; }
    else pendingRestart_ = true;                               // следующий requestFrom — повторным стартом
    return r;
  }

  uint8_t requestFrom(uint8_t addr, uint8_t n, bool sendStop = true) {
    rxLen_ = rxPos_ = 0;
    if (n > sizeof(rx_)) n = sizeof(rx_);
    if (!start()) { stop(); return 0; }
    if (!writeByte((addr << 1) | 1)) { stop(); return 0; }
    for (uint8_t i = 0; i < n; i++) {
      int v = readByte(i + 1 < n);                              // ACK всем, кроме последнего
      if (v < 0) { stop(); rxLen_ = 0; return 0; }
      rx_[rxLen_++] = (uint8_t)v;
    }
    if (sendStop) stop();
    pendingRestart_ = false;
    return rxLen_;
  }
  uint8_t requestFrom(int addr, int n) { return requestFrom((uint8_t)addr, (uint8_t)n, true); }
  uint8_t requestFrom(int addr, int n, int stopBit) { return requestFrom((uint8_t)addr, (uint8_t)n, stopBit != 0); }
  int available() { return rxLen_ - rxPos_; }
  int read() { return rxPos_ < rxLen_ ? rx_[rxPos_++] : -1; }

 private:
  int sda_ = -1, scl_ = -1;
  uint16_t halfUs_ = 10;
  uint8_t addr_ = 0, tx_[40], txLen_ = 0, rx_[32], rxLen_ = 0, rxPos_ = 0;
  bool txErr_ = false, pendingRestart_ = false;
  static const uint16_t STRETCH_US = 2000;         // датчик может держать SCL (clock stretching) не дольше

  void release(int p) { gpio_set_level((gpio_num_t)p, 1); }    // «1» — отпустить, тянет подтяжка
  void low(int p) { gpio_set_level((gpio_num_t)p, 0); }
  int read(int p) { return gpio_get_level((gpio_num_t)p); }
  void wait() { delayMicroseconds(halfUs_); }
  bool waitHigh(int p) {
    uint32_t t0 = micros();
    while (!read(p)) { if (micros() - t0 > STRETCH_US) { stretchTimeouts++; return false; } }
    return true;
  }

  bool start() {
    // повторный старт после endTransmission(false): SCL внизу, SDA отпускаем, потом SCL
    release(sda_); wait();
    release(scl_); if (!waitHigh(scl_)) return false;
    wait();
    if (!read(sda_)) { if (!recover()) return false; release(scl_); wait(); }
    low(sda_); wait();
    low(scl_); wait();
    return true;
  }
  void stop() {
    low(sda_); wait();
    release(scl_); waitHigh(scl_); wait();
    release(sda_); wait();
  }
  bool writeByte(uint8_t b) {
    for (int8_t i = 7; i >= 0; i--) {
      bool one = b & (1 << i);
      if (one) release(sda_); else low(sda_);
      wait();
      release(scl_); if (!waitHigh(scl_)) return false;
      if (one && !read(sda_)) { sdaMismatch++; low(scl_); release(sda_); return false; }   // ведомый сбился и держит SDA
      wait();
      low(scl_);
    }
    release(sda_); wait();                                     // ACK от ведомого
    release(scl_); if (!waitHigh(scl_)) return false;
    bool ack = read(sda_) == 0;
    if (!ack) nacks++;
    wait();
    low(scl_); wait();
    return ack;
  }
  int readByte(bool ack) {
    uint8_t b = 0;
    release(sda_);
    for (uint8_t i = 0; i < 8; i++) {
      wait();
      release(scl_); if (!waitHigh(scl_)) return -1;
      b = (b << 1) | (read(sda_) ? 1 : 0);
      wait();
      low(scl_);
    }
    if (ack) low(sda_); else release(sda_);
    wait();
    release(scl_); if (!waitHigh(scl_)) return -1;
    wait();
    low(scl_);
    release(sda_);
    return b;
  }
  uint8_t xfer(uint8_t addrW, const uint8_t* data, uint8_t n) {
    if (!start()) return 4;
    if (!writeByte(addrW)) return 2;
    for (uint8_t i = 0; i < n; i++) if (!writeByte(data[i])) return 3;
    return 0;
  }
};
