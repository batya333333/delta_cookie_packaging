/*
 * DELTA ROBOT CONTROLLER — ESP32 + MKS SERVO57D (RS485), v3.0
 * RoboCookie Edition 🍪🤖
 *
 * База: Test.ino («ESP32 + MKS SERVO57D EDITION») — слой RS485, кадры MKS,
 * геометрия и IK перенесены БЕЗ ИЗМЕНЕНИЙ, они проверены на железе.
 *
 * Добавлено, чтобы работал GUI (src/tools/delta_gui.py):
 *   1. {"event":"done"} — раньше прошивка не сообщала о завершении движения,
 *      и хост зависал после первой же команды move.
 *      Подтверждение берётся из ответа драйвера (кадр 0xFB, статус 2 = доехал),
 *      а если драйверы молчат — по расчётному времени, чтобы не висеть никогда.
 *   2. ОЧЕРЕДЬ КООРДИНАТ — команды не затирают друг друга, координаты можно
 *      лить потоком с компьютерного зрения.
 *   3. ID КОМАНД — "id" возвращается в ответах, хост знает, что именно отработало.
 *   4. status / info — прошивка сообщает позу и свои лимиты.
 *   5. nudge, home, grip, vacuum, raw, test, clear, path, pick.
 *   6. Ответ на неизвестную команду: раньше прошивка молчала, и в GUI это
 *      выглядело как «кнопка не работает».
 *
 * ЖЕЛЕЗО
 *   ESP32 Dev Module + SP3485 (3.3 В) + 3× MKS SERVO57D на шине RS485.
 *   Драйверы адресуются 1, 2, 3. Скорость шины 250000.
 *
 * СИСТЕМА КООРДИНАТ
 *   X, Y — мм, 0,0 = центр зоны, предел ±180
 *   Z    — мм, МЕНЬШЕ = ВЫШЕ, БОЛЬШЕ = НИЖЕ, дом 700
 *
 * ПРОТОКОЛ: JSON построчно, USB-Serial 115200 (тот же, что у AVR-версии).
 *
 * 3.2-esp32 (веб-пульт):
 *   - СИНХРОННЫЙ ХОД: скорость платформы задаётся в мм/с ("feed"), об/мин
 *     каждого мотора считаются по его доле пути, все три доезжают
 *     одновременно. Раньше все получали одну скорость — платформа шла дугой
 *     («вниз и вбок»), а короткий ход на 600 об/мин был рывком.
 *   - АВТО-ПОДГОН: после успокоения валов промах больше допуска докручивается
 *     (до 3 проходов), в done приходит "fix":N.
 *   - ЭНКОДЕРЫ В ПОКОЕ: раз в 250 мс, при сдвиге валов — {"event":"enc",...}.
 *   - Успокоение до 1,5 с (драйвер отвечает «доехал» раньше, чем вал замер).
 *   - Пока в очереди ждёт следующая команда, успокоение и подгон пропускаются:
 *     серия шагов идёт без пауз.
 *
 * 3.3-esp32: ИСПРАВЛЕНА ОБРАТНАЯ ЗАДАЧА. В исходном скетче шарнир основания
 *   и шарнир платформы в формуле сидели на одном радиусе (оба на −(R−r)),
 *   а в коэффициентах прямой локтя — на нуле. Из-за этого тяга выходила не
 *   710 мм, а 723…750 в зависимости от позы, углы плеч врали на 6…13°
 *   (в доме 9,6° вместо 16,4°), и точка (0,0,400) «не дотягивалась».
 *   Теперь классическая формула: шарнир основания на −R, платформы на −r.
 *
 * 3.4-esp32: СТОРОЖЕВОЙ ТАЙМЕР на главный цикл. На железе плата один раз
 *   молча зависла на 28 минут (последний ответ — done, дальше тишина на все
 *   команды, USB жив). У ESP32 задача loop() по умолчанию не под сторожем, и
 *   зависание вечное. Теперь loop() обязан отмечаться раз в WDT_TIMEOUT_S,
 *   иначе плата перезагружается и шлёт "ready" с причиной "wdt".
 *   Диагностика: {"type":"wdt_test"} — нарочно виснет, через 8 с должен
 *   прийти ready.
 */

#include <HardwareSerial.h>
#include <Preferences.h>
#include <ArduinoJson.h>
#include <esp_task_wdt.h>
#include <math.h>
#include <string.h>

#define FW_VERSION "3.5-esp32"

// =======================================================
// ПИНЫ ESP32 И ШИНА RS485
// =======================================================
#define RS485_TX_PIN 15   // DI (передача)
#define RS485_RX_PIN 5    // RO (приём)
#define RS485_RTS_PIN 19  // DE/RE (переключение приёма/передачи)
#define GRIPPER_PIN 13    // серво захвата
#define VACUUM_PIN 4      // реле/MOSFET присоски. Не используешь — не подключай
#define VACUUM_ACTIVE_HIGH 1

HardwareSerial RS485(1);
const uint32_t RS485_BAUD = 250000;

// Серво через LEDC — чтобы не тянуть ESP32Servo как зависимость
const int GRIP_LEDC_CHANNEL = 0;
const int GRIP_LEDC_FREQ = 50;      // 50 Гц = период 20 мс
const int GRIP_LEDC_BITS = 16;

// =======================================================
// ГЕОМЕТРИЯ DELTA, мм; должна совпадать с delta_kinematics.py.
// Плечо и тяга: замеры владельца между центрами шарниров, 2026-09-17.
// =======================================================
const float BASE_RADIUS     = 68.4;
const float EFFECTOR_RADIUS = 28.8;
const float UPPER_ARM       = 300.0;
const float LOWER_ARM       = 510.0;
const float MOTOR_ANGLES[3] = {-90.0, 30.0, 150.0};

// MStep 16 → 3200 импульсов на оборот ВАЛА МОТОРА (подтверждено энкодером:
// 5,2 тика на импульс при 16384 тиках/оборот).
const float PULSES_PER_REV        = 3200.0;
const float MOTOR_STEPS_PER_DEG   = PULSES_PER_REV / 360.0;   // 8.8888

/*
 * Редуктор между мотором и плечом. Плечо поворачивается в GEAR_RATIO раз
 * меньше мотора, поэтому импульсов на градус ПЛЕЧА нужно во столько же раз
 * больше. Исходный скетч считал привод прямым (1:1) — схват ходил на
 * несколько сантиметров вместо заданных двухсот миллиметров.
 * Меняется на лету: {"type":"config","gear":5}. После смены — заново setpos.
 */
const float GEAR_RATIO_DEFAULT = 1.0;
float gearRatio = GEAR_RATIO_DEFAULT;
float stepsPerDegree() { return MOTOR_STEPS_PER_DEG * gearRatio; }

// =======================================================
// НАПРАВЛЕНИЯ
// =======================================================
const float IK_Z_SIGN = -1.0;
/*
 * Знак направления каждого мотора. Мотор, смонтированный зеркально,
 * при общей команде «вниз» ведёт своё плечо вверх — лечится сменой знака.
 * Задаётся с хоста: {"type":"config","dir":[-1,1,-1]} и сохраняется в NVS.
 */
const int8_t MOTOR_DIR_DEFAULT[3] = {-1, -1, -1};
int8_t MOTOR_DIR_SIGN[3] = {-1, -1, -1};
const float MOTOR_ZERO_OFFSET_DEG[3] = {0.0, 0.0, 0.0};

// =======================================================
// РАБОЧАЯ ОБЛАСТЬ
// =======================================================
/*
 * Рабочая область. Значения по умолчанию — из исходной прошивки,
 * но их можно задать с хоста: {"type":"limits","xlim":..,"ylim":..,
 * "zmin":..,"zmax":..,"zhome":..,"amin":..,"amax":..,"save":true}
 * С "save" параметры пишутся в NVS и переживают перезагрузку.
 * {"type":"limits","reset":true} возвращает заводские и стирает сохранённое.
 */
/*
 * Границы — коробка, внутри которой прошивка ещё проверяет каждую точку
 * по углам плеч (RAW_ANGLE_MIN/MAX). По геометрии при углах −50…+75°
 * достижимы Z 386…1041 мм по центру и круг радиусом ~500 мм на средней высоте,
 * поэтому коробка задана широко; недостижимые углы коробки отклоняются
 * поточечно (ANGLE_OUT_OF_RANGE), а не запретом заранее.
 */
const float X_LIMIT_DEFAULT = 350.0;
const float Y_LIMIT_DEFAULT = 350.0;
const float Z_MIN_DEFAULT   = 450.0;   // выше
const float Z_MAX_DEFAULT   = 1000.0;  // ниже
const float Z_HOME_DEFAULT  = 700.0;
const float ANGLE_MIN_DEFAULT = -50.0; // механический предел плеча
const float ANGLE_MAX_DEFAULT =  75.0;

float X_LIMIT_MM = X_LIMIT_DEFAULT;
float Y_LIMIT_MM = Y_LIMIT_DEFAULT;
float Z_MIN_MM   = Z_MIN_DEFAULT;
float Z_MAX_MM   = Z_MAX_DEFAULT;
// Зона по Z — между двумя числами zmin/zmax, порядок любой (меньше Z = выше).
static inline float zLo() { return Z_MIN_MM < Z_MAX_MM ? Z_MIN_MM : Z_MAX_MM; }
static inline float zHi() { return Z_MIN_MM < Z_MAX_MM ? Z_MAX_MM : Z_MIN_MM; }
float Z_HOME_MM  = Z_HOME_DEFAULT;
float RAW_ANGLE_MIN = ANGLE_MIN_DEFAULT;
float RAW_ANGLE_MAX = ANGLE_MAX_DEFAULT;

Preferences prefs;
bool configFromNvs = false;

/*
 * Контроль позиционирования по энкодерам.
 * После каждого движения читаем 0x31 (энкодер, 16384 тиков/оборот) у всех
 * трёх драйверов и сравниваем с тем, что скомандовали (currentMotorPulses).
 * Оба счётчика обнуляются одной командой 0x92 при setpos, поэтому живут
 * в одной системе отсчёта. 16384 / 3200 = 5.12 тика на импульс.
 */
const float ENC_TICKS_PER_PULSE = 16384.0 / 3200.0;
float posErrWarnPulses = 4.0;          // ≈0.45° вала — дальше считаем ошибкой
bool  verifyAfterMove = true;

// Драйвер отвечает «доехал» раньше, чем контур дотянул вал (на железе: 13
// импульсов недолёта в момент ответа). Поэтому после завершения движения
// ждём, пока энкодеры перестанут меняться, и только тогда отдаём done.
const uint32_t SETTLE_POLL_MS   = 40;
const uint32_t SETTLE_MAX_MS    = 1500;      // на железе вал доезжает и через 0,5 с после «доехал»
const long     SETTLE_STABLE_TICKS = 2;      // ≈0.4 импульса
const uint8_t  SETTLE_STABLE_POLLS = 3;      // столько опросов подряд без сдвига = замер
bool     settling = false;
uint32_t settleStartMs = 0, settleNextMs = 0;
long     settlePrevEnc[3] = {0, 0, 0};
uint8_t  settleStableCount = 0;
uint32_t lastSettleMs = 0;                   // сколько ждали в последний раз (для done)
long  lastEnc[3] = {0, 0, 0};
float lastErrPulses[3] = {0, 0, 0};
bool  lastEncValid = false;

/*
 * Авто-подгон. Драйвер говорит «доехал», а вал останавливается в нескольких
 * импульсах от цели. После успокоения сравниваем энкодер с заданием и, если
 * промах больше допуска, докручиваем мотор на величину промаха — до
 * FIX_MAX_PASSES раз. Поправка живёт в кадре драйвера (fixOffset), задание
 * (currentMotorPulses) не трогаем. В done приходит "fix":N.
 */
bool     autoFix = true;
const uint8_t  FIX_MAX_PASSES = 3;
const uint16_t FIX_RPM = 2;
const uint32_t FIX_DEADLINE_MS = 1500;
uint8_t  fixPass = 0;
bool     fixing = false;                     // текущее движение — корректирующее
long     fixOffset[3] = {0, 0, 0};

/*
 * Энкодеры в покое. Пока плата ничего не делает, раз в ENC_POLL_MS читает
 * энкодеры и при сдвиге валов (рукой, с отпущенными моторами) шлёт
 * {"event":"enc",...} — пульт видит движение живьём.
 */
const uint32_t ENC_POLL_MS = 250;
const uint32_t ENC_POLL_BACKOFF_MS = 2000;   // драйверы молчат — не долбим шину
const long     ENC_EMIT_TICKS = 3;
uint32_t encPollNextMs = 0;
long     encEmitted[3] = {0, 0, 0};
bool     encEmittedValid = false;
bool     motorsHeld = true;                  // enable off → false: плечи можно двигать рукой

// Ток и режим драйверов. Прочитать их обратно протокол не умеет,
// поэтому храним последнее, что задали (0 = ещё не задавали с хоста).
uint16_t driverCurrentMa = 0;
uint8_t  driverHoldLevel = 0;
int8_t   driverMode = -1;
uint8_t  driverAck = 0;      // биты: какие драйверы подтвердили последнюю настройку

/*
 * ЗАЩИТА ОТ УПОРА (3.5).
 * Во время движения плата по кругу спрашивает у драйверов ошибку слежения вала
 * (0x39: разница между тем, где вал должен быть, и где он есть; 51200 ед. = 360°).
 * Пока платформа едет свободно, ошибка — доли градуса. Упёрлась в пол/предмет —
 * мотор отстаёт, ошибка растёт за десятки миллисекунд. Два опроса подряд выше
 * порога → аварийный стоп всем трём, снятие защиты драйверов, отвод плеч ВВЕРХ
 * на retractDeg малой скоростью, синхронизация сброшена (нужен setpos).
 * То же — если после остановки промах по энкодеру больше порога (медленный упор).
 * В покое: сдвиг валов больше desyncPulses при «синхронизировано» (рукой,
 * перезагрузка драйверов — их счётчики становятся нулём) → синхронизация сброшена.
 * Концевик-бампер: вход bumpPin (−1 = нет); замыкание во время движения = упор.
 */
const uint32_t GUARD_PERIOD_MS = 30;         // опрос 0x39 по кругу; 0xF1 — каждый 4-й слот
const uint8_t  GUARD_F1_EVERY = 4;
uint8_t  guardSlot = 0;
long     restEnc[3] = {0, 0, 0};              // энкодеры в покое после последнего хода/setpos — база для desync
bool     restEncValid = false;
uint8_t  bumpCount = 0;                       // антидребезг бампера: подряд активных чтений
int8_t   moveDirSign[3] = {0, 0, 0};          // знак хода каждого мотора в текущем движении (кадр драйвера)
const uint16_t RETRACT_RPM = 3;
const uint16_t RETRACT_RAMP_MS = 300;
bool     guardEnabled = true;                // NVS "guard" > 0
float    guardShaftDeg = 6.0;                // порог ошибки вала, ° (NVS "guard")
uint8_t  guardNeed = 2;                      // опросов подряд с превышением
float    retractDeg = 3.0;                   // отвод плеч вверх после упора, ° плеча (NVS "retract")
float    desyncPulses = 20.0;                // сдвиг в покое, импульсов (≈0.8° плеча) (NVS "desync")
int8_t   bumpPin = -1;                       // GPIO концевика (NVS "bump"), −1 = нет
bool     bumpActiveLow = true;               // замкнут на землю = сработал
long     drvShaftErr[4] = {0, 0, 0, 0};      // 0x39, ед. 360/51200 °
long     drvEncCarry[4] = {0, 0, 0, 0};      // 0x30 обороты
uint16_t drvEncRaw[4] = {0, 0, 0, 0};        // 0x30 положение в обороте 0…16383
uint8_t  guardHits[4] = {0, 0, 0, 0};
uint8_t  guardIndex = 0;
float    shaftMaxDeg = 0.0;                  // максимум ошибки вала за движение (телеметрия в done)
bool     stallActive = false;                // идёт отвод после упора
uint32_t stallRetractUntilMs = 0;
uint32_t stallCount = 0;

// Настройки MKS SERVO57D
uint16_t currentMaxSpeedRpm = 600;   // потолок по валу; до 3000 в режиме SR_vFOC
uint8_t  currentAccel = 250;         // разгон мотора с самым длинным ходом; 250 = быстрый

/*
 * Скорость платформы, мм/с. Время хода = путь / feed; из него — об/мин мотора
 * с самым длинным ходом, остальным пропорционально меньше, разгон — так, чтобы
 * время разгона у всех совпало. Все три доезжают одновременно, путь близок
 * к прямой. currentMaxSpeedRpm остаётся потолком по валу.
 */
const float FEED_DEFAULT = 150.0;
float feedMmS = FEED_DEFAULT;
const uint16_t RPM_FLOOR = 1;        // 1 об/мин = 53 имп/с: медленнее MKS не умеет
/*
 * Время разгона до рабочей скорости, мс. У MKS шаг на 1 об/мин занимает
 * (256 − acc) × 50 мкс, поэтому acc считается из об/мин каждого мотора —
 * все трое разгоняются одинаковое время. Мгновенный старт/стоп (acc 250 при
 * малых об/мин) раскачивает платформу на длинных тягах.
 */
const uint16_t RAMP_DEFAULT_MS = 120;
uint16_t rampMs = RAMP_DEFAULT_MS;

// Ручные шаги
const float CART_XY_STEP_MM = 20.0;
const float CART_Z_STEP_MM  = 20.0;
const long  RAW_Z_STEPS     = 80;
const long  RAW_XY_MAIN     = 80;
const long  RAW_XY_SIDE     = 40;

// Захват
const int GRIP_CLOSED_ANGLE = 30;
const int GRIP_OPEN_ANGLE   = 90;
const uint16_t GRIP_DWELL_MS   = 400;
const uint16_t VACUUM_DWELL_MS = 350;

// Цикл pick по умолчанию
const float DEFAULT_Z_SAFE = 620.0;
const float DEFAULT_DROP_X = 0.0;
const float DEFAULT_DROP_Y = 100.0;

// Страховка по времени, если драйверы не отвечают
const uint32_t MOVE_TIME_MARGIN_MS = 1500;  // запас сверх расчётного времени
const uint32_t MOVE_TIME_MIN_MS    = 800;   // меньше этого движение не бывает
const uint32_t MOVE_TIME_MAX_MS    = 60000; // абсолютный потолок ожидания (медленный длинный ход)
const uint32_t POLL_START_MS       = 150;   // после старта даём моторам тронуться
const uint32_t POLL_PERIOD_MS      = 70;    // опрос 0xF1 по кругу
const uint8_t  BUS_GAP_MS          = 4;     // пауза между кадрами разным драйверам

// =======================================================
// СОСТОЯНИЕ
// =======================================================
const uint16_t SERIAL_BUFFER_LIMIT = 420;
char serialBuffer[SERIAL_BUFFER_LIMIT + 1];
uint16_t serialLen = 0;
int jsonDepth = 0;

struct Point3D { float x; float y; float z; };

Point3D curPos = {0.0, 0.0, Z_HOME_MM};
Point3D tarPos = {0.0, 0.0, Z_HOME_MM};
Point3D queueTail = {0.0, 0.0, Z_HOME_MM};   // цель последнего шага в очереди — база для nudge
long currentMotorPulses[3] = {0, 0, 0};

/*
 * Смещение нуля драйверов.
 *
 * setpos обнуляет счётчики драйверов командой 0x92, то есть их ноль —
 * это ТЕКУЩАЯ поза. А angleToSteps() считает импульсы от нулевого угла плеча.
 * В исходном скетче эти две системы отсчёта не согласовывались, и первая же
 * команда после setpos уезжала на всю абсолютную величину:
 * шаг 5 мм по Z (7 импульсов) превращался в 92 импульса.
 *
 * Теперь при setpos запоминаем абсолютные импульсы позы, и в драйверы
 * всегда уходит разность — ровно то, на сколько надо сместиться.
 */
long zeroOffsetPulses[3] = {0, 0, 0};

bool positionSynced = false;
bool isMoving = false;
bool vacuumOn = false;
bool driverFeedbackSeen = false;     // хоть раз пришёл ответ от драйвера?

uint8_t  pendingMotors = 0;          // биты 0..2 — какие моторы ещё едут
uint32_t moveStartMs = 0;
uint32_t moveDeadlineMs = 0;
uint32_t nextPollMs = 0;
uint8_t  pollIndex = 0;
const char* lastFbSource = "driver";  // driver | poll | timer

// Последние ответы драйверов на запросы состояния (для команды drv)
int8_t  drvStatus[4]  = {-1, -1, -1, -1};   // 0xF1
int8_t  drvProtect[4] = {-1, -1, -1, -1};   // 0x3E
int8_t  drvEnable[4]  = {-1, -1, -1, -1};   // 0x3A
long    drvPulses[4]  = {0, 0, 0, 0};       // 0x33
long long drvEncoder[4] = {0, 0, 0, 0};     // 0x31
uint8_t drvSeen[4] = {0, 0, 0, 0};          // битовая маска: какие запросы ответили

// =======================================================
// ОЧЕРЕДЬ ШАГОВ
// =======================================================
enum StepKind : uint8_t { STEP_MOVE = 0, STEP_GRIP = 1, STEP_VACUUM = 2, STEP_WAIT = 3, STEP_RAW = 4 };

struct Step {
  uint8_t kind;
  float   x, y, z;
  float   param;
  int16_t id;
  bool    last;
};

const uint8_t QUEUE_SIZE = 16;       // на ESP32 памяти вдоволь
Step cmdQueue[QUEUE_SIZE];
uint8_t qHead = 0, qCount = 0;

int16_t  activeId = -1;
bool     activeLast = false;
bool     waiting = false;
uint32_t waitUntil = 0;

// =======================================================
// ПРОТОТИПЫ
// =======================================================
void sendMksAbsMove(uint8_t addr, long targetPulses, uint16_t speedRpm, uint8_t acc);
void sendMksRelMove(uint8_t addr, long deltaPulses, uint16_t speedRpm, uint8_t acc);
void sendMksZero(uint8_t addr);
void sendMksEStop(uint8_t addr);
void sendMksSimple(uint8_t addr, uint8_t cmd);
void sendMksEnable(uint8_t addr, bool on);
void pollRs485();
void serviceMotion();
bool waitDriverReply(uint8_t addr, uint8_t cmd, uint32_t timeoutMs);
void printDriverDiag();
bool readEncoders();
void printVerify(const __FlashStringHelper* statusName);
float actualArmAngle(uint8_t i);
void readSerialCommands();
void processSimpleCommand(char cmd);
void processJsonCommand(const char* json);
void printStatus();
void printInfo();
bool calculateAngles(float x, float y, float userZ, float angles[3], bool printErrors);
long angleToSteps(uint8_t motorIndex, float rawAngleDeg);
long targetPulses(uint8_t motorIndex, float rawAngleDeg);
bool startCartesianMove(float x, float y, float z, int16_t id);
bool enqueueMove(float x, float y, float z, int16_t id, bool last);
Point3D relBase();          // явный прототип: сборщик Arduino иначе ставит свой выше struct Point3D
void serviceQueue();
void serviceEncPoll();
bool startFixPass();
void markEncEmitted();
void queueClear();
void hardStop();
void triggerStall(uint8_t addr, float errDeg, const char* why);
void guardCheck(uint8_t addr);
void serviceStall();
void setGripper(int angle);
void setVacuum(bool on);
void emitError(const char* code, int16_t id);
void emitDone(int16_t id);
void emitStep(int16_t id);

// =======================================================
// НАСТРОЙКИ В NVS
// =======================================================
void loadConfig() {
  if (!prefs.begin("delta", true)) return;      // read-only
  if (prefs.isKey("xlim")) {
    X_LIMIT_MM    = prefs.getFloat("xlim",  X_LIMIT_DEFAULT);
    Y_LIMIT_MM    = prefs.getFloat("ylim",  Y_LIMIT_DEFAULT);
    Z_MIN_MM      = prefs.getFloat("zmin",  Z_MIN_DEFAULT);
    Z_MAX_MM      = prefs.getFloat("zmax",  Z_MAX_DEFAULT);
    Z_HOME_MM     = prefs.getFloat("zhome", Z_HOME_DEFAULT);
    RAW_ANGLE_MIN = prefs.getFloat("amin",  ANGLE_MIN_DEFAULT);
    RAW_ANGLE_MAX = prefs.getFloat("amax",  ANGLE_MAX_DEFAULT);
    gearRatio     = prefs.getFloat("gear",  GEAR_RATIO_DEFAULT);
    currentMaxSpeedRpm = prefs.getUShort("speed", 600);
    feedMmS       = prefs.getFloat("feed", FEED_DEFAULT);
    rampMs        = prefs.getUShort("ramp", RAMP_DEFAULT_MS);
    autoFix       = prefs.getBool("afix", true);
    MOTOR_DIR_SIGN[0] = (int8_t)prefs.getChar("d1", MOTOR_DIR_DEFAULT[0]);
    MOTOR_DIR_SIGN[1] = (int8_t)prefs.getChar("d2", MOTOR_DIR_DEFAULT[1]);
    MOTOR_DIR_SIGN[2] = (int8_t)prefs.getChar("d3", MOTOR_DIR_DEFAULT[2]);
    driverCurrentMa = prefs.getUShort("ma", 0);
    driverHoldLevel = prefs.getUChar("hold", 0);
    guardShaftDeg = prefs.getFloat("guard", 6.0);
    guardEnabled  = guardShaftDeg > 0.0;
    retractDeg    = prefs.getFloat("retract", 3.0);
    desyncPulses  = prefs.getFloat("desync", 20.0);
    bumpPin       = (int8_t)prefs.getChar("bump", -1);
    configFromNvs = true;
  }
  prefs.end();
}

void saveConfig() {
  prefs.begin("delta", false);
  prefs.putFloat("xlim",  X_LIMIT_MM);
  prefs.putFloat("ylim",  Y_LIMIT_MM);
  prefs.putFloat("zmin",  Z_MIN_MM);
  prefs.putFloat("zmax",  Z_MAX_MM);
  prefs.putFloat("zhome", Z_HOME_MM);
  prefs.putFloat("amin",  RAW_ANGLE_MIN);
  prefs.putFloat("amax",  RAW_ANGLE_MAX);
  prefs.putFloat("gear",  gearRatio);
  prefs.putUShort("speed", currentMaxSpeedRpm);
  prefs.putFloat("feed", feedMmS);
  prefs.putUShort("ramp", rampMs);
  prefs.putBool("afix", autoFix);
  prefs.putChar("d1", MOTOR_DIR_SIGN[0]);
  prefs.putChar("d2", MOTOR_DIR_SIGN[1]);
  prefs.putChar("d3", MOTOR_DIR_SIGN[2]);
  prefs.putUShort("ma", driverCurrentMa);
  prefs.putUChar("hold", driverHoldLevel);
  prefs.putFloat("guard", guardEnabled ? guardShaftDeg : 0.0);
  prefs.putFloat("retract", retractDeg);
  prefs.putFloat("desync", desyncPulses);
  prefs.putChar("bump", bumpPin);
  prefs.end();
  configFromNvs = true;
}

void resetConfig() {
  prefs.begin("delta", false);
  prefs.clear();
  prefs.end();
  X_LIMIT_MM = X_LIMIT_DEFAULT;  Y_LIMIT_MM = Y_LIMIT_DEFAULT;
  Z_MIN_MM = Z_MIN_DEFAULT;      Z_MAX_MM = Z_MAX_DEFAULT;
  Z_HOME_MM = Z_HOME_DEFAULT;
  RAW_ANGLE_MIN = ANGLE_MIN_DEFAULT; RAW_ANGLE_MAX = ANGLE_MAX_DEFAULT;
  gearRatio = GEAR_RATIO_DEFAULT;
  currentMaxSpeedRpm = 600;
  feedMmS = FEED_DEFAULT; rampMs = RAMP_DEFAULT_MS; autoFix = true;
  for (int i = 0; i < 3; i++) MOTOR_DIR_SIGN[i] = MOTOR_DIR_DEFAULT[i];
  driverCurrentMa = 0; driverHoldLevel = 0;
  configFromNvs = false;
}

// {"dir":[-1,1,-1]} → знаки моторов. true, если что-то изменилось.
bool applyDirArray(JsonVariant v) {
  JsonArray arr = v.as<JsonArray>();
  if (arr.isNull() || arr.size() != 3) return false;
  bool changed = false;
  for (int i = 0; i < 3; i++) {
    int d = arr[i].as<int>();
    if (d != 1 && d != -1) return false;
    if (d != MOTOR_DIR_SIGN[i]) { MOTOR_DIR_SIGN[i] = (int8_t)d; changed = true; }
  }
  return changed;
}

void printLimits(const __FlashStringHelper* statusName) {
  Serial.print(F("{\"status\":\"")); Serial.print(statusName); Serial.print(F("\""));
  Serial.print(F(",\"xlim\":"));  Serial.print(X_LIMIT_MM, 1);
  Serial.print(F(",\"ylim\":"));  Serial.print(Y_LIMIT_MM, 1);
  Serial.print(F(",\"zmin\":"));  Serial.print(Z_MIN_MM, 1);
  Serial.print(F(",\"zmax\":"));  Serial.print(Z_MAX_MM, 1);
  Serial.print(F(",\"zhome\":")); Serial.print(Z_HOME_MM, 1);
  Serial.print(F(",\"amin\":"));  Serial.print(RAW_ANGLE_MIN, 1);
  Serial.print(F(",\"amax\":"));  Serial.print(RAW_ANGLE_MAX, 1);
  Serial.print(F(",\"gear\":"));  Serial.print(gearRatio, 2);
  Serial.print(F(",\"steps_per_deg\":")); Serial.print(stepsPerDegree(), 2);
  Serial.print(F(",\"dir\":[")); Serial.print(MOTOR_DIR_SIGN[0]); Serial.print(F(","));
  Serial.print(MOTOR_DIR_SIGN[1]); Serial.print(F(",")); Serial.print(MOTOR_DIR_SIGN[2]); Serial.print(F("]"));
  Serial.print(F(",\"ma\":")); Serial.print(driverCurrentMa);
  Serial.print(F(",\"hold\":")); Serial.print(driverHoldLevel * 10);
  Serial.print(F(",\"drvmode\":")); Serial.print(driverMode);
  Serial.print(F(",\"speed\":")); Serial.print(currentMaxSpeedRpm);
  Serial.print(F(",\"feed\":")); Serial.print(feedMmS, 1);
  Serial.print(F(",\"ramp\":")); Serial.print(rampMs);
  Serial.print(F(",\"saved\":")); Serial.print(configFromNvs ? F("true") : F("false"));
  Serial.print(F(",\"synced\":")); Serial.print(positionSynced ? F("true") : F("false"));
  Serial.println(F("}"));
}

// =======================================================
// SETUP / LOOP
// =======================================================
const uint32_t WDT_TIMEOUT_S = 8;   // самое долгое штатное действие — test (3,6 с)

void setup() {
  Serial.begin(115200);
  loadConfig();

  // Сторож на главный цикл: зависание → перезагрузка, а не вечное молчание
  esp_task_wdt_config_t wdt = { .timeout_ms = WDT_TIMEOUT_S * 1000, .idle_core_mask = 0, .trigger_panic = true };
  esp_task_wdt_reconfigure(&wdt);
  esp_task_wdt_add(NULL);

  RS485.begin(RS485_BAUD, SERIAL_8N1, RS485_RX_PIN, RS485_TX_PIN);
  if (bumpPin >= 0) pinMode(bumpPin, INPUT_PULLUP);
  RS485.setPins(RS485_RX_PIN, RS485_TX_PIN, -1, RS485_RTS_PIN);
  RS485.setMode(UART_MODE_RS485_HALF_DUPLEX);

  // Серво через LEDC (API отличается в ядрах 2.x и 3.x)
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(GRIPPER_PIN, GRIP_LEDC_FREQ, GRIP_LEDC_BITS);
#else
  ledcSetup(GRIP_LEDC_CHANNEL, GRIP_LEDC_FREQ, GRIP_LEDC_BITS);
  ledcAttachPin(GRIPPER_PIN, GRIP_LEDC_CHANNEL);
#endif
  setGripper(GRIP_OPEN_ANGLE);

  pinMode(VACUUM_PIN, OUTPUT);
  setVacuum(false);

  // Сброс счётчиков энкодеров при запуске (команда 0x92) — как в исходнике.
  // Смещение нуля тоже нулевое: пока не было setpos, системы отсчёта совпадают.
  for (int i = 0; i < 3; i++) { currentMotorPulses[i] = 0; zeroOffsetPulses[i] = 0; }
  delay(100);
  sendMksZero(1); delay(10);
  sendMksZero(2); delay(10);
  sendMksZero(3); delay(10);

  // Сохранённый ток применяем при каждом включении: драйверы могут
  // хранить своё, но пусть источником истины будет наша память.
  if (driverCurrentMa) {
    for (uint8_t a = 1; a <= 3; a++) { sendMksCurrent(a, driverCurrentMa); delay(BUS_GAP_MS); }
  }
  if (driverHoldLevel) {
    for (uint8_t a = 1; a <= 3; a++) { sendMksHold(a, driverHoldLevel); delay(BUS_GAP_MS); }
  }

  Serial.print(F("{\"status\":\"ready\",\"synced\":false,\"fw\":\"" FW_VERSION "\",\"bus\":\"rs485\",\"mode\":\"queue\",\"reset\":\""));
  switch (esp_reset_reason()) {
    case ESP_RST_TASK_WDT: case ESP_RST_INT_WDT: case ESP_RST_WDT: Serial.print(F("wdt")); break;
    case ESP_RST_PANIC:    Serial.print(F("panic")); break;
    case ESP_RST_BROWNOUT: Serial.print(F("brownout")); break;
    case ESP_RST_SW:       Serial.print(F("sw")); break;
    case ESP_RST_POWERON:  Serial.print(F("poweron")); break;
    default:               Serial.print(F("ext")); break;   // кнопка/DTR
  }
  Serial.println(F("\"}"));
}

void loop() {
  esp_task_wdt_reset(); // цикл жив
  pollRs485();          // ответы драйверов = подтверждение движения
  serviceMotion();      // завершение движения по ответу или по таймауту
  serviceStall();       // отвод после упора, затем отчёт
  serviceSettle();      // ждём, пока энкодеры замрут, потом подгон / done
  serviceQueue();       // следующий шаг очереди
  serviceEncPoll();     // в покое — энкодеры живьём
  readSerialCommands();
}

// =======================================================
// MKS SERVO57D — ОТПРАВКА
// =======================================================
void sendMksAbsMove(uint8_t addr, long targetPulses, uint16_t speedRpm, uint8_t acc) {
  uint8_t buf[11];
  buf[0] = 0xFA;
  buf[1] = addr;
  buf[2] = 0xFE;                      // абсолютное позиционирование
  buf[3] = (speedRpm >> 8) & 0xFF;
  buf[4] = speedRpm & 0xFF;
  buf[5] = acc;
  buf[6] = (targetPulses >> 24) & 0xFF;
  buf[7] = (targetPulses >> 16) & 0xFF;
  buf[8] = (targetPulses >> 8) & 0xFF;
  buf[9] = targetPulses & 0xFF;

  uint8_t crc = 0;
  for (int i = 0; i < 10; i++) crc = (crc + buf[i]) & 0xFF;
  buf[10] = crc;

  RS485.write(buf, 11);
}

/*
 * Относительное движение по импульсам (0xFD). Направление — старший бит
 * байта 3 (0 = CCW/вперёд, 1 = CW), импульсы — беззнаковые.
 * Не зависит от абсолютного нуля драйвера, поэтому годится как эталонный
 * тест «крутится ли мотор в обе стороны».
 */
void sendMksRelMove(uint8_t addr, long deltaPulses, uint16_t speedRpm, uint8_t acc) {
  // Проверено на железе: dir=1 даёт +импульсы/+энкодер, ровно как
  // положительная цель у 0xFE. Так обе команды живут в одной системе знаков.
  uint8_t dir = (deltaPulses >= 0) ? 1 : 0;
  unsigned long pulses = (deltaPulses >= 0) ? deltaPulses : -deltaPulses;
  uint8_t buf[11];
  buf[0] = 0xFA;
  buf[1] = addr;
  buf[2] = 0xFD;
  buf[3] = (uint8_t)((dir << 7) | ((speedRpm >> 8) & 0x0F));
  buf[4] = speedRpm & 0xFF;
  buf[5] = acc;
  buf[6] = (pulses >> 24) & 0xFF;
  buf[7] = (pulses >> 16) & 0xFF;
  buf[8] = (pulses >> 8) & 0xFF;
  buf[9] = pulses & 0xFF;
  uint8_t crc = 0;
  for (int i = 0; i < 10; i++) crc = (crc + buf[i]) & 0xFF;
  buf[10] = crc;
  RS485.write(buf, 11);
}

void sendMksSimple(uint8_t addr, uint8_t cmd) {
  uint8_t buf[4] = {0xFA, addr, cmd, 0};
  buf[3] = (buf[0] + buf[1] + buf[2]) & 0xFF;
  RS485.write(buf, 4);
}

// 0x83 рабочий ток, мА (57D: 0…5200, шаг 400; 42D: 0…3000, шаг 200)
void sendMksCurrent(uint8_t addr, uint16_t mA) {
  uint8_t buf[6] = {0xFA, addr, 0x83, (uint8_t)(mA >> 8), (uint8_t)(mA & 0xFF), 0};
  buf[5] = (buf[0] + buf[1] + buf[2] + buf[3] + buf[4]) & 0xFF;
  RS485.write(buf, 6);
}

// 0x9B ток удержания, 1…8 = 10…80 % от рабочего. В режимах vFOC не действует.
void sendMksHold(uint8_t addr, uint8_t level) {
  uint8_t buf[5] = {0xFA, addr, 0x9B, level, 0};
  buf[4] = (buf[0] + buf[1] + buf[2] + buf[3]) & 0xFF;
  RS485.write(buf, 5);
}

// 0x82 режим: 0 CR_OPEN 1 CR_CLOSE 2 CR_vFOC 3 SR_OPEN 4 SR_CLOSE 5 SR_vFOC
void sendMksMode(uint8_t addr, uint8_t mode) {
  uint8_t buf[5] = {0xFA, addr, 0x82, mode, 0};
  buf[4] = (buf[0] + buf[1] + buf[2] + buf[3]) & 0xFF;
  RS485.write(buf, 5);
}

void sendMksEnable(uint8_t addr, bool on) {
  uint8_t buf[5] = {0xFA, addr, 0xF3, (uint8_t)(on ? 1 : 0), 0};
  buf[4] = (buf[0] + buf[1] + buf[2] + buf[3]) & 0xFF;
  RS485.write(buf, 5);
}

void sendMksZero(uint8_t addr) {
  uint8_t buf[4] = {0xFA, addr, 0x92, 0};
  buf[3] = (buf[0] + buf[1] + buf[2]) & 0xFF;
  RS485.write(buf, 4);
}

void sendMksEStop(uint8_t addr) {
  uint8_t buf[4] = {0xFA, addr, 0xF7, 0};
  buf[3] = (buf[0] + buf[1] + buf[2]) & 0xFF;
  RS485.write(buf, 4);
}

// =======================================================
// MKS SERVO57D — ПРИЁМ
// Ответ: 0xFB, адрес, команда, данные, CRC. Длина зависит от команды.
// Для 0xFE/0xFD: статус 0 = отказ, 1 = поехал, 2 = доехал, 3 = упор.
// Для 0xF1:      0 = сбой, 1 = стоит, 2 = разгон, 3 = торможение, 4 = ход
// =======================================================
uint8_t rxBuf[16];
uint8_t rxLen = 0;

uint8_t replyLength(uint8_t cmd) {
  switch (cmd) {
    case 0x30: return 10;   // int32 carry + uint16 value
    case 0x31: return 10;   // int48 encoder addition
    case 0x33: return 8;    // int32 pulses
    case 0x39: return 8;    // int32 angle error
    default:   return 5;    // однобайтовый статус
  }
}

long long readSigned(const uint8_t* b, uint8_t n) {
  long long v = 0;
  for (uint8_t i = 0; i < n; i++) v = (v << 8) | b[i];
  uint8_t bits = n * 8;
  if (bits < 64 && (v & (1LL << (bits - 1)))) v -= (1LL << bits);
  return v;
}

void handleDriverFrame(uint8_t addr, uint8_t cmd, const uint8_t* data, uint8_t dataLen) {
  driverFeedbackSeen = true;
  if (addr < 1 || addr > 3) return;
  uint8_t bit = 1 << (addr - 1);

  switch (cmd) {
    case 0xFE: case 0xFD: case 0xF4: case 0xF5: {
      uint8_t status = data[0];
      if (!isMoving) break;
      if (status == 2) {                       // доехал
        pendingMotors &= ~bit;
        lastFbSource = "driver";
      } else if (status == 0 || status == 3) { // отказ или упор
        pendingMotors &= ~bit;
        Serial.print(F("{\"error\":\"DRIVER_FAULT\",\"motor\":"));
        Serial.print(addr);
        Serial.print(F(",\"code\":"));
        Serial.print(status);
        Serial.println(status == 3 ? F(",\"msg\":\"end limit stopped\"}")
                                   : F(",\"msg\":\"run fail\"}"));
        if (guardEnabled) triggerStall(addr, 0.0, status == 3 ? "driver_limit" : "driver_fail");
      }
      break;
    }
    case 0xF1:
      drvStatus[addr] = data[0]; drvSeen[addr] |= 1;
      // опрос во время движения: «стоит» после старта = доехал
      if (isMoving && (pendingMotors & bit) && data[0] == 1 &&
          millis() - moveStartMs > POLL_START_MS) {
        pendingMotors &= ~bit;
        lastFbSource = "poll";
      }
      if (isMoving && data[0] == 0) {
        pendingMotors &= ~bit;
        Serial.print(F("{\"error\":\"DRIVER_FAULT\",\"motor\":"));
        Serial.print(addr);
        Serial.println(F(",\"code\":0,\"msg\":\"status query fail\"}"));
        if (guardEnabled) triggerStall(addr, 0.0, "driver_fail");
      }
      break;
    case 0x83: case 0x9B: case 0x82:
      if (data[0] == 1) driverAck |= bit;
      break;
    case 0x3E: drvProtect[addr] = data[0]; drvSeen[addr] |= 2; break;
    case 0x3A: drvEnable[addr]  = data[0]; drvSeen[addr] |= 4; break;
    case 0x33: drvPulses[addr]  = (long)readSigned(data, 4); drvSeen[addr] |= 8; break;
    case 0x31: drvEncoder[addr] = readSigned(data, 6); drvSeen[addr] |= 16; break;
    case 0x39: drvShaftErr[addr] = (long)readSigned(data, 4); drvSeen[addr] |= 32; guardCheck(addr); break;
    case 0x30: drvEncCarry[addr] = (long)readSigned(data, 4);
               drvEncRaw[addr] = ((uint16_t)data[4] << 8) | data[5]; drvSeen[addr] |= 64; break;
    default: break;   // 0x92, 0xF7, 0xF3, 0x3D — статусы, нам достаточно факта ответа
  }
}

void pollRs485() {
  while (RS485.available() > 0) {
    uint8_t b = (uint8_t)RS485.read();
    if (rxLen == 0 && b != 0xFB) continue;       // ждём начало кадра
    if (rxLen < sizeof(rxBuf)) rxBuf[rxLen++] = b;
    if (rxLen < 3) continue;

    uint8_t need = replyLength(rxBuf[2]);
    if (rxLen < need) continue;

    uint8_t crc = 0;
    for (uint8_t i = 0; i < need - 1; i++) crc = (crc + rxBuf[i]) & 0xFF;
    if (crc == rxBuf[need - 1]) {
      handleDriverFrame(rxBuf[1], rxBuf[2], &rxBuf[3], need - 4);
    }
    rxLen = 0;                                   // и при ошибке CRC — с нуля
  }
}

// Ждём конкретный ответ (для диагностики). Блокирует не дольше timeoutMs.
bool waitDriverReply(uint8_t addr, uint8_t cmd, uint32_t timeoutMs) {
  uint8_t mask = (cmd == 0xF1) ? 1 : (cmd == 0x3E) ? 2 : (cmd == 0x3A) ? 4 :
                 (cmd == 0x33) ? 8 : (cmd == 0x31) ? 16 : (cmd == 0x39) ? 32 : (cmd == 0x30) ? 64 : 0;
  drvSeen[addr] &= ~mask;
  sendMksSimple(addr, cmd);
  uint32_t t0 = millis();
  while (millis() - t0 < timeoutMs) {
    pollRs485();
    if (drvSeen[addr] & mask) return true;
    delay(1);
  }
  return false;
}

bool readEncoders() {
  lastEncValid = true;
  for (uint8_t addr = 1; addr <= 3; addr++) {
    if (waitDriverReply(addr, 0x31, 40)) lastEnc[addr - 1] = (long)drvEncoder[addr];
    else lastEncValid = false;
  }
  for (int i = 0; i < 3; i++)
    lastErrPulses[i] = lastEnc[i] / ENC_TICKS_PER_PULSE - (float)currentMotorPulses[i];
  return lastEncValid;
}

// Фактический угол плеча по энкодеру (та же формула, что angleToSteps, в обратную сторону)
float actualArmAngle(uint8_t i) {
  float absPulses = lastEnc[i] / ENC_TICKS_PER_PULSE + (float)zeroOffsetPulses[i];
  return absPulses / (stepsPerDegree() * MOTOR_DIR_SIGN[i]) - MOTOR_ZERO_OFFSET_DEG[i];
}

void printEncFields() {
  Serial.print(F(",\"enc\":[")); Serial.print(lastEnc[0]); Serial.print(F(","));
  Serial.print(lastEnc[1]); Serial.print(F(",")); Serial.print(lastEnc[2]); Serial.print(F("]"));
  Serial.print(F(",\"err\":[")); Serial.print(lastErrPulses[0], 1); Serial.print(F(","));
  Serial.print(lastErrPulses[1], 1); Serial.print(F(",")); Serial.print(lastErrPulses[2], 1); Serial.print(F("]"));
  Serial.print(F(",\"ang\":[")); Serial.print(actualArmAngle(0), 2); Serial.print(F(","));
  Serial.print(actualArmAngle(1), 2); Serial.print(F(",")); Serial.print(actualArmAngle(2), 2); Serial.print(F("]"));
  Serial.print(F(",\"enc_ok\":")); Serial.print(lastEncValid ? F("true") : F("false"));
}

void printVerify(const __FlashStringHelper* statusName) {
  bool ok = lastEncValid;
  for (int i = 0; i < 3; i++) if (fabs(lastErrPulses[i]) > posErrWarnPulses) ok = false;
  Serial.print(F("{\"status\":\"")); Serial.print(statusName); Serial.print(F("\""));
  Serial.print(F(",\"target\":[")); Serial.print(currentMotorPulses[0]); Serial.print(F(","));
  Serial.print(currentMotorPulses[1]); Serial.print(F(",")); Serial.print(currentMotorPulses[2]); Serial.print(F("]"));
  printEncFields();
  Serial.print(F(",\"x\":")); Serial.print(curPos.x, 1);
  Serial.print(F(",\"y\":")); Serial.print(curPos.y, 1);
  Serial.print(F(",\"z\":")); Serial.print(curPos.z, 1);
  Serial.print(F(",\"ok\":")); Serial.print(ok ? F("true") : F("false"));
  Serial.println(F("}"));
}

void warnPositionError() {
  for (int i = 0; i < 3; i++) {
    if (fabs(lastErrPulses[i]) > posErrWarnPulses) {
      Serial.print(F("{\"warn\":\"POSITION_ERROR\",\"motor\":")); Serial.print(i + 1);
      Serial.print(F(",\"err_pulses\":")); Serial.print(lastErrPulses[i], 1);
      Serial.print(F(",\"err_deg\":")); Serial.print(lastErrPulses[i] / stepsPerDegree(), 3);
      if (fixPass) { Serial.print(F(",\"after_fix\":")); Serial.print(fixPass); }
      Serial.println(F("}"));
    }
  }
}

// Эти энкодеры пульт уже видел — опрос в покое не будет слать их повторно
void markEncEmitted() {
  if (!lastEncValid) return;
  for (int i = 0; i < 3; i++) encEmitted[i] = lastEnc[i];
  encEmittedValid = true;
}

void printDriverDiag() {
  Serial.println(F("{\"status\":\"drv_begin\"}"));
  for (uint8_t addr = 1; addr <= 3; addr++) {
    bool s1 = waitDriverReply(addr, 0xF1, 40);
    bool s2 = waitDriverReply(addr, 0x3E, 40);
    bool s3 = waitDriverReply(addr, 0x3A, 40);
    bool s4 = waitDriverReply(addr, 0x33, 40);
    bool s5 = waitDriverReply(addr, 0x31, 40);
    bool s6 = waitDriverReply(addr, 0x39, 40);
    bool s7 = waitDriverReply(addr, 0x30, 40);
    Serial.print(F("{\"drv\":")); Serial.print(addr);
    Serial.print(F(",\"shaft_err_deg\":")); if (s6) Serial.print(drvShaftErr[addr] * 360.0 / 51200.0, 3); else Serial.print(F("null"));
    Serial.print(F(",\"enc_raw\":")); if (s7) Serial.print(drvEncRaw[addr]); else Serial.print(F("null"));
    Serial.print(F(",\"enc_turns\":")); if (s7) Serial.print(drvEncCarry[addr]); else Serial.print(F("null"));
    Serial.print(F(",\"alive\":")); Serial.print((s1 || s2 || s3 || s4 || s5) ? F("true") : F("false"));
    Serial.print(F(",\"motion\":")); Serial.print(s1 ? drvStatus[addr] : -1);
    Serial.print(F(",\"protect\":")); Serial.print(s2 ? drvProtect[addr] : -1);
    Serial.print(F(",\"enabled\":")); Serial.print(s3 ? drvEnable[addr] : -1);
    Serial.print(F(",\"pulses\":")); if (s4) Serial.print(drvPulses[addr]); else Serial.print(F("null"));
    Serial.print(F(",\"encoder\":")); if (s5) Serial.print((long)drvEncoder[addr]); else Serial.print(F("null"));
    Serial.print(F(",\"fw_pulses\":")); Serial.print(currentMotorPulses[addr - 1]);
    Serial.println(F("}"));
  }
  Serial.println(F("{\"status\":\"drv_end\",\"legend\":\"motion:0=fail 1=stop 2=accel 3=decel 4=run; protect:1=LOCKED; enabled:1=on\"}"));
}

// =======================================================
// ЗАВЕРШЕНИЕ ДВИЖЕНИЯ
// =======================================================
void finishMotion() {
  if (verifyAfterMove && lastEncValid) warnPositionError();
  if (lastEncValid) { for (int i = 0; i < 3; i++) restEnc[i] = lastEnc[i]; restEncValid = true; }
  else restEncValid = false;
  markEncEmitted();
  if (activeLast) emitDone(activeId);
  else            emitStep(activeId);
  activeId = -1;
  activeLast = false;
  fixing = false;
  fixPass = 0;
}

/*
 * Корректирующий ход: моторам с промахом больше допуска — цель минус промах
 * (в кадре драйвера). true = поехали, false = подгонять нечего.
 */
bool startFixPass() {
  uint8_t mask = 0;
  long cmd[3];
  for (int i = 0; i < 3; i++) {
    cmd[i] = currentMotorPulses[i] - fixOffset[i];
    if (fabs(lastErrPulses[i]) <= posErrWarnPulses) continue;
    long e = lroundf(lastErrPulses[i]);
    if (e == 0) continue;
    fixOffset[i] += e;
    cmd[i] = currentMotorPulses[i] - fixOffset[i];
    mask |= (1 << i);
  }
  if (!mask) return false;

  fixPass++;
  fixing = true;
  pendingMotors = mask;
  moveStartMs = millis();
  for (int gi = 0; gi < 4; gi++) guardHits[gi] = 0;
  moveDeadlineMs = moveStartMs + FIX_DEADLINE_MS;
  nextPollMs = moveStartMs + POLL_START_MS;
  lastFbSource = "driver";

  Serial.print(F("{\"event\":\"fix\",\"pass\":")); Serial.print(fixPass);
  Serial.print(F(",\"err\":[")); Serial.print(lastErrPulses[0], 1); Serial.print(F(","));
  Serial.print(lastErrPulses[1], 1); Serial.print(F(",")); Serial.print(lastErrPulses[2], 1);
  Serial.println(F("]}"));

  for (uint8_t i = 0; i < 3; i++) {
    if (!(mask & (1 << i))) continue;
    sendMksAbsMove(i + 1, cmd[i], FIX_RPM, accForRamp(FIX_RPM, rampMs));
    delay(BUS_GAP_MS);
  }
  isMoving = true;
  return true;
}

// В покое: энкодеры раз в ENC_POLL_MS, при сдвиге валов — событие enc
void serviceEncPoll() {
  if (isMoving || settling || waiting || qCount > 0) return;
  uint32_t now = millis();
  if ((int32_t)(now - encPollNextMs) < 0) return;
  encPollNextMs = now + ENC_POLL_MS;
  if (!readEncoders()) { encPollNextMs = now + ENC_POLL_BACKOFF_MS; return; }
  if (positionSynced && motorsHeld && !stallActive && restEncValid) {
    // сдвиг относительно положения покоя после последнего хода (не относительно цели:
    // остаточный промах после done — не рассинхрон)
    float worst = 0.0; uint8_t m = 0;
    for (int i = 0; i < 3; i++) {
      float d = fabs((float)(lastEnc[i] - restEnc[i])) / ENC_TICKS_PER_PULSE;
      if (d > worst) { worst = d; m = i + 1; }
    }
    if (worst > desyncPulses) {
      positionSynced = false;
      queueClear();
      Serial.print(F("{\"event\":\"desync\",\"motor\":")); Serial.print(m);
      Serial.print(F(",\"err_pulses\":")); Serial.print(worst, 1);
      Serial.print(F(",\"msg\":\"валы сдвинулись в покое (рукой или перезагрузка драйверов) — нужен setpos\""));
      printEncFields();
      Serial.println(F("}"));
    }
  }
  bool changed = !encEmittedValid;
  for (int i = 0; i < 3 && !changed; i++)
    if (labs(lastEnc[i] - encEmitted[i]) > ENC_EMIT_TICKS) changed = true;
  if (!changed) return;
  markEncEmitted();
  Serial.print(F("{\"event\":\"enc\""));
  printEncFields();
  Serial.print(F(",\"held\":")); Serial.print(motorsHeld ? F("true") : F("false"));
  Serial.println(F("}"));
}

// Фаза успокоения: читаем энкодеры, пока они не замрут (или не выйдет время)
void serviceSettle() {
  if (!settling) return;
  uint32_t now = millis();
  if (qCount > 0) {
    // Пришла следующая команда — не держим её ради проверки: done без энкодеров
    settling = false;
    lastEncValid = false;
    finishMotion();
    return;
  }
  if ((int32_t)(now - settleNextMs) < 0) return;
  settleNextMs = now + SETTLE_POLL_MS;

  readEncoders();
  long maxDelta = 0;
  for (int i = 0; i < 3; i++) {
    long d = labs(lastEnc[i] - settlePrevEnc[i]);
    if (d > maxDelta) maxDelta = d;
    settlePrevEnc[i] = lastEnc[i];
  }
  if (lastEncValid && maxDelta <= SETTLE_STABLE_TICKS) settleStableCount++;
  else settleStableCount = 0;
  bool stable = settleStableCount >= SETTLE_STABLE_POLLS;
  bool timeout = (now - settleStartMs) >= SETTLE_MAX_MS;
  if (!(stable || timeout)) return;

  settling = false;
  lastSettleMs = now - settleStartMs;
  if (guardEnabled && lastEncValid) {
    // промах по энкодеру больше порога сторожа = упёрлись медленно; подгонять нельзя — отвод
    float limitPulses = guardShaftDeg * MOTOR_STEPS_PER_DEG;
    for (int i = 0; i < 3; i++) {
      if (fabs(lastErrPulses[i]) > limitPulses) {
        triggerStall(i + 1, fabs(lastErrPulses[i]) / MOTOR_STEPS_PER_DEG, "settle");
        return;
      }
    }
  }
  if (autoFix && lastEncValid && fixPass < FIX_MAX_PASSES && startFixPass()) return;
  finishMotion();
}

void serviceMotion() {
  if (!isMoving) return;

  uint32_t now = millis();

  // Опрос состояния моторов по кругу: незапрошенные ответы «доехал» от трёх
  // драйверов приходят одновременно и сталкиваются на шине, а опрос идёт
  // по одному и всегда доходит.
  if (now - moveStartMs > POLL_START_MS && (int32_t)(now - nextPollMs) >= 0) {
    guardSlot = (guardSlot + 1) % GUARD_F1_EVERY;
    bool doF1 = !guardEnabled || guardSlot == 0;
    if (doF1 && pendingMotors) {
      for (uint8_t k = 0; k < 3; k++) {
        pollIndex = (pollIndex + 1) % 3;
        if (pendingMotors & (1 << pollIndex)) {
          sendMksSimple(pollIndex + 1, 0xF1);
          break;
        }
      }
    } else if (guardEnabled) {
      // сторож упора: ошибка слежения вала у следующего мотора (каждый мотор раз в 90 мс)
      guardIndex = (guardIndex + 1) % 3;
      sendMksSimple(guardIndex + 1, 0x39);
    }
    nextPollMs = now + (guardEnabled ? GUARD_PERIOD_MS : POLL_PERIOD_MS);
  }
  if (bumpPin >= 0) {
    if (digitalRead(bumpPin) == (bumpActiveLow ? LOW : HIGH)) {
      if (++bumpCount >= 3) { bumpCount = 0; triggerStall(0, 0.0, "bump"); return; }   // 3 чтения подряд ≈ 3 цикла loop
    } else {
      bumpCount = 0;
    }
  }

  bool finished = false;
  if (pendingMotors == 0) {
    finished = true;
  } else if ((int32_t)(now - moveDeadlineMs) >= 0) {
    // Драйверы не подтвердили ни ответом, ни опросом. Раньше ход закрывался как
    // выполненный (fb:"timer") и очередь шла дальше вслепую — при потере связи
    // с драйверами цикл захвата «отрабатывал» на месте. Теперь это отказ:
    // стоп всем, очередь долой, позиция недостоверна — нужен setpos.
    int16_t id = activeId;
    for (uint8_t a = 1; a <= 3; a++) { sendMksEStop(a); delay(BUS_GAP_MS); }
    queueClear();
    isMoving = false;
    settling = false;
    fixing = false;
    fixPass = 0;
    pendingMotors = 0;
    positionSynced = false;
    activeId = -1;
    activeLast = false;
    setVacuum(false);
    Serial.print(F("{\"error\":\"MOVE_TIMEOUT\",\"synced\":false,\"moving\":false,\"q\":0"));
    if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
    Serial.println(F(",\"msg\":\"драйверы не подтвердили ход — стоп, очередь очищена, нужен setpos\"}"));
    return;
  }
  if (!finished) return;

  if (!fixing) curPos = tarPos;
  isMoving = false;

  if (verifyAfterMove && qCount == 0) {
    // не отдаём done, пока валы не замрут: см. serviceSettle().
    // Если в очереди уже ждёт следующий шаг — не задерживаем серию.
    readEncoders();
    for (int i = 0; i < 3; i++) settlePrevEnc[i] = lastEnc[i];
    settling = true;
    settleStableCount = 0;
    settleStartMs = now;
    settleNextMs = now + SETTLE_POLL_MS;
    return;
  }
  lastEncValid = false;          // энкодеры не читали — done без их полей
  finishMotion();
}

// =======================================================
// ВЫВОД
// =======================================================
void emitError(const char* code, int16_t id) {
  Serial.print(F("{\"error\":\""));
  Serial.print(code);
  Serial.print(F("\""));
  if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
  Serial.println(F("}"));
}

void emitDone(int16_t id) {
  Serial.print(F("{\"event\":\"done\""));
  if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
  Serial.print(F(",\"x\":")); Serial.print(curPos.x, 1);
  Serial.print(F(",\"y\":")); Serial.print(curPos.y, 1);
  Serial.print(F(",\"z\":")); Serial.print(curPos.z, 1);
  Serial.print(F(",\"q\":")); Serial.print(qCount);
  Serial.print(F(",\"fb\":\""));
  Serial.print(lastFbSource);
  Serial.print(F("\""));
  if (verifyAfterMove && lastEncValid) {
    printEncFields();
    Serial.print(F(",\"settle_ms\":")); Serial.print(lastSettleMs);
  }
  if (fixPass) { Serial.print(F(",\"fix\":")); Serial.print(fixPass); }
  if (guardEnabled) { Serial.print(F(",\"shaft_max_deg\":")); Serial.print(shaftMaxDeg, 2); }
  Serial.println(F("}"));
  shaftMaxDeg = 0.0;
}

void emitStep(int16_t id) {
  Serial.print(F("{\"event\":\"step\""));
  if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
  Serial.print(F(",\"q\":")); Serial.print(qCount);
  Serial.println(F("}"));
}

void printStatus() {
  Serial.print(F("{\"status\":\"ok\",\"synced\":"));
  Serial.print(positionSynced ? F("true") : F("false"));
  Serial.print(F(",\"moving\":"));
  Serial.print(isMoving ? F("true") : F("false"));
  Serial.print(F(",\"x\":")); Serial.print(curPos.x, 2);
  Serial.print(F(",\"y\":")); Serial.print(curPos.y, 2);
  Serial.print(F(",\"z\":")); Serial.print(curPos.z, 2);
  Serial.print(F(",\"q\":")); Serial.print(qCount);
  Serial.print(F(",\"vac\":"));
  Serial.print(vacuumOn ? F("true") : F("false"));
  Serial.print(F(",\"driver_fb\":"));
  Serial.print(driverFeedbackSeen ? F("true") : F("false"));
  Serial.println(F("}"));
}

void printInfo() {
  Serial.print(F("{\"status\":\"info\",\"fw\":\"" FW_VERSION "\",\"bus\":\"rs485\""));
  Serial.print(F(",\"xlim\":"));  Serial.print(X_LIMIT_MM, 1);
  Serial.print(F(",\"ylim\":"));  Serial.print(Y_LIMIT_MM, 1);
  Serial.print(F(",\"zmin\":"));  Serial.print(Z_MIN_MM, 1);
  Serial.print(F(",\"zmax\":"));  Serial.print(Z_MAX_MM, 1);
  Serial.print(F(",\"zhome\":")); Serial.print(Z_HOME_MM, 1);
  Serial.print(F(",\"amin\":"));  Serial.print(RAW_ANGLE_MIN, 1);
  Serial.print(F(",\"amax\":"));  Serial.print(RAW_ANGLE_MAX, 1);
  Serial.print(F(",\"speed\":")); Serial.print(currentMaxSpeedRpm);
  Serial.print(F(",\"feed\":")); Serial.print(feedMmS, 1);
  Serial.print(F(",\"ramp\":")); Serial.print(rampMs);
  Serial.print(F(",\"autofix\":")); Serial.print(autoFix ? F("true") : F("false"));
  Serial.print(F(",\"held\":")); Serial.print(motorsHeld ? F("true") : F("false"));
  Serial.print(F(",\"queue\":")); Serial.print(QUEUE_SIZE);
  Serial.print(F(",\"saved\":")); Serial.print(configFromNvs ? F("true") : F("false"));
  Serial.print(F(",\"gear\":")); Serial.print(gearRatio, 2);
  Serial.print(F(",\"steps_per_deg\":")); Serial.print(stepsPerDegree(), 2);
  Serial.print(F(",\"dir\":[")); Serial.print(MOTOR_DIR_SIGN[0]); Serial.print(F(","));
  Serial.print(MOTOR_DIR_SIGN[1]); Serial.print(F(",")); Serial.print(MOTOR_DIR_SIGN[2]); Serial.print(F("]"));
  Serial.print(F(",\"ma\":")); Serial.print(driverCurrentMa);
  Serial.print(F(",\"hold\":")); Serial.print(driverHoldLevel * 10);
  Serial.print(F(",\"drvmode\":")); Serial.print(driverMode);
  Serial.print(F(",\"verify\":")); Serial.print(verifyAfterMove ? F("true") : F("false"));
  Serial.print(F(",\"errlimit\":")); Serial.print(posErrWarnPulses, 1);
  Serial.print(F(",\"guard\":")); Serial.print(guardEnabled ? guardShaftDeg : 0.0, 1);
  Serial.print(F(",\"retract\":")); Serial.print(retractDeg, 1);
  Serial.print(F(",\"desync\":")); Serial.print(desyncPulses, 0);
  Serial.print(F(",\"bump\":")); Serial.print(bumpPin);
  Serial.print(F(",\"stalls\":")); Serial.print(stallCount);
  Serial.print(F(",\"driver_fb\":"));
  Serial.print(driverFeedbackSeen ? F("true") : F("false"));
  Serial.println(F(",\"zdir\":\"bigger_is_lower\"}"));
}

// =======================================================
// DELTA IK — классическая формула (Trossen), исправлена в 3.3
// =======================================================
/*
 * В плоскости плеча: ось мотора в (0, y1), y1 = −BASE_RADIUS; шарнир платформы
 * в (x0, y0 − EFFECTOR_RADIUS, z). Локоть — на окружности радиуса UPPER_ARM
 * вокруг оси мотора и на расстоянии LOWER_ARM от шарнира платформы.
 * Угол: 0 = плечо горизонтально, больше = ниже.
 */
float delta_calcAngle(float x, float y, float ikZ, float angle_deg) {
  float phi = radians(angle_deg);
  float x0 = x * cos(phi) + y * sin(phi);
  float y0 = y * cos(phi) - x * sin(phi) - EFFECTOR_RADIUS;
  float y1 = -BASE_RADIUS;

  if (fabs(ikZ) < 0.001) return NAN;

  float a = (x0*x0 + y0*y0 + ikZ*ikZ + UPPER_ARM*UPPER_ARM - LOWER_ARM*LOWER_ARM - y1*y1) / (2.0 * ikZ);
  float b = (y1 - y0) / ikZ;
  float d = -(a + b*y1) * (a + b*y1) + UPPER_ARM*UPPER_ARM * (b*b + 1.0);

  if (d < 0.0) return NAN;

  float yj = (y1 - a*b - sqrt(d)) / (b*b + 1.0);   // внешнее решение локтя
  float zj = a + b * yj;
  float deg = atan2(-zj, (y1 - yj)) * 180.0 / PI;
  if (yj > y1) deg += 180.0;                          // локоть ушёл за ось — плечо «через верх»
  return deg;
}

bool calculateAngles(float x, float y, float userZ, float angles[3], bool printErrors) {
  if (fabs(x) > X_LIMIT_MM || fabs(y) > Y_LIMIT_MM) {
    if (printErrors) Serial.println(F("{\"error\":\"XY_OUT_OF_RANGE\"}"));
    return false;
  }
  if (userZ < zLo() || userZ > zHi()) {
    if (printErrors) Serial.println(F("{\"error\":\"Z_OUT_OF_RANGE\"}"));
    return false;
  }

  float ikZ = IK_Z_SIGN * userZ;
  for (int i = 0; i < 3; i++) {
    angles[i] = delta_calcAngle(x, y, ikZ, MOTOR_ANGLES[i]);
    if (isnan(angles[i])) {
      if (printErrors) Serial.println(F("{\"error\":\"MATH_FAIL\"}"));
      return false;
    }
    if (angles[i] < RAW_ANGLE_MIN || angles[i] > RAW_ANGLE_MAX) {
      if (printErrors) Serial.println(F("{\"error\":\"ANGLE_OUT_OF_RANGE\"}"));
      return false;
    }
  }
  return true;
}

long angleToSteps(uint8_t motorIndex, float rawAngleDeg) {
  float correctedAngle = rawAngleDeg + MOTOR_ZERO_OFFSET_DEG[motorIndex];
  float steps = correctedAngle * stepsPerDegree() * MOTOR_DIR_SIGN[motorIndex];
  return (long)(steps >= 0.0 ? steps + 0.5 : steps - 0.5);
}

// Импульсы в системе отсчёта драйвера: его ноль = поза, заданная setpos
long targetPulses(uint8_t motorIndex, float rawAngleDeg) {
  return angleToSteps(motorIndex, rawAngleDeg) - zeroOffsetPulses[motorIndex];
}

// =======================================================
// ДВИЖЕНИЕ
// =======================================================
uint32_t estimateMoveMs(long d1, long d2, long d3) {
  long maxDelta = max(labs(d1), max(labs(d2), labs(d3)));
  // импульсов в секунду = об/мин * импульсов_на_оборот / 60
  float pps = (float)currentMaxSpeedRpm * PULSES_PER_REV / 60.0;
  if (pps < 1.0) pps = 1.0;
  uint32_t ms = (uint32_t)((maxDelta / pps) * 1000.0) + MOVE_TIME_MARGIN_MS;
  if (ms < MOVE_TIME_MIN_MS) ms = MOVE_TIME_MIN_MS;
  return ms > MOVE_TIME_MAX_MS ? MOVE_TIME_MAX_MS : ms;
}

/*
 * План синхронного хода. Время хода — из пути и feed (мм/с), но не быстрее
 * потолка по валу. Мотору с самым длинным ходом — rpmMain, остальным —
 * пропорционально их доле, разгон подобран так, чтобы время разгона совпало:
 * у MKS шаг скорости на 1 об/мин занимает (256 − acc) × 50 мкс, значит
 * (256 − acc) должно быть обратно пропорционально об/мин.
 * Возвращает ожидаемое время хода, мс.
 */
// acc для MKS из времени разгона: шаг на 1 об/мин занимает (256 − acc) × 50 мкс
uint8_t accForRamp(uint16_t rpm, uint16_t ramp) {
  if (ramp == 0) return 250;                       // без разгона — как раньше
  float k = (float)ramp * 20.0 / (float)(rpm < 1 ? 1 : rpm);   // (256 − acc) = ramp·1000 / (rpm·50)
  if (k < 1.0) k = 1.0;
  if (k > 255.0) k = 255.0;
  int a = 256 - (int)(k + 0.5);
  return (uint8_t)(a < 1 ? 1 : a);
}

uint32_t planSyncMove(const long delta[3], float pathMm, uint16_t rpm[3], uint8_t acc[3]) {
  long maxDelta = 0;
  for (int i = 0; i < 3; i++) if (labs(delta[i]) > maxDelta) maxDelta = labs(delta[i]);

  float ppsCap = (float)currentMaxSpeedRpm * PULSES_PER_REV / 60.0;
  float t = (feedMmS > 0.1 && pathMm > 0.0) ? pathMm / feedMmS : 0.0;      // с
  if (ppsCap > 1.0 && maxDelta / ppsCap > t) t = maxDelta / ppsCap;        // упёрлись в потолок вала
  float need = t > 0.0 ? (float)maxDelta / t * 60.0 / PULSES_PER_REV : 0.0;
  if (need < RPM_FLOOR) need = RPM_FLOOR;
  if (need > currentMaxSpeedRpm) need = currentMaxSpeedRpm;

  // Об/мин у MKS целые. Среди целых не медленнее нужного (и не быстрее чем
  // на треть) берём то, при котором доли остальных моторов округляются точнее:
  // так все трое финишируют одновременно, а не по очереди.
  uint16_t lo = (uint16_t)ceilf(need); if (lo < 1) lo = 1;
  uint16_t hi = (uint16_t)ceilf(need * 1.3) + 1; if (hi > currentMaxSpeedRpm) hi = currentMaxSpeedRpm;
  uint16_t rpmM = lo; float bestErr = 1e9;
  for (uint16_t cand = lo; cand <= hi; cand++) {
    float worst = 0.0;
    for (int i = 0; i < 3; i++) {
      long d = labs(delta[i]);
      if (d == 0 || d == maxDelta) continue;
      float r = (float)cand * (float)d / (float)maxDelta;
      if (r < 0.5) continue;                       // крошечный ход — его финиш не важен
      float ri = r < 1.0 ? 1.0 : floorf(r + 0.5);
      float e = fabsf(ri - r) / r;
      if (e > worst) worst = e;
    }
    if (worst + 1e-6 < bestErr) { bestErr = worst; rpmM = cand; }
  }

  // Плавность: у MKS обороты целые, и мотор, которому досталось 1 об/мин при
  // доле 0.6…1.5, финиширует с ошибкой до 50 % по времени — платформа заметно
  // «доворачивает» в конце. Значимым моторам (доля ≥ 15 % хода) даём не меньше
  // 2 об/мин, поднимая при необходимости ведущий.
  for (int i = 0; i < 3; i++) {
    long d = labs(delta[i]);
    if (d == 0 || maxDelta == 0) continue;
    float share = (float)d / (float)maxDelta;
    if (share >= 0.15) {
      uint16_t needM = (uint16_t)ceilf(2.0 / share);
      if (needM > rpmM && needM <= hi) rpmM = needM;       // не быстрее окна планировщика (feed × 1.3)
    }
  }
  for (int i = 0; i < 3; i++) {
    if (delta[i] == 0 || maxDelta == 0) { rpm[i] = rpmM; acc[i] = accForRamp(rpmM, rampMs); continue; }
    float r = (float)rpmM * (float)labs(delta[i]) / (float)maxDelta;
    rpm[i] = r < 1.0 ? 1 : (uint16_t)(r + 0.5);
    acc[i] = accForRamp(rpm[i], rampMs);
  }

  float pps = (float)rpmM * PULSES_PER_REV / 60.0;
  return (uint32_t)((float)maxDelta / pps * 1000.0) + rampMs;   // ход + разгон/торможение
}

bool startCartesianMove(float x, float y, float z, int16_t id) {
  float angles[3];
  if (!calculateAngles(x, y, z, angles, false)) {
    emitError("UNREACHABLE", id);
    return false;
  }

  long target[3], delta[3];
  for (int i = 0; i < 3; i++) {
    target[i] = targetPulses(i, angles[i]);
    delta[i] = target[i] - currentMotorPulses[i];
  }
  float dx = x - curPos.x, dy = y - curPos.y, dz = z - curPos.z;
  float path = sqrtf(dx * dx + dy * dy + dz * dz);

  uint16_t rpm[3]; uint8_t acc[3];
  uint32_t eta = planSyncMove(delta, path, rpm, acc);
  uint32_t deadline = eta + MOVE_TIME_MARGIN_MS;
  if (deadline < MOVE_TIME_MIN_MS) deadline = MOVE_TIME_MIN_MS;
  if (deadline > MOVE_TIME_MAX_MS) deadline = MOVE_TIME_MAX_MS;

  for (int i = 0; i < 3; i++) {
    moveDirSign[i] = (delta[i] > 0) - (delta[i] < 0);
    currentMotorPulses[i] = target[i]; fixOffset[i] = 0;
  }
  fixPass = 0;
  fixing = false;

  pendingMotors = 0b111;
  moveStartMs = millis();
  moveDeadlineMs = moveStartMs + deadline;
  nextPollMs = moveStartMs + POLL_START_MS;
  lastFbSource = "driver";
  shaftMaxDeg = 0.0;
  for (int i = 0; i < 4; i++) guardHits[i] = 0;

  // паузы — чтобы ответ «поехал» одного драйвера не столкнулся с кадром другому
  sendMksAbsMove(1, currentMotorPulses[0], rpm[0], acc[0]); delay(BUS_GAP_MS);
  sendMksAbsMove(2, currentMotorPulses[1], rpm[1], acc[1]); delay(BUS_GAP_MS);
  sendMksAbsMove(3, currentMotorPulses[2], rpm[2], acc[2]);

  tarPos.x = x; tarPos.y = y; tarPos.z = z;
  isMoving = true;

  Serial.print(F("{\"status\":\"moving\""));
  if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
  Serial.print(F(",\"x\":")); Serial.print(x, 1);
  Serial.print(F(",\"y\":")); Serial.print(y, 1);
  Serial.print(F(",\"z\":")); Serial.print(z, 1);
  Serial.print(F(",\"eta\":")); Serial.print(eta);
  Serial.print(F(",\"rpm\":[")); Serial.print(rpm[0]); Serial.print(F(","));
  Serial.print(rpm[1]); Serial.print(F(",")); Serial.print(rpm[2]); Serial.print(F("]"));
  Serial.println(F("}"));
  return true;
}

void rawMoveMixed(long s1, long s2, long s3) {
  currentMotorPulses[0] += (s1 * MOTOR_DIR_SIGN[0]);
  currentMotorPulses[1] += (s2 * MOTOR_DIR_SIGN[1]);
  currentMotorPulses[2] += (s3 * MOTOR_DIR_SIGN[2]);

  pendingMotors = 0b111;
  moveStartMs = millis();
  for (int gi = 0; gi < 4; gi++) guardHits[gi] = 0;
  moveDeadlineMs = moveStartMs + estimateMoveMs(s1, s2, s3);
  nextPollMs = moveStartMs + POLL_START_MS;
  lastFbSource = "driver";

  sendMksAbsMove(1, currentMotorPulses[0], currentMaxSpeedRpm, currentAccel); delay(BUS_GAP_MS);
  sendMksAbsMove(2, currentMotorPulses[1], currentMaxSpeedRpm, currentAccel); delay(BUS_GAP_MS);
  sendMksAbsMove(3, currentMotorPulses[2], currentMaxSpeedRpm, currentAccel);

  tarPos = curPos;                 // raw не меняет декартову позу
  isMoving = true;
  positionSynced = false;
  activeId = -1;
  activeLast = true;               // raw — самостоятельная команда, отдаём done
}

/*
 * Относительный прогон через 0xFD — эталон для диагностики направления:
 * не зависит от абсолютного нуля и смещений.
 */
void rawMoveRelative(long s1, long s2, long s3) {
  pendingMotors = 0;
  if (s1) pendingMotors |= 1;
  if (s2) pendingMotors |= 2;
  if (s3) pendingMotors |= 4;
  moveStartMs = millis();
  for (int gi = 0; gi < 4; gi++) guardHits[gi] = 0;
  moveDeadlineMs = moveStartMs + estimateMoveMs(s1, s2, s3);
  nextPollMs = moveStartMs + POLL_START_MS;
  lastFbSource = "driver";

  if (s1) { sendMksRelMove(1, s1 * MOTOR_DIR_SIGN[0], currentMaxSpeedRpm, currentAccel); delay(BUS_GAP_MS); }
  if (s2) { sendMksRelMove(2, s2 * MOTOR_DIR_SIGN[1], currentMaxSpeedRpm, currentAccel); delay(BUS_GAP_MS); }
  if (s3) { sendMksRelMove(3, s3 * MOTOR_DIR_SIGN[2], currentMaxSpeedRpm, currentAccel); }

  currentMotorPulses[0] += s1 * MOTOR_DIR_SIGN[0];
  currentMotorPulses[1] += s2 * MOTOR_DIR_SIGN[1];
  currentMotorPulses[2] += s3 * MOTOR_DIR_SIGN[2];

  tarPos = curPos;
  isMoving = pendingMotors != 0;
  positionSynced = false;
  activeId = -1;
  activeLast = true;
}

// Ошибка слежения вала пришла (0x39): считаем, не упёрлись ли
void guardCheck(uint8_t addr) {
  float errDeg = fabs((float)drvShaftErr[addr]) * 360.0 / 51200.0;
  if (errDeg > shaftMaxDeg) shaftMaxDeg = errDeg;
  if (!isMoving || !guardEnabled || stallActive) { guardHits[addr] = 0; return; }
  if (errDeg > guardShaftDeg) {
    if (++guardHits[addr] >= guardNeed) triggerStall(addr, errDeg, "shaft");
  } else {
    guardHits[addr] = 0;
  }
}

/*
 * УПОР. Стоп всем трём, снять защиту драйверов (если успела сработать),
 * отвести плечи вверх на retractDeg, синхронизацию сбросить: где платформа
 * теперь — плата не знает, дальше только setpos.
 */
void triggerStall(uint8_t addr, float errDeg, const char* why) {
  if (stallActive) return;
  stallCount++;
  for (uint8_t a = 1; a <= 3; a++) { sendMksEStop(a); delay(BUS_GAP_MS); }
  int16_t id = activeId;
  queueClear();
  isMoving = false;
  settling = false;
  fixing = false;
  fixPass = 0;
  pendingMotors = 0;
  positionSynced = false;
  activeId = -1;
  activeLast = false;
  for (int i = 0; i < 4; i++) guardHits[i] = 0;
  setVacuum(false);

  Serial.print(F("{\"event\":\"stall\",\"why\":\"")); Serial.print(why);
  Serial.print(F("\",\"motor\":")); Serial.print(addr);
  Serial.print(F(",\"shaft_err_deg\":")); Serial.print(errDeg, 2);
  if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
  Serial.print(F(",\"retract_deg\":")); Serial.print(retractDeg, 1);
  Serial.println(F(",\"msg\":\"упор: стоп, плечи вверх, нужен setpos\"}"));

  delay(150);                                         // дать драйверам встать после 0xF7
  // Внутренняя цель драйвера убежала вперёд на величину ошибки; относительный ход
  // от неё был бы «ещё туда же». Поэтому читаем ФАКТ по энкодеру (пока моторы стоят)
  // и командуем абсолютно: факт минус отвод, в кадре драйвера (тики/5.12 = импульсы).
  bool encOk = readEncoders();
  for (uint8_t a = 1; a <= 3; a++) { sendMksSimple(a, 0x3D); delay(BUS_GAP_MS); }   // снять защиту, если сработала
  delay(40);
  if (!encOk) {
    // без факта отводить нельзя: неизвестно, куда. Стоим, отчёт — сразу.
    Serial.println(F("{\"event\":\"stall_done\",\"retracted\":false,\"msg\":\"энкодеры не прочитались — отвода нет, стоим\",\"synced\":false}"));
    encEmittedValid = false;
    shaftMaxDeg = 0.0;
    return;
  }
  long p = lroundf(retractDeg * stepsPerDegree());
  if (p < 1) p = 1;
  for (uint8_t i = 0; i < 3; i++) {
    long actual = lroundf((float)lastEnc[i] / ENC_TICKS_PER_PULSE);
    // назад по пройденному пути этого мотора; если он в этом ходе стоял — вверх (от пола)
    long back = moveDirSign[i] ? -moveDirSign[i] * p : -p * MOTOR_DIR_SIGN[i];
    long target = actual + back;
    currentMotorPulses[i] = target;                        // дальше raw-ходы считаются от факта, не от старой цели
    fixOffset[i] = 0;
    sendMksAbsMove(i + 1, target, RETRACT_RPM, accForRamp(RETRACT_RPM, RETRACT_RAMP_MS));
    delay(BUS_GAP_MS);
  }
  float pps = (float)RETRACT_RPM * PULSES_PER_REV / 60.0;
  stallRetractUntilMs = millis() + (uint32_t)((float)p / pps * 1000.0) + RETRACT_RAMP_MS * 2 + 500;
  stallActive = true;
  shaftMaxDeg = 0.0;
}

// Отвод закончился — читаем энкодеры и отчитываемся
void serviceStall() {
  if (!stallActive) return;
  if ((int32_t)(millis() - stallRetractUntilMs) < 0) return;
  stallActive = false;
  readEncoders();
  if (lastEncValid) {
    for (int i = 0; i < 3; i++) { currentMotorPulses[i] = lroundf((float)lastEnc[i] / ENC_TICKS_PER_PULSE); restEnc[i] = lastEnc[i]; }
    restEncValid = true;
  }
  Serial.print(F("{\"event\":\"stall_done\",\"count\":")); Serial.print(stallCount);
  printEncFields();
  Serial.println(F(",\"synced\":false}"));
  encEmittedValid = false;
}

void hardStop() {
  stallActive = false;
  sendMksEStop(1);
  sendMksEStop(2);
  sendMksEStop(3);
  queueClear();
  isMoving = false;
  settling = false;
  fixing = false;
  fixPass = 0;
  pendingMotors = 0;
  positionSynced = false;
  activeId = -1;
  activeLast = false;
  setVacuum(false);
  Serial.println(F("{\"status\":\"stopped\"}"));
}

// =======================================================
// ЗАХВАТ
// =======================================================
void setGripper(int angle) {
  angle = constrain(angle, 0, 180);
  // 0° = 500 мкс, 180° = 2500 мкс при периоде 20000 мкс
  uint32_t pulse_us = 500 + (uint32_t)((2000.0 * angle) / 180.0);
  uint32_t duty = (uint32_t)((pulse_us / 20000.0) * 65535.0);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(GRIPPER_PIN, duty);
#else
  ledcWrite(GRIP_LEDC_CHANNEL, duty);
#endif
}

void setVacuum(bool on) {
  vacuumOn = on;
#if VACUUM_ACTIVE_HIGH
  digitalWrite(VACUUM_PIN, on ? HIGH : LOW);
#else
  digitalWrite(VACUUM_PIN, on ? LOW : HIGH);
#endif
}

// =======================================================
// ОЧЕРЕДЬ
// =======================================================
uint8_t queueFree() { return QUEUE_SIZE - qCount; }

void queueClear() {
  // Выброшенные шаги с id: хост ждёт по ним done — отдаём ошибку, чтобы не висел
  int16_t lastId = -1;
  for (uint8_t k = 0; k < qCount; k++) {
    const Step& st = cmdQueue[(qHead + k) % QUEUE_SIZE];
    if (st.id >= 0 && st.id != lastId) { emitError("QUEUE_CLEARED", st.id); lastId = st.id; }
  }
  if (waiting && activeId >= 0 && activeId != lastId) emitError("QUEUE_CLEARED", activeId);
  qHead = 0;
  qCount = 0;
  waiting = false;
}

bool queuePush(uint8_t kind, float x, float y, float z, float param, int16_t id, bool last) {
  if (qCount >= QUEUE_SIZE) return false;
  uint8_t idx = (qHead + qCount) % QUEUE_SIZE;
  cmdQueue[idx] = {kind, x, y, z, param, id, last};
  if (kind == STEP_MOVE) queueTail = {x, y, z};
  qCount++;
  return true;
}

/*
 * База для относительных команд (nudge, move relative): хвост очереди, иначе
 * цель текущего хода, иначе поза. Раньше при непустой очереди базой была цель
 * текущего хода — три быстрых nudge давали два шага.
 */
Point3D relBase() {
  if (qCount > 0) return queueTail;
  if (isMoving || settling) return tarPos;
  return curPos;
}

bool enqueueMove(float x, float y, float z, int16_t id, bool last) {
  if (!positionSynced) { emitError("NEED_SETPOS", id); return false; }

  float angles[3];
  if (!calculateAngles(x, y, z, angles, false)) {
    if (fabs(x) > X_LIMIT_MM || fabs(y) > Y_LIMIT_MM) emitError("XY_OUT_OF_RANGE", id);
    else if (z < zLo() || z > zHi())                  emitError("Z_OUT_OF_RANGE", id);
    else                                              emitError("UNREACHABLE", id);
    return false;
  }
  if (!queuePush(STEP_MOVE, x, y, z, 0.0, id, last)) {
    emitError("QUEUE_FULL", id);
    return false;
  }
  Serial.print(F("{\"status\":\"queued\""));
  if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
  Serial.print(F(",\"q\":")); Serial.print(qCount);
  Serial.println(F("}"));
  return true;
}

void serviceQueue() {
  if (isMoving || settling) return;

  if (waiting) {
    if ((int32_t)(millis() - waitUntil) < 0) return;
    waiting = false;
    if (activeLast) emitDone(activeId);
    else            emitStep(activeId);
    activeId = -1;
    activeLast = false;
  }

  if (qCount == 0) return;

  Step s = cmdQueue[qHead];
  qHead = (qHead + 1) % QUEUE_SIZE;
  qCount--;

  activeId = s.id;
  activeLast = s.last;

  switch (s.kind) {
    case STEP_MOVE:
      if (!startCartesianMove(s.x, s.y, s.z, s.id)) {
        if (activeLast) emitDone(activeId);
        activeId = -1;
        activeLast = false;
      }
      break;
    case STEP_GRIP:
      setGripper((int)s.param);
      waiting = true;
      waitUntil = millis() + GRIP_DWELL_MS;
      break;
    case STEP_VACUUM:
      setVacuum(s.param > 0.5);
      waiting = true;
      waitUntil = millis() + VACUUM_DWELL_MS;
      break;
    case STEP_WAIT:
      waiting = true;
      waitUntil = millis() + (uint32_t)s.param;
      break;
    case STEP_RAW:                       // прогон моторов (test): x,y,z = импульсы по моторам
      rawMoveMixed((long)s.x, (long)s.y, (long)s.z);
      activeId = s.id;
      activeLast = s.last;
      break;
  }
}

// =======================================================
// SERIAL
// =======================================================
void resetSerialBuffer() {
  serialLen = 0;
  serialBuffer[0] = '\0';
  jsonDepth = 0;
}

void flushJsonBuffer() {
  serialBuffer[serialLen] = '\0';
  if (serialLen > 0) processJsonCommand(serialBuffer);
  resetSerialBuffer();
}

void readSerialCommands() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (jsonDepth > 0 && serialLen > 0) flushJsonBuffer();
      continue;
    }
    if (jsonDepth == 0) {
      if (c == ' ' || c == '\t') continue;
      if (c == '{') {
        resetSerialBuffer();
        jsonDepth = 1;
        serialBuffer[serialLen++] = c;
        serialBuffer[serialLen] = '\0';
        continue;
      }
      processSimpleCommand(c);
      continue;
    }
    if (serialLen >= SERIAL_BUFFER_LIMIT) {
      resetSerialBuffer();
      Serial.println(F("{\"error\":\"SERIAL_BUFFER_OVERFLOW\"}"));
      continue;
    }
    serialBuffer[serialLen++] = c;
    serialBuffer[serialLen] = '\0';
    if (c == '{') jsonDepth++;
    if (c == '}') {
      jsonDepth--;
      if (jsonDepth <= 0) flushJsonBuffer();
    }
  }
}

void processSimpleCommand(char cmd) {
  if (cmd == 's') { hardStop(); return; }
  if (cmd == 'p') { printStatus(); return; }
  if (cmd == 'i') { printInfo(); return; }

  if (positionSynced) {
    if (cmd == 'u') { enqueueMove(curPos.x, curPos.y, curPos.z - CART_Z_STEP_MM, -1, true); return; }
    if (cmd == 'd') { enqueueMove(curPos.x, curPos.y, curPos.z + CART_Z_STEP_MM, -1, true); return; }
    if (cmd == 'l') { enqueueMove(curPos.x - CART_XY_STEP_MM, curPos.y, curPos.z, -1, true); return; }
    if (cmd == 'r') { enqueueMove(curPos.x + CART_XY_STEP_MM, curPos.y, curPos.z, -1, true); return; }
  } else {
    if (cmd == 'u') { rawMoveMixed(RAW_Z_STEPS, RAW_Z_STEPS, RAW_Z_STEPS); Serial.println(F("{\"status\":\"raw_moving\",\"synced\":false}")); return; }
    if (cmd == 'd') { rawMoveMixed(-RAW_Z_STEPS, -RAW_Z_STEPS, -RAW_Z_STEPS); Serial.println(F("{\"status\":\"raw_moving\",\"synced\":false}")); return; }
    if (cmd == 'l') { rawMoveMixed(RAW_XY_MAIN, -RAW_XY_SIDE, -RAW_XY_SIDE); Serial.println(F("{\"status\":\"raw_moving\",\"synced\":false}")); return; }
    if (cmd == 'r') { rawMoveMixed(-RAW_XY_MAIN, -RAW_XY_SIDE, RAW_XY_SIDE); Serial.println(F("{\"status\":\"raw_moving\",\"synced\":false}")); return; }
  }
  Serial.println(F("{\"error\":\"UNKNOWN_SIMPLE_COMMAND\"}"));
}

// =======================================================
// JSON-КОМАНДЫ
// =======================================================
void processJsonCommand(const char* json) {
  StaticJsonDocument<512> doc;
  if (deserializeJson(doc, json)) {
    Serial.println(F("{\"error\":\"JSON_PARSE_FAIL\"}"));
    return;
  }

  const char* type = doc["type"] | "";
  if (type[0] == '\0') type = doc["cmd"] | "";
  int16_t id = doc["id"] | -1;

  if (!strcmp(type, "info") || !strcmp(type, "help") || !strcmp(type, "menu")) { printInfo(); return; }
  if (!strcmp(type, "status")) { printStatus(); return; }

  // ---- рабочая область ----
  if (!strcmp(type, "limits")) {
    if (doc["reset"] | false) {
      resetConfig();
      positionSynced = false;
      queueClear();
      printLimits(F("limits_reset"));
      return;
    }
    float xl = doc["xlim"]  | X_LIMIT_MM;
    float yl = doc["ylim"]  | Y_LIMIT_MM;
    float zn = doc["zmin"]  | Z_MIN_MM;
    float zx = doc["zmax"]  | Z_MAX_MM;
    float zh = doc["zhome"] | Z_HOME_MM;
    float an = doc["amin"]  | RAW_ANGLE_MIN;
    float ax = doc["amax"]  | RAW_ANGLE_MAX;

    // Z-границы независимы: каждая 50…2500, порядок любой. Дом вне зоны —
    // прижимается к ближайшей границе, а не роняет всю команду.
    if (xl <= 0 || yl <= 0 || xl > 1500 || yl > 1500 ||
        zn < 50 || zn > 2500 || zx < 50 || zx > 2500 || an >= ax) {
      emitError("BAD_LIMITS", id);
      return;
    }
    {
      float lo = zn < zx ? zn : zx, hi = zn < zx ? zx : zn;
      if (zh < lo) zh = lo;
      if (zh > hi) zh = hi;
    }
    bool changed = (xl != X_LIMIT_MM || yl != Y_LIMIT_MM || zn != Z_MIN_MM ||
                    zx != Z_MAX_MM || an != RAW_ANGLE_MIN || ax != RAW_ANGLE_MAX);
    X_LIMIT_MM = xl; Y_LIMIT_MM = yl; Z_MIN_MM = zn; Z_MAX_MM = zx; Z_HOME_MM = zh;
    RAW_ANGLE_MIN = an; RAW_ANGLE_MAX = ax;

    if (!doc["gear"].isNull()) {
      float g = doc["gear"].as<float>();
      if (g >= 0.1 && g <= 200.0 && g != gearRatio) { gearRatio = g; changed = true; }
    }
    if (!doc["dir"].isNull() && applyDirArray(doc["dir"])) changed = true;
    if (changed) { positionSynced = false; queueClear(); }
    if (doc["save"] | false) saveConfig();
    printLimits(F("limits_ok"));
    return;
  }

  if (!strcmp(type, "save")) { saveConfig(); printLimits(F("config_saved")); return; }

  // ---- контроль позиционирования: где валы на самом деле ----
  if (!strcmp(type, "verify")) {
    if (isMoving) { emitError("BUSY", id); return; }
    readEncoders();
    markEncEmitted();
    printVerify(F("verify"));
    return;
  }

  // ---- ток и режим драйверов ----
  // {"type":"current","ma":3200,"hold":5,"mode":5,"save":true}
  if (!strcmp(type, "current")) {
    driverAck = 0;
    bool any = false;
    if (!doc["ma"].isNull()) {
      int ma = doc["ma"].as<int>();
      if (ma < 0 || ma > 5200) { emitError("BAD_CURRENT", id); return; }
      driverCurrentMa = (uint16_t)ma;
      for (uint8_t a = 1; a <= 3; a++) { sendMksCurrent(a, driverCurrentMa); delay(BUS_GAP_MS + 6); }
      any = true;
    }
    if (!doc["hold"].isNull()) {
      int lvl = doc["hold"].as<int>();           // 1..8 или проценты 10..80
      if (lvl >= 10) lvl /= 10;
      if (lvl < 1 || lvl > 8) { emitError("BAD_HOLD", id); return; }
      driverHoldLevel = (uint8_t)lvl;
      for (uint8_t a = 1; a <= 3; a++) { sendMksHold(a, driverHoldLevel); delay(BUS_GAP_MS + 6); }
      any = true;
    }
    if (!doc["mode"].isNull()) {
      int m = doc["mode"].as<int>();
      if (m < 0 || m > 5) { emitError("BAD_MODE", id); return; }
      driverMode = (int8_t)m;
      for (uint8_t a = 1; a <= 3; a++) { sendMksMode(a, (uint8_t)m); delay(BUS_GAP_MS + 6); }
      any = true;
    }
    if (!any) { emitError("NOTHING_TO_SET", id); return; }
    // собираем подтверждения драйверов
    uint32_t t0 = millis();
    while (millis() - t0 < 120) pollRs485();
    if (doc["save"] | false) saveConfig();
    Serial.print(F("{\"status\":\"current_ok\",\"ma\":")); Serial.print(driverCurrentMa);
    Serial.print(F(",\"hold\":")); Serial.print(driverHoldLevel * 10);
    Serial.print(F(",\"drvmode\":")); Serial.print(driverMode);
    Serial.print(F(",\"ack\":[")); 
    Serial.print((driverAck & 1) ? 1 : 0); Serial.print(F(","));
    Serial.print((driverAck & 2) ? 1 : 0); Serial.print(F(","));
    Serial.print((driverAck & 4) ? 1 : 0); Serial.print(F("]"));
    Serial.print(F(",\"saved\":")); Serial.print(configFromNvs ? F("true") : F("false"));
    Serial.println(F("}"));
    return;
  }

  // ---- диагностика драйверов ----
  if (!strcmp(type, "drv")) { printDriverDiag(); return; }

  // ---- проверка сторожа: виснем нарочно, через WDT_TIMEOUT_S плата должна перезагрузиться ----
  if (!strcmp(type, "wdt_test")) {
    Serial.println(F("{\"status\":\"wdt_test\",\"msg\":\"hanging on purpose\"}"));
    Serial.flush();
    for (;;) { }
  }

  if (!strcmp(type, "release")) {          // снять защиту от заклинивания (0x3D)
    for (uint8_t a = 1; a <= 3; a++) { sendMksSimple(a, 0x3D); delay(BUS_GAP_MS); }
    Serial.println(F("{\"status\":\"protection_released\"}"));
    return;
  }

  if (!strcmp(type, "enable")) {           // включить/выключить моторы (0xF3)
    bool on = doc["on"] | true;
    for (uint8_t a = 1; a <= 3; a++) { sendMksEnable(a, on); delay(BUS_GAP_MS); }
    motorsHeld = on;
    encPollNextMs = 0;             // сразу посмотреть, где валы
    Serial.print(F("{\"status\":\"motors_enabled\",\"on\":"));
    Serial.println(on ? F("true}") : F("false}"));
    return;
  }

  if (!strcmp(type, "clear")) {
    queueClear();
    Serial.println(F("{\"status\":\"queue_cleared\"}"));
    return;
  }

  if (!strcmp(type, "stop") || !strcmp(type, "softstop")) { hardStop(); return; }
  if (stallActive && strcmp(type, "info") && strcmp(type, "status") && strcmp(type, "drv")) {
    emitError("BUSY_STALL", doc["id"] | -1);          // идёт отвод после упора — подожди stall_done
    return;
  }

  if (!strcmp(type, "speed") || !strcmp(type, "config")) {
    // GUI шлёт "speed", исходный скетч понимал только "maxSpeed" — принимаем оба
    uint16_t v = currentMaxSpeedRpm;
    if (!doc["maxSpeed"].isNull()) v = doc["maxSpeed"].as<uint16_t>();
    if (!doc["speed"].isNull())    v = doc["speed"].as<uint16_t>();
    currentMaxSpeedRpm = constrain(v, 10, 3000);
    if (!doc["accel"].isNull())    currentAccel = doc["accel"].as<uint8_t>();
    if (!doc["gear"].isNull()) {
      float g = doc["gear"].as<float>();
      if (g >= 0.1 && g <= 200.0) {
        gearRatio = g;
        positionSynced = false;      // масштаб изменился — старый отсчёт недействителен
        queueClear();
      }
    }
    if (!doc["dir"].isNull() && applyDirArray(doc["dir"])) { positionSynced = false; queueClear(); }
    if (!doc["verify"].isNull()) verifyAfterMove = doc["verify"].as<bool>();
    if (!doc["autofix"].isNull()) autoFix = doc["autofix"].as<bool>();
    if (!doc["feed"].isNull()) {
      float f = doc["feed"].as<float>();
      if (f >= 1.0 && f <= 3000.0) feedMmS = f;
    }
    if (!doc["ramp"].isNull()) {
      int r = doc["ramp"].as<int>();
      if (r >= 0 && r <= 2000) rampMs = (uint16_t)r;
    }
    if (!doc["errlimit"].isNull()) {
      float e = doc["errlimit"].as<float>();
      if (e >= 0.5 && e <= 200.0) posErrWarnPulses = e;
    }
    if (!doc["guard"].isNull()) {                 // порог ошибки вала, °; 0 = сторож выключен
      float g = doc["guard"].as<float>();
      if (g >= 0.0 && g <= 90.0) { guardShaftDeg = g; guardEnabled = g > 0.0; }
    }
    if (!doc["retract"].isNull()) {
      float r = doc["retract"].as<float>();
      if (r >= 0.5 && r <= 20.0) retractDeg = r;
    }
    if (!doc["desync"].isNull()) {
      float d = doc["desync"].as<float>();
      if (d >= 5.0 && d <= 5000.0) desyncPulses = d;
    }
    if (!doc["bump"].isNull()) {
      int b = doc["bump"].as<int>();
      bool busy = (b == RS485_RX_PIN || b == RS485_TX_PIN || b == RS485_RTS_PIN || (b >= 6 && b <= 11) || b == 1 || b == 3
                   || b == GRIPPER_PIN || b == VACUUM_PIN);
      if (b == -1 || (b >= 0 && b <= 39 && !busy)) { bumpPin = (int8_t)b; bumpCount = 0; if (bumpPin >= 0) pinMode(bumpPin, INPUT_PULLUP); }
      else emitError("BAD_BUMP_PIN", -1);
    }
    if (doc["save"] | false) saveConfig();
    Serial.print(F("{\"status\":\"config_ok\",\"speed\":"));
    Serial.print(currentMaxSpeedRpm);
    Serial.print(F(",\"feed\":")); Serial.print(feedMmS, 1);
    Serial.print(F(",\"ramp\":")); Serial.print(rampMs);
    Serial.print(F(",\"autofix\":")); Serial.print(autoFix ? F("true") : F("false"));
    Serial.print(F(",\"gear\":")); Serial.print(gearRatio, 2);
    Serial.print(F(",\"steps_per_deg\":")); Serial.print(stepsPerDegree(), 2);
    Serial.print(F(",\"verify\":")); Serial.print(verifyAfterMove ? F("true") : F("false"));
    Serial.print(F(",\"errlimit\":")); Serial.print(posErrWarnPulses, 1);
    Serial.print(F(",\"guard\":")); Serial.print(guardEnabled ? guardShaftDeg : 0.0, 1);
    Serial.print(F(",\"retract\":")); Serial.print(retractDeg, 1);
    Serial.print(F(",\"desync\":")); Serial.print(desyncPulses, 0);
    Serial.print(F(",\"bump\":")); Serial.print(bumpPin);
    Serial.print(F(",\"synced\":")); Serial.print(positionSynced ? F("true") : F("false"));
    Serial.println(F("}"));
    return;
  }

  if (!strcmp(type, "setpos") || !strcmp(type, "zero")) {
    float x = doc["x"] | curPos.x;
    float y = doc["y"] | curPos.y;
    float z = doc["z"] | curPos.z;

    float angles[3];
    if (!calculateAngles(x, y, z, angles, true)) return;

    // Запоминаем абсолютные импульсы этой позы: дальше все команды
    // уходят в драйверы как разность относительно неё.
    for (int i = 0; i < 3; i++) {
      zeroOffsetPulses[i] = angleToSteps(i, angles[i]);
      currentMotorPulses[i] = 0;          // ноль драйвера = эта поза
    }

    // синхронизируем счётчики драйверов с новым нулём
    sendMksZero(1); delay(5);
    sendMksZero(2); delay(5);
    sendMksZero(3); delay(5);

    queueClear();
    curPos.x = x; curPos.y = y; curPos.z = z;
    tarPos = curPos;
    positionSynced = true;
    for (int i = 0; i < 3; i++) restEnc[i] = 0;     // счётчики только что обнулены — покой = ноль
    restEncValid = true;
    isMoving = false;
    settling = false;
    fixing = false;
    fixPass = 0;
    pendingMotors = 0;
    encEmittedValid = false;       // после обнуления счётчиков пульту нужны свежие энкодеры

    Serial.print(F("{\"status\":\"position_synced\",\"x\":")); Serial.print(x, 1);
    Serial.print(F(",\"y\":")); Serial.print(y, 1);
    Serial.print(F(",\"z\":")); Serial.print(z, 1);
    Serial.println(F("}"));
    return;
  }

  if (!strcmp(type, "move") || !strcmp(type, "goto")) {
    float x = doc["x"] | curPos.x;
    float y = doc["y"] | curPos.y;
    float z = doc["z"] | curPos.z;
    if (doc["relative"] | false) {
      Point3D base = relBase();
      x += base.x; y += base.y; z += base.z;
    }
    enqueueMove(x, y, z, id, true);
    return;
  }

  if (!strcmp(type, "path")) {
    JsonArray pts = doc["points"];
    if (pts.isNull() || pts.size() == 0) { emitError("NO_POINTS", id); return; }
    if (pts.size() > queueFree()) { emitError("QUEUE_FULL", id); return; }
    uint8_t n = pts.size(), i = 0;
    for (JsonVariant pv : pts) {
      JsonArray p = pv.as<JsonArray>();
      float x = curPos.x, y = curPos.y, z = curPos.z;
      if (!p.isNull() && p.size() >= 3) {
        x = p[0].as<float>(); y = p[1].as<float>(); z = p[2].as<float>();
      }
      i++;
      if (!enqueueMove(x, y, z, id, i == n)) return;
    }
    return;
  }

  if (!strcmp(type, "pick")) {
    if (!positionSynced) { emitError("NEED_SETPOS", id); return; }

    float x = doc["x"] | curPos.x;
    float y = doc["y"] | curPos.y;
    float zPick = doc["z"] | curPos.z;
    float zSafe = doc["zsafe"] | DEFAULT_Z_SAFE;
    float dropX = doc["dropx"] | DEFAULT_DROP_X;
    float dropY = doc["dropy"] | DEFAULT_DROP_Y;
    float dropZ = doc["dropz"] | zPick;
    bool useVacuum = doc["vac"] | false;

    if (queueFree() < 9) { emitError("QUEUE_FULL", id); return; }

    float a[3];
    if (!calculateAngles(x, y, zSafe, a, false) ||
        !calculateAngles(x, y, zPick, a, false) ||
        !calculateAngles(dropX, dropY, zSafe, a, false) ||
        !calculateAngles(dropX, dropY, dropZ, a, false)) {
      emitError("PICK_UNREACHABLE", id);
      return;
    }

    uint8_t grabKind = useVacuum ? STEP_VACUUM : STEP_GRIP;
    float grabOn  = useVacuum ? 1.0 : (float)GRIP_CLOSED_ANGLE;
    float grabOff = useVacuum ? 0.0 : (float)GRIP_OPEN_ANGLE;

    queuePush(STEP_MOVE, x, y, zSafe, 0.0, id, false);
    queuePush(STEP_MOVE, x, y, zPick, 0.0, id, false);
    queuePush(grabKind, 0, 0, 0, grabOn, id, false);
    queuePush(STEP_MOVE, x, y, zSafe, 0.0, id, false);
    queuePush(STEP_MOVE, dropX, dropY, zSafe, 0.0, id, false);
    queuePush(STEP_MOVE, dropX, dropY, dropZ, 0.0, id, false);
    queuePush(grabKind, 0, 0, 0, grabOff, id, false);
    queuePush(STEP_MOVE, dropX, dropY, zSafe, 0.0, id, true);

    Serial.print(F("{\"status\":\"pick_queued\""));
    if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
    Serial.print(F(",\"q\":")); Serial.print(qCount);
    Serial.println(F("}"));
    return;
  }

  if (!strcmp(type, "nudge") || !strcmp(type, "rel")) {
    if (!positionSynced) { emitError("NEED_SETPOS", id); return; }
    float dx = doc["dx"] | 0.0f;
    float dy = doc["dy"] | 0.0f;
    float dz = doc["dz"] | 0.0f;
    Point3D base = relBase();
    enqueueMove(base.x + dx, base.y + dy, base.z + dz, id, true);
    return;
  }

  if (!strcmp(type, "home")) {
    if (!positionSynced) { emitError("NEED_SETPOS", id); return; }
    enqueueMove(0.0, 0.0, Z_HOME_MM, id, true);
    return;
  }

  if (!strcmp(type, "raw") || !strcmp(type, "jog")) {
    int motor = doc["motor"] | 0;
    long steps = doc["steps"] | 0;
    if (steps == 0 && !doc["deg"].isNull())
      steps = (long)(doc["deg"].as<float>() * stepsPerDegree());
    if (steps == 0) { emitError("BAD_STEPS", id); return; }

    long s1 = 0, s2 = 0, s3 = 0;
    if (motor == 0) { s1 = s2 = s3 = steps; }
    else if (motor == 1) s1 = steps;
    else if (motor == 2) s2 = steps;
    else if (motor == 3) s3 = steps;
    else { emitError("BAD_MOTOR", id); return; }

    queueClear();
    bool relative = doc["rel"] | false;
    if (relative) rawMoveRelative(s1, s2, s3);   // 0xFD с явным битом направления
    else          rawMoveMixed(s1, s2, s3);      // 0xFE абсолютно
    Serial.print(F("{\"status\":\"raw_moving\",\"synced\":false,\"mode\":\""));
    Serial.print(relative ? F("rel") : F("abs"));
    Serial.println(F("\"}"));
    return;
  }

  if (!strcmp(type, "test")) {
    // Прогон моторов по очереди (без блокировки loop: стоп/сторож работают).
    // Каждый мотор: +200 импульсов, пауза, −200, пауза. Последний шаг отдаёт done.
    if (isMoving || settling || stallActive || qCount > 0 || waiting) { emitError("BUSY", -1); return; }
    Serial.println(F("{\"status\":\"test_start\"}"));
    for (uint8_t m = 1; m <= 3; m++) {
      float s1 = (m == 1) ? 200 : 0, s2 = (m == 2) ? 200 : 0, s3 = (m == 3) ? 200 : 0;
      queuePush(STEP_RAW, s1, s2, s3, 0.0, -1, false);
      queuePush(STEP_WAIT, 0, 0, 0, 600.0, -1, false);
      queuePush(STEP_RAW, -s1, -s2, -s3, 0.0, -1, false);
      queuePush(STEP_WAIT, 0, 0, 0, 600.0, -1, m == 3);
    }
    positionSynced = false;
    return;
  }

  if (!strcmp(type, "grip")) {
    int angle = doc["angle"] | ((doc["close"] | false) ? GRIP_CLOSED_ANGLE : GRIP_OPEN_ANGLE);
    setGripper(angle);
    Serial.print(F("{\"status\":\"grip_ok\",\"angle\":"));
    Serial.print(angle);
    if (id >= 0) { Serial.print(F(",\"id\":")); Serial.print(id); }
    Serial.println(F("}"));
    return;
  }

  if (!strcmp(type, "vacuum") || !strcmp(type, "vac")) {
    bool on = doc["on"] | (doc["close"] | false);
    setVacuum(on);
    Serial.print(F("{\"status\":\"vacuum\",\"on\":"));
    Serial.print(on ? F("true") : F("false"));
    Serial.println(F("}"));
    return;
  }

  // Раньше на неизвестную команду прошивка молчала — в GUI это выглядело
  // как «кнопка не работает». Теперь всегда есть ответ.
  emitError("UNKNOWN_COMMAND", id);
}
