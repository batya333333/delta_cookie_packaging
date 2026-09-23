/* RoboCookie Control — логика страницы.
   Состояние приходит с сервера (SSE), команды уходят POST /api/cmd.
   Никаких модальных окон: ошибки — тостом и в лог, недоступное — disabled. */

'use strict';
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

/* ───────── локальное состояние страницы ───────── */
let ST = {};            // последний state с сервера
let VIS = {dets: [], devices: [], models: []};
let CAL = {};
let PICK = {};          // параметры захвата (pick_cfg)
let AUTO = {};          // xy_limit, min_conf
let PORTS = [];
const LOG = [];
let logFilter = 'все';
let step = 20, calStepN = 40;
let gripClosed = false;
let followBase = null;
let dirsDoneFlag = false;
let cycleStep = -1;
let errCount = 0;
let target = null;      // последняя команда движения — для «цели» на карте

/* ───────── связь с сервером ───────── */
async function api(action, args = {}) {
  let r, j;
  try {
    r = await fetch('/api/cmd', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                body: JSON.stringify({action, args})});
    j = await r.json();
  } catch (e) {
    toast('Сервер не отвечает: ' + e.message, 'crit');
    throw e;
  }
  if (!r.ok || j.error) {
    toast(j.error || ('Ошибка ' + r.status), 'crit');
    throw new Error(j.error || r.status);
  }
  return j;
}
function toast(text, kind = '') {
  const t = document.createElement('div');
  t.className = 'toast ' + kind; t.textContent = text;
  $('toasts').appendChild(t); setTimeout(() => t.remove(), 4200);
}
const debounce = (fn, ms) => { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), ms); }; };

// Список портов в шапке. Функция вызывалась при первом снимке, но её не было —
// из-за этого падала вся первичная отрисовка.
function renderPorts() {
  const sel = $('portSel');
  if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = '';
  if (!PORTS.length) {
    const o = document.createElement('option');
    o.value = ''; o.textContent = 'портов не найдено';
    sel.appendChild(o);
    return;
  }
  for (const p of PORTS) {
    const o = document.createElement('option');
    o.value = p.device;
    o.textContent = (p.board ? '● ' : '') + p.device + (p.desc ? ` · ${p.desc}` : '');
    if (p.system) o.textContent += ' (системный)';
    sel.appendChild(o);
  }
  const pick = PORTS.find(p => p.device === (ST.port || cur)) || PORTS.find(p => p.board) || PORTS[0];
  if (pick) sel.value = pick.device;
}

function connectEvents() {
  const es = new EventSource('/events');
  es.addEventListener('snapshot', e => applySnapshot(JSON.parse(e.data)));
  es.addEventListener('state', e => { ST = JSON.parse(e.data); renderState(); });
  es.addEventListener('line', e => addLog(JSON.parse(e.data)));
  es.addEventListener('vision', e => { VIS = JSON.parse(e.data); renderVision(); });
  es.addEventListener('cal', e => { CAL = JSON.parse(e.data); renderCal(); });
  es.addEventListener('drivers', e => renderDrivers(JSON.parse(e.data)));
  es.addEventListener('toast', e => { const d = JSON.parse(e.data); toast(d.text, d.kind); });
  es.addEventListener('connected', e => { const d = JSON.parse(e.data); toast(d.ok ? 'Подключено: ' + d.port : 'Порт ' + d.port + ' не открылся: закрой Serial Monitor, проверь кабель', d.ok ? 'ok' : 'crit'); if (d.ok) refreshPorts(); });
  es.addEventListener('msg', e => onBoardMsg(JSON.parse(e.data)));
  es.addEventListener('verify', e => { const d = JSON.parse(e.data); toast(d.ok ? 'Энкодеры: в допуске ✓' : 'Энкодеры: есть расхождение ⚠', d.ok ? 'ok' : 'warn'); });
  es.onopen = () => { $('foot').textContent = 'связь с сервером есть · плата и зрение — настоящие'; $('foot').className = 'foot'; };
  es.onerror = () => { $('foot').textContent = 'связь с сервером потеряна — переподключаюсь…'; $('foot').className = 'foot lost'; };
}
function applySnapshot(s) {
  ST = s.state; VIS = s.vision; CAL = s.cal; PICK = s.pick; AUTO = s.auto; PORTS = s.ports;
  LOG.length = 0; (s.log || []).forEach(l => LOG.push(l)); errCount = (s.errors || []).length;
  renderPorts(); renderState(); renderVision(); renderCal(); renderDrivers(s.drivers || {}); renderLog(); renderErrs();
  fillPick(); fillWorkspace();
}
const WS_FIELDS = ['wx', 'wy', 'wh', 'wzmin', 'wzmax', 'amin', 'amax', 'gearIn', 'speedIn', 'feedIn', 'rampIn', 'ma', 'hold'];
function onBoardMsg(m) {
  // плата прислала свои границы/настройки — показать их, если человек сейчас не печатает в этих полях
  if (['info', 'limits_ok', 'limits_reset', 'config_ok', 'config_saved'].includes(m.status)
      && !WS_FIELDS.includes(document.activeElement && document.activeElement.id)) fillWorkspace();
  if (m.event === 'step' && ST.pick_state && ST.pick_state !== 'idle') { cycleStep = Math.min(5, cycleStep + 1); renderCycle(); }
  if (m.event === 'done' && (!ST.pick_state || ST.pick_state === 'idle')) { cycleStep = -1; renderCycle(); }
}

/* ───────── отрисовка: состояние робота ───────── */
function fmtPos(x, y, z) { return `${(+x).toFixed(1)} · ${(+y).toFixed(1)} · ${(+z).toFixed(1)}`; }
function renderState() {
  const st = ST; if (!st || st.x === undefined) return;
  const conn = st.connected;
  // подключение
  $('connState').className = 'state ' + (conn ? 'ok' : st.connecting ? 'warn' : 'mute');
  $('connState').textContent = st.connecting ? 'подключаю…' : conn ? (st.simulated ? 'симулятор' : 'подключено') : 'не подключено';
  $('fwState').hidden = !(conn && st.firmware); $('fwState').textContent = 'fw ' + st.firmware;
  $('connBtn').textContent = conn ? 'Отключить' : 'Подключить'; $('connBtn').disabled = !!st.connecting;
  // верхняя полоса
  $('pSync').className = 'pill ' + (!conn ? '' : st.synced ? 'ok' : 'warn');
  $('pSyncV').textContent = !conn ? '—' : st.synced ? 'есть' : 'нужен SetPos';
  $('pPosP').className = 'pill ' + (st.moving ? 'acc' : conn ? 'ok' : '');
  $('pPos').textContent = conn ? fmtPos(st.x, st.y, st.z) : '—';
  $('pQ').textContent = st.queue; $('pQueue').className = 'pill ' + (st.queue ? 'acc' : '');
  $('pModeV').textContent = {off: 'ручной', move: 'ехать к печенью', pick: 'захват'}[st.auto_mode] || 'ручной';
  $('pMode').className = 'pill ' + (st.auto_mode && st.auto_mode !== 'off' ? 'acc' : '');
  $('blocker').hidden = !conn || st.synced;
  document.querySelectorAll('#pad .btn').forEach(b => b.disabled = !conn || !st.synced);
  // карта
  const lim = {x: st.x_limit, y: st.y_limit, zmin: Math.min(st.z_min, st.z_max), zmax: Math.max(st.z_min, st.z_max)};
  $('box').setAttribute('x', -lim.x); $('box').setAttribute('y', -lim.y); $('box').setAttribute('width', 2 * lim.x); $('box').setAttribute('height', 2 * lim.y);
  $('xlimT').textContent = 'X +' + lim.x.toFixed(0); $('ylimT').textContent = 'Y +' + lim.y.toFixed(0);
  $('cur').setAttribute('transform', `translate(${st.x},${-st.y})`);
  if (target) { $('tgt').setAttribute('opacity', '1'); $('tgt').setAttribute('cx', target[0]); $('tgt').setAttribute('cy', -target[1]); }
  if (st.actual_xyz) { $('fact').setAttribute('opacity', '1'); $('fact').setAttribute('cx', st.actual_xyz[0]); $('fact').setAttribute('cy', -st.actual_xyz[1]); } else $('fact').setAttribute('opacity', '0');
  if (PICK.drop_x !== undefined) { $('dropZone').setAttribute('x', PICK.drop_x - 40); $('dropZone').setAttribute('y', -PICK.drop_y - 40); $('dropT').setAttribute('x', PICK.drop_x); $('dropT').setAttribute('y', -PICK.drop_y + 8); }
  // шкала Z
  const zr = Math.max(1, lim.zmax - lim.zmin), zy = z => Math.min(360, Math.max(20, 20 + 340 * (z - lim.zmin) / zr));
  $('zcur').setAttribute('cy', zy(st.z)); $('zfill').setAttribute('height', Math.max(0, zy(st.z) - 20));
  $('zminT').textContent = lim.zmin.toFixed(0); $('zmaxT').textContent = lim.zmax.toFixed(0);
  const zh = zy(st.z_home), zp = zy(PICK.z_pick || st.z_home);
  $('zhome').setAttribute('y1', zh); $('zhome').setAttribute('y2', zh); $('zhomeT').setAttribute('y', zh + 3);
  $('zpick').setAttribute('y1', zp); $('zpick').setAttribute('y2', zp); $('zpickT').setAttribute('y', zp + 3);
  // захват
  $('vacBtn').textContent = st.vacuum ? 'Вакуум вкл' : 'Вакуум выкл'; $('vacBtn').style.background = st.vacuum ? 'var(--accent-soft)' : '';
  $('gripBtn').textContent = gripClosed ? 'Разжать' : 'Сжать';
  if (!$('vacLowChk').matches(':focus')) $('vacLowChk').checked = !!st.vac_active_low;
  // контроль по энкодерам
  if (!$('feedCtl').matches(':focus')) $('feedCtl').value = st.feed;
  if (!$('rampCtl').matches(':focus')) $('rampCtl').value = st.ramp;
  $('fixBtn').disabled = !(conn && st.synced && !st.moving && st.queue === 0);
  $('verifyChk').checked = !!st.verify_on; $('fixChk').checked = !!st.autofix; $('tolHint').textContent = st.err_limit_pulses;
  if (!$('guardIn').matches(':focus')) $('guardIn').value = st.guard_deg; if (!$('retractIn').matches(':focus')) $('retractIn').value = st.retract_deg;
  if (!$('desyncIn').matches(':focus')) $('desyncIn').value = st.desync_pulses; if (!$('bumpIn').matches(':focus')) $('bumpIn').value = st.bump_pin;
  if (!$('floorIn').matches(':focus')) $('floorIn').value = st.floor_mm;
  if (!$('ceilIn').matches(':focus')) $('ceilIn').value = st.ceil_mm;
  // датчики платформы: дальномер, наклон, тряска — одним блоком
  const floorOn = st.floor_mm > 0, ceilOn = st.ceil_mm > 0, tofMm = st.tof_mm ?? -1;
  const tofEl = $('tofState'), imuEl = $('imuState');
  const high = ceilOn && tofMm > st.ceil_mm, low = floorOn && tofMm >= 0 && tofMm < st.floor_mm;
  $('tofBig').textContent = !conn || !st.tof_ok ? '—' : tofMm < 0 ? 'далеко' : `${tofMm} мм`;
  if (!conn) { tofEl.className = 'state mute'; tofEl.textContent = 'нет связи'; }
  else if (!st.tof_ok) { tofEl.className = 'state ' + (floorOn || ceilOn ? 'warn' : 'mute'); tofEl.textContent = floorOn || ceilOn ? 'не отвечает · защита не работает' : 'не подключён'; }
  else if (tofMm < 0) { tofEl.className = 'state mute'; tofEl.textContent = 'цель вне диапазона'; }
  else { tofEl.className = 'state ' + (low || high ? 'crit' : tofMm < st.floor_mm * 1.3 || (ceilOn && tofMm > st.ceil_mm * 0.9) ? 'warn' : 'ok');
         tofEl.textContent = low ? `ниже предела ${st.floor_mm}` : high ? `выше потолка ${st.ceil_mm}` : `зона ${st.floor_mm}…${ceilOn ? st.ceil_mm : '∞'}`
                             + (st.tof_off_mm ? ` · замер ${st.tof_raw_mm}` : ''); }
  const tilt = st.tilt_deg ?? -1, vib = st.imu_vib ?? 0;
  $('tiltBig').textContent = !conn || !st.imu_ok ? '—' : `${tilt.toFixed(1)}°`;
  $('vibBig').textContent = !conn || !st.imu_ok ? '—' : `${vib.toFixed(3)} g`;
  $('vibHint').textContent = !st.imu_ok ? 'нет данных' : vib > 0.015 ? 'платформа движется' : 'покой';
  if (!conn) { imuEl.className = 'state mute'; imuEl.textContent = 'нет связи'; }
  else if (!st.imu_ok) { imuEl.className = 'state mute'; imuEl.textContent = 'не подключён'; }
  else { imuEl.className = 'state ' + (tilt > 5 ? 'crit' : tilt > 2 ? 'warn' : 'ok'); imuEl.textContent = tilt > 2 ? 'перекос' : 'ровно'; }
  const sensOk = st.tof_ok && st.imu_ok;
  $('sensBadge').className = 'state ' + (!conn ? 'mute' : sensOk ? 'ok' : st.tof_ok || st.imu_ok ? 'warn' : 'crit');
  $('sensBadge').textContent = !conn ? '—' : sensOk ? 'оба на связи' : st.tof_ok ? 'нет акселерометра' : st.imu_ok ? 'нет дальномера' : 'оба молчат';
  $('imuZeroBtn').disabled = !(conn && st.imu_ok);
  // карта просадки
  $('sagState').className = 'state ' + (!conn ? 'mute' : st.sag_on ? 'ok' : 'warn');
  $('sagState').textContent = !conn ? '—' : st.sag_on ? `включена · ±${st.sag_span} мм` : 'выключена';
  $('sagBtn').textContent = st.sag_on ? 'Выключить' : 'Включить';
  $('sagBtn').disabled = !conn;
  const fw35 = /^3\.[5-9]|^[4-9]/.test(st.firmware || '');
  $('guardState').className = 'state ' + (!fw35 ? 'mute' : st.guard_deg > 0 ? 'ok' : 'warn');
  $('guardState').textContent = !fw35 ? 'нужна прошивка 3.5' : st.guard_deg > 0 ? `сторож ${st.guard_deg}° · упоров ${st.stalls || 0}` + (st.shaft_max_deg ? ` · последний ход ${st.shaft_max_deg}°` : '') : 'сторож выключен';
  $('vT').textContent = conn ? fmtPos(st.x, st.y, st.z) : '—';
  // после упора синхронизации нет — именно тогда кнопка и нужна, поэтому st.synced не требуем
  const canAdopt = conn && !st.moving && !st.queue;
  $('adoptBtn').disabled = !canAdopt;
  if ($('adoptBanner')) {
    $('adoptBanner').disabled = !canAdopt;
    $('adoptBanner').title = st.actual_xyz
      ? `по энкодерам сейчас ${st.actual_xyz.map(v => v.toFixed(0)).join(' · ')}`
      : 'плата прочитает углы плеч и объявит эту точку текущей';
  }
  if (st.actual_xyz && st.synced) {
    const dev = st.pos_error_mm ?? 0, bad = (st.enc_err_pulses || []).some(e => Math.abs(e) > st.err_limit_pulses);
    // сдвиг в покое (энкодеры из опроса, а не после движения) — это рука, не промах привода
    const byHand = bad && st.enc_live && !st.moving;
    $('devBig').innerHTML = dev.toFixed(2) + '<small>мм</small>';
    $('devState').className = 'state ' + (byHand ? 'warn' : bad ? 'crit' : 'ok');
    $('devState').textContent = byHand ? (st.motors_held ? 'сдвинут в покое' : 'сдвинут рукой') : bad ? 'ошибка позиционирования' : 'в допуске' + (st.fix_passes ? ` · подогнано (${st.fix_passes})` : '');
    $('devHint').textContent = byHand ? (st.motors_held ? 'плечи ушли от задания, пока робот стоял — «Принять факт как позицию» сделает эту точку текущей' : 'моторы отпущены; через секунду покоя позиция примется сама (авто-подгон) или нажми «Принять факт как позицию»') : bad ? 'после подгона промах остался — проверь ток, защиту драйвера и не упёрлось ли плечо' : 'после движения плата ждёт, пока валы замрут, и докручивает промах больше допуска; в покое энкодеры читаются живьём';
    $('vA').textContent = fmtPos(...st.actual_xyz);
    $('vAng').textContent = (st.actual_angles || []).map(a => (+a).toFixed(1) + '°').join(' · ') || '—';
    $('pVerify').className = 'pill ' + (byHand ? 'warn' : bad ? 'crit' : 'ok'); $('pVer').textContent = dev.toFixed(1) + ' мм ' + (bad ? '⚠' : '✓');
    document.querySelectorAll('#bars .bar').forEach((b, i) => {
      const e = +(st.enc_err_pulses || [0, 0, 0])[i], w = Math.min(50, Math.abs(e) / 10 * 50), bar = b.querySelector('b');
      bar.style.left = (e < 0 ? 50 - w : 50) + '%'; bar.style.width = w + '%'; bar.style.background = Math.abs(e) > st.err_limit_pulses ? 'var(--crit)' : 'var(--ok)';
      b.querySelector('.val').textContent = (e >= 0 ? '+' : '') + e.toFixed(1);
    });
  } else { const why = conn && !st.synced ? 'до SetPos' : 'нет данных'; $('devBig').textContent = '—'; $('devState').className = 'state mute'; $('devState').textContent = why; $('vA').textContent = '—'; $('vAng').textContent = '—'; $('pVerify').className = 'pill'; $('pVer').textContent = conn && !st.synced ? 'до SetPos' : '—'; }
  // очередь
  $('qCount').textContent = st.queue; $('qPick').textContent = st.pick_state === 'idle' || !st.pick_state ? '—' : st.pick_state; $('qStats').textContent = `${st.sent} / ${st.cycles}`;
  // калибровка: энкодеры живьём (плата шлёт их в покое сама), знаки, слежение
  if (conn && st.encoder && st.encoder.length === 3) [1, 2, 3].forEach((n, k) => { $('e' + n).textContent = st.encoder[k]; if (followBase) { const dv = st.encoder[k] - followBase[k]; $('d' + n).textContent = 'Δ ' + (dv >= 0 ? '+' : '') + dv; } });
  (st.motor_dir || [-1, -1, -1]).forEach((d, i) => { $('sign' + (i + 1)).textContent = d > 0 ? '+1' : '−1'; const b = document.querySelector(`#signs [data-m="${i}"]`); b.firstChild.textContent = d > 0 ? '+1' : '−1'; b.setAttribute('aria-pressed', d > 0); });
  $('followChk').checked = !!st.follow;
  // настройки
  $('wsSaved').className = 'state ' + (!conn ? 'mute' : st.config_saved ? 'ok' : st.limits_from_firmware ? 'warn' : 'mute');
  $('wsSaved').textContent = !conn ? '—' : st.config_saved ? 'в памяти платы' : st.limits_from_firmware ? 'только в ОЗУ платы' : 'значения по умолчанию';
  $('gearState').className = 'state ' + (st.gear && st.gear !== 1 ? 'ok' : 'warn'); $('gearState').textContent = st.gear && st.gear !== 1 ? `1:${st.gear}` : 'не калиброван (1:1)';
  $('spd').textContent = st.steps_per_deg ? st.steps_per_deg.toFixed(2) : '—';
  $('curState').textContent = st.current_ma ? `ток ${st.current_ma} мА · удержание ${st.hold_percent}% · подтвердили ${(st.current_ack || []).filter(Boolean).length}/3` : '';
  $('stCmd').textContent = st.sent; $('stCyc').textContent = st.cycles;
  document.querySelectorAll('#seg button').forEach(b => b.setAttribute('aria-pressed', b.dataset.m === (st.auto_mode || 'off')));
  if (!st.pick_state || st.pick_state === 'idle') { if (cycleStep !== -1) { cycleStep = -1; renderCycle(); } }
}
function fillWorkspace() {
  const st = ST; if (st.x_limit === undefined) return;
  $('wx').value = st.x_limit; $('wy').value = st.y_limit; $('wh').value = st.z_home; $('wzmin').value = st.z_min; $('wzmax').value = st.z_max;
  $('amin').value = st.angle_min; $('amax').value = st.angle_max; $('gearIn').value = st.gear; $('speedIn').value = st.speed; $('feedIn').value = st.feed; $('rampIn').value = st.ramp;
  if (st.current_ma) $('ma').value = st.current_ma; if (st.hold_percent) $('hold').value = st.hold_percent;
  $('tolRange').value = st.err_limit_pulses; tolInput($('tolRange'));
  wsPreview();
}
function fillPick() {
  if (PICK.z_pick === undefined) return;
  $('zApp').value = PICK.z_approach; $('zPick').value = PICK.z_pick; $('dropX').value = PICK.drop_x; $('dropY').value = PICK.drop_y;
  $('fwCycleChk').checked = !!PICK.firmware_cycle; $('vacChk').checked = !!PICK.use_vacuum; $('alignChk').checked = !!PICK.align_before_pick;
  $('xyLim').value = AUTO.xy_limit; $('minConf').value = AUTO.min_conf;
}

function renderCycle() { [...$('cycle').children].forEach((c, i) => c.className = i < cycleStep ? 'done' : i === cycleStep ? 'now' : ''); }

/* ───────── отрисовка: зрение ───────── */
function renderVision() {
  const v = VIS; if (!v) return;
  const on = !!v.on;
  $('cvBtn').textContent = v.starting ? '… загрузка модели' : on ? '■ Стоп зрения' : '▶ Старт зрения'; $('cvBtn').disabled = !!v.starting;
  const img = $('video');
  if (on && img.hidden) { img.src = '/video?' + Date.now(); img.hidden = false; }
  if (!on && !img.hidden) { img.hidden = true; img.src = ''; }
  $('cvOff').hidden = on; $('cvOff').textContent = v.starting ? 'Загружаю модель и открываю камеру…' : v.error ? 'Зрение не запустилось: ' + v.error : 'Зрение выключено';
  $('hud').hidden = !on;
  $('fps').textContent = (v.fps || 0).toFixed(0); $('devHud').textContent = v.device_label ? `${v.device_label.toUpperCase()} ${v.infer_ms ? v.infer_ms.toFixed(0) + ' ms' : ''}` : '—';
  $('tot').textContent = v.total || 0; $('inf').textContent = (v.dets || []).length; $('stDet').textContent = v.total || 0; $('detN').textContent = (v.dets || []).length;
  if (v.cfg) {
    const free = id => document.activeElement !== $(id);                  // поле под курсором не трогаем
    if (free('demoChk')) $('demoChk').checked = !!v.cfg.demo;
    if (free('camSel') && String($('camSel').value) !== String(v.cfg.camera)) $('camSel').value = v.cfg.camera;
    if (free('camH') && String($('camH').value) !== String(v.cfg.cam_h)) $('camH').value = v.cfg.cam_h;
    if (free('confRange') && +$('confRange').value !== +v.cfg.conf) { $('confRange').value = v.cfg.conf; $('confV').textContent = (+v.cfg.conf).toFixed(2); }
  }
  // модели и вычислители
  const models = v.models || [];
  if ($('modelChips').children.length !== models.length) $('modelChips').innerHTML = models.map(m => `<button data-model="${m}" aria-pressed="${m === (v.cfg || {}).model}">${m}</button>`).join('');
  else [...$('modelChips').children].forEach(b => b.setAttribute('aria-pressed', b.dataset.model === (v.cfg || {}).model));
  const devs = v.devices || [];
  if ($('devChips').children.length !== devs.length) $('devChips').innerHTML = devs.map(d => `<button data-dev="${d.key}" ${d.available ? '' : 'disabled'} title="${esc(d.note)}">${esc(d.label)}</button>`).join('');
  [...$('devChips').children].forEach(b => b.setAttribute('aria-pressed', b.dataset.dev === (v.device_key || (v.cfg || {}).device)));
  // детекции
  const rows = (v.dets || []).slice().sort((a, b) => a.id - b.id);
  renderDetTable(rows, on);
  $('dets').innerHTML = rows.map(r => `<circle cx="${r.x}" cy="${-r.y}" r="12" fill="var(--ok)" opacity="${r.ok ? .75 : .3}"/>`).join('');
  // привязка камеры к роботу
  const tp = v.top || {};
  $('topInfo').textContent = tp.on ? `${tp.state === 'parallax' ? 'замер параллакса' : 'наведение'} · ${tp.note || ''}` : (tp.v_px_per_mm ? `параллакс ${tp.v_px_per_mm[0]} / ${tp.v_px_per_mm[1]} px/мм · пол z≈${tp.z_floor ?? '—'}` : 'параллакс не замерен: наведение без поправки на высоту');
  const c = v.cal || {};
  $('ccState').className = 'state ' + (c.active ? 'ok' : c.n ? 'warn' : 'mute');
  $('ccState').textContent = c.active ? `${c.n} точки · невязка ${c.residual_mm} мм` : c.n ? '1 точка — нужна ещё' : 'нет';
  $('ccHere').disabled = !(c.pending && ST.synced && !ST.moving);
  $('ccHere').textContent = c.pending ? `схват над ID ${c.pending.det_id}` : 'схват над ним';
  if (!$('ccMirror').matches(':focus')) $('ccMirror').checked = !!c.mirror;
  renderHand(v.hand || {});
  $('ccInfo').textContent = c.active ? `масштаб ${c.scale_x} / ${c.scale_y} · поворот ${c.angle_deg}°${c.mirrored ? ' · зеркально' : ''}` : (c.pending ? `отмечено ID ${c.pending.det_id}: камера (${(+c.pending.vx).toFixed(0)}, ${(+c.pending.vy).toFixed(0)}) — подведи схват и нажми` : '');
}

/* ───────── таблица печений: строки живут по id ─────────
   Перерисовка целиком на каждом кадре заставляла таблицу дёргаться: трекер
   отдаёт печенья в своём порядке, теряет и находит их заново. Здесь строка
   создаётся один раз, обновляются только изменившиеся ячейки, порядок — по
   id, а пропавшее печенье гаснет и удаляется лишь через DET_KEEP_MS. */
const DET_KEEP_MS = 1500;
const detSeen = new Map();                       // id → когда видели в последний раз
const setText = (el, v) => { const t = el.firstChild; if (t && t.nodeType === 3 && !t.nextSibling) { if (t.data !== v) t.data = v; } else if (el.textContent !== v) el.textContent = v; };
function renderDetTable(rows, on) {
  const tb = $('detRows'); const now = Date.now();
  const byId = new Map(rows.map(r => [String(r.id), r]));
  rows.forEach(r => detSeen.set(String(r.id), now));
  for (const [id, t] of detSeen) if (!byId.has(id) && now - t > DET_KEEP_MS) {
    detSeen.delete(id); const tr = tb.querySelector(`tr[data-id="${id}"]`); if (tr) tr.remove();
  }
  let ph = tb.querySelector('tr.ph');
  if (!detSeen.size) {
    if (!ph) { tb.innerHTML = '<tr class="ph"><td colspan="6" class="hint"></td></tr>'; ph = tb.firstElementChild; }
    setText(ph.firstElementChild, on ? 'в кадре пусто' : 'зрение выключено'); return;
  }
  if (ph) ph.remove();
  let prev = null;
  [...detSeen.keys()].sort((a, b) => a - b).forEach(id => {
    let tr = tb.querySelector(`tr[data-id="${id}"]`);
    if (!tr) {
      tr = document.createElement('tr'); tr.dataset.id = id;
      tr.innerHTML = `<td><span class="did">${id}</span><small class="dwhy"></small></td><td class="dx"></td><td class="dy"></td><td class="dv"></td><td class="dc"></td><td class="act"><button class="btn ghost sm" data-act="detMove(${id})">ехать</button> <button class="btn ghost sm" data-act="detPick(${id})">захватить</button> <button class="btn ghost sm" data-act="camMark(${id})" title="запомнить, где камера видит это печенье, для привязки">точка</button> <button class="btn ghost sm" data-act="topAlign(${id})" title="навести платформу над печеньем замкнутым контуром по верхней камере (по жёлтой метке)">навести</button></td>`;
    }
    const want = prev ? prev.nextElementSibling : tb.firstElementChild;
    if (tr !== want) tb.insertBefore(tr, want);
    const r = byId.get(id);
    if (r) {
      setText(tr.querySelector('.dx'), (+r.x).toFixed(0)); setText(tr.querySelector('.dy'), (+r.y).toFixed(0));
      setText(tr.querySelector('.dv'), (+r.speed).toFixed(0)); setText(tr.querySelector('.dc'), (+r.conf).toFixed(2));
      setText(tr.querySelector('.dwhy'), r.why || '');
      const cls = r.ok ? '' : 'out'; if (tr.className !== cls) tr.className = cls;
      const title = r.why || 'авто-режим возьмёт'; if (tr.title !== title) tr.title = title;
    } else {
      setText(tr.querySelector('.dwhy'), 'потеряно из кадра');
      if (tr.className !== 'gone') { tr.className = 'gone'; tr.title = 'печенье пропало из кадра — строка исчезнет через секунду'; }
    }
    prev = tr;
  });
}

/* ───────── камера на платформе ───────── */
let hdTimer = null;
function renderHand(h) {
  const on = !!h.on, busy = h.busy;
  $('hdBtn').textContent = on ? '■ Выключить' : '▶ Включить';
  $('hdCalBtn').disabled = !on || !!busy || !ST.synced; $('hdAlignBtn').disabled = !on || !!busy || !ST.synced || !(h.cal && h.cal.ok);
  $('hdCalBtn').textContent = busy === 'cal' ? '… калибрую' : 'калибровать'; $('hdAlignBtn').textContent = busy === 'align' ? '… довожу' : 'довести';
  const st = $('hdState'); st.className = 'state ' + (!on ? 'mute' : h.error ? 'crit' : busy ? 'acc' : (h.cal && h.cal.ok) ? 'ok' : 'warn');
  st.textContent = !on ? 'выкл' : h.error ? 'ошибка' : busy === 'cal' ? 'калибровка' : busy === 'align' ? 'доводка' : (h.cal && h.cal.ok) ? `откалибрована · ${h.cal.px_per_mm} px/мм · z ${h.cal.z_cal}` : 'без калибровки';
  if (!$('hdCam').matches(':focus') && h.camera != null) $('hdCam').value = h.camera;
  const img = $('hdImg');
  if (on && !hdTimer) { img.hidden = false; img.src = '/hand_video?' + Date.now(); hdTimer = true; }
  if (!on && hdTimer) { hdTimer = null; img.hidden = true; img.src = ''; }
  const det = h.detector || {};
  if (!$('hdDet').matches(':focus') && det.mode) $('hdDet').value = det.mode;
  const models = det.models || [];
  if ($('hdModel').options.length !== models.length) $('hdModel').innerHTML = models.map(m => `<option value="${m}">${m}</option>`).join('');
  if (!$('hdModel').matches(':focus') && det.model) $('hdModel').value = det.model;
  if (!$('hdConf').matches(':focus') && det.conf != null) $('hdConf').value = det.conf;
  $('hdDetInfo').textContent = det.error ? 'ошибка модели: ' + det.error : det.mode === 'color' ? 'печенье ищется по цвету' : `модель ${det.model || '—'} на ${det.device || '—'}`;
  const au = h.auto || {};
  if (!$('hdAutoChk').matches(':focus')) $('hdAutoChk').checked = !!au.on;
  $('hdAutoChk').disabled = !on || !(h.cal && h.cal.ok);
  if (!$('hdAction').matches(':focus') && au.action) $('hdAction').value = au.action;
  const stName = {off: '', search: 'ищу печенье', align: 'довожу', centered: 'в центре', down: 'внизу'}[au.state] || au.state || '';
  $('hdAutoInfo').textContent = au.on ? `${stName}${au.note ? ' · ' + au.note : ''}` : '';
  const l = h.last;
  $('hdInfo').textContent = !on ? (h.error ? 'ошибка: ' + h.error : 'камера выключена') : !l ? 'нет кадра' : !l.found ? 'печенье в кадре не найдено' : (l.dx_mm != null ? `печенье смещено на ${l.dx_mm > 0 ? '+' : ''}${l.dx_mm} / ${l.dy_mm > 0 ? '+' : ''}${l.dy_mm} мм` : `печенье найдено в (${l.cx}, ${l.cy}) px — нужна калибровка`) + (l.cut ? ' · обрезано краем кадра' : '') + (l.det ? ` · ${l.det === 'yolo' ? 'YOLO ' + (l.conf || '') : 'цвет'}` : '');
}

/* ───────── отрисовка: калибровка и драйверы ───────── */
function renderCal() {
  const c = CAL || {};
  const fmtP = p => p ? `энкодер ${p.encoder.join(' · ')}   · импульсы ${p.pulses.join(' ')}` : '— не запомнен —';
  $('capT').textContent = fmtP(c.top); $('capB').textContent = fmtP(c.bottom);
  $('capTop').disabled = !dirsDoneFlag; $('capBot').disabled = !c.top; $('applyCal').disabled = !(c.top && c.bottom);
  let stepIdx = !dirsDoneFlag ? 0 : !c.top ? 1 : !c.bottom ? 2 : !(c.result && c.result.ok) ? 3 : 4;
  [...$('steps').children].forEach((s, k) => { s.classList.toggle('done', k < stepIdx); s.classList.toggle('now', k === stepIdx); s.classList.toggle('lock', k > stepIdx); });
  const r = c.result;
  if (r && r.ok) {
    $('calOut').innerHTML = `редуктор (по энкодерам)  <b>1 : ${r.gear}</b>   по моторам ${r.gear_per_motor.join(' / ')}\nверх   z = ${r.z_top.toFixed(1)}   угол ${r.angle_top.toFixed(1)}°\nниз    z = ${r.z_bottom.toFixed(1)}   угол ${r.angle_bottom.toFixed(1)}°\nдом    z = ${r.z_home}\nзона Z <b>${r.z_min} … ${r.z_max}</b>   (упор −3 мм)` + (c.z_now != null ? `\nсейчас платформа на z ≈ ${c.z_now}` : '') + (r.warnings || []).map(w => '\n⚠ ' + esc(w)).join('');
    const lo = Math.min(ST.z_min || 450, ST.z_max || 1000, r.z_top - 20), hi = Math.max(ST.z_min || 450, ST.z_max || 1000, r.z_bottom + 20), lz = z => 10 + 210 * (z - lo) / (hi - lo);
    [['lTop', r.z_top, 'верх ' + r.z_top.toFixed(0)], ['lHome', r.z_home, 'дом ' + r.z_home], ['lBot', r.z_bottom, 'низ ' + r.z_bottom.toFixed(0)]].forEach(([id, z, t]) => { const g = $(id); g.setAttribute('opacity', '1'); g.querySelector('line').setAttribute('y1', lz(z)); g.querySelector('line').setAttribute('y2', lz(z)); g.querySelector('text').setAttribute('y', lz(z) + 4); g.querySelector('text').textContent = t; });
    if (c.z_now != null) { $('lCur').setAttribute('opacity', '1'); $('lCur').setAttribute('cy', lz(c.z_now)); }
  } else if (!c.top && !c.bottom) {
    $('calOut').textContent = 'Отметь направления, запомни верх и низ, введи расстояние — здесь появятся редуктор, зона Z, дом и текущая высота.';
    ['lTop', 'lHome', 'lBot'].forEach(i => $(i).setAttribute('opacity', '.3')); $('lCur').setAttribute('opacity', '0');
  }
  if (c.quick_gear) $('qr').textContent = `новый редуктор 1:${c.quick_gear}`;
}
function renderDrivers(d) {
  const rows = [1, 2, 3].map(m => d[m] || d[String(m)]).filter(Boolean);
  if (!rows.length) return;
  const motion = {0: ['сбой', 'crit'], 1: ['стоит', 'ok'], 2: ['разгон', 'acc'], 3: ['торможение', 'acc'], 4: ['ход', 'acc'], 5: ['homing', 'acc']};
  $('drvRows').innerHTML = rows.map(r => { const m = motion[r.motion] || ['нет ответа', 'crit']; return `<tr><td>${r.drv}</td><td><span class="state ${r.alive ? m[1] : 'crit'}">${r.alive ? m[0] : 'не отвечает'}</span></td><td>${r.protect === 1 ? '<span class="state crit">ЗАЩИТА</span>' : 'нет'}</td><td>${r.enabled === 1 ? 'вкл' : r.enabled === 0 ? '<span class="state warn">выкл</span>' : '?'}</td><td>${r.encoder ?? '—'}</td><td>${r.pulses ?? '—'}</td></tr>`; }).join('');
  rows.forEach((r, i) => {
    $('e' + (i + 1)).textContent = r.encoder ?? '—';
    if (followBase) { const dv = (r.encoder ?? 0) - followBase[i]; $('d' + (i + 1)).textContent = 'Δ ' + (dv >= 0 ? '+' : '') + dv; }
  });
  if (followBase && ST.follow) { const moved = rows.some((r, i) => Math.abs((r.encoder ?? 0) - followBase[i]) > 3); $('followChk').parentElement.style.color = moved ? 'var(--accent)' : ''; }
}

/* ───────── лог ───────── */
function addLog(rec) { LOG.push(rec); if (LOG.length > 800) LOG.shift(); if (rec.k === 'er') { errCount++; renderErrs(); } renderLogLine(rec); }
function renderLogLine(rec) {
  const f = {все: null, TX: 'tx', RX: 'rx', ошибки: 'er', события: 'ap'}[logFilter]; const q = $('logSearch').value.trim().toLowerCase();
  if ((f && rec.k !== f && !(f === 'ap' && rec.k === 'wa')) || (q && !rec.text.toLowerCase().includes(q))) return;
  const el = $('log'); const d = document.createElement('div'); d.className = rec.k; d.innerHTML = `<time>${rec.t}</time>${esc(rec.text)}`; el.appendChild(d);
  while (el.children.length > 400) el.removeChild(el.firstChild);
  if ($('autoscroll').checked) el.scrollTop = el.scrollHeight;
}
function renderLog() { $('log').innerHTML = ''; LOG.slice(-400).forEach(renderLogLine); }
function renderErrs() {
  const e = LOG.filter(l => l.k === 'er').slice(-6).reverse();
  $('errs').innerHTML = e.length ? e.map(l => `<div>${l.t} ${esc(l.text)}</div>`).join('') : '<div class="none">ошибок не было</div>';
  $('errBadge').hidden = !errCount; $('errBadge').textContent = errCount;
}

/* ───────── действия ───────── */
const A = {
  async toggleConnect() { if (ST.connected) await api('disconnect'); else await api('connect', {port: $('portSel').value, simulate: $('simChk').checked}); },
  async stop() { await api('stop'); toast('СТОП: очередь очищена, авто-режим выключен. Нужен SetPos.', 'crit'); },
  async setpos() { await api('setpos', {x: $('ax').value, y: $('ay').value, z: $('az').value}); },
  async moveAbs() { const x = +$('ax').value, y = +$('ay').value, z = +$('az').value; await api('move', {x, y, z}); target = [x, y]; $('moveHint').textContent = `Отправлено move ${x}, ${y}, ${z}`; },
  async home() { await api('home'); target = [0, 0]; },
  async grip() { await api('grip', {close: !gripClosed}); gripClosed = !gripClosed; renderState(); },
  async gripAngle() { await api('grip', {angle: $('gripAngle').value}); },
  async vac() { await api('vacuum', {on: !ST.vacuum}); },
  async verify() { await api('verify'); },
  async adopt() { const r = await api('adopt'); target = null; $('ax').value = r.x; $('ay').value = r.y; $('az').value = r.z; },
  async clearQueue() { await api('clear'); },
  async status() { await api('status'); },
  async info() { await api('info'); },
  async refreshPorts() { PORTS = (await api('ports')).ports; renderPorts(); },
  // калибровка
  async dirTest(m) { await api('cal_dir_test', {motor: m}); toast(`Мотор ${m}: +80 импульсов — куда пошло плечо?`); },
  async dirAns(m, a) { const dirs = [...(ST.motor_dir || [-1, -1, -1])]; if (a === 'up') { dirs[m - 1] *= -1; await api('dirs', {dirs, save: true}); toast(`Мотор ${m}: знак перевёрнут → ${dirs[m - 1] > 0 ? '+1' : '−1'}, сохранено`, 'ok'); } else toast(`Мотор ${m}: направление верное`, 'ok'); },
  dirsDone() { dirsDoneFlag = true; renderCal(); toast('Направления отмечены — теперь верх', 'ok'); },
  async capture(w) { await api('cal_capture', {which: w}); },
  async resetCal() { await api('cal_reset'); dirsDoneFlag = false; renderCal(); },
  async calJog(s) { await api('cal_jog', {steps: s * calStepN}); },
  async calJogM(m, s) { await api('cal_jog', {motor: m, steps: s * calStepN}); },
  async levelSetpos() { const r = await api('setpos_level', {angle: $('lvlAng') ? $('lvlAng').value : 0}); target = null; $('ax').value = 0; $('ay').value = 0; $('az').value = r.z; },
  async readDrivers() { await api('drv'); },
  async enableMotors(on) { if (!on) toast('Моторы отпущены — платформа не держится, придерживай!', 'warn'); await api('enable', {on}); },
  async applyCal() { const r = await api('cal_apply', {distance: $('dist').value, z_bottom_abs: $('zabs').value}); CAL = r; renderCal(); },
  async quick(apply) { const r = await api('cal_quick', {commanded: $('qc').value, measured: $('qm').value, apply}); $('qr').textContent = `1:${r.gear_now} × ${$('qc').value} ÷ ${$('qm').value} = редуктор 1:${r.gear}` + (apply ? ' · записано, нужен SetPos' : ''); if (apply) toast(`Редуктор 1:${r.gear} записан · SetPos и проверь линейкой`, 'ok'); },
  // зрение
  async cvToggle() { if (VIS.on) await api('vision_stop'); else await api('vision_start', {camera: $('camSel').value, model: (document.querySelector('#modelChips [aria-pressed="true"]') || {}).dataset?.model, conf: $('confRange').value, cam_h: $('camH').value, device: (document.querySelector('#devChips [aria-pressed="true"]') || {}).dataset?.dev || 'auto', demo: $('demoChk').checked}); },
  async bench() { await api('vision_bench'); toast('Замер идёт — несколько секунд…'); },
  async listCameras() { const r = await api('cameras'); const list = (r.cameras || []).map(c => `${c.index}: ${c.name}`).join(' · '); toast(list ? 'Камеры: ' + list : (r.note || 'камер не найдено'), list ? 'ok' : 'warn'); },
  async detMove(id) { await api('det_move', {id}); },
  async camMark(id) { await api('cam_cal_mark', {id}); },
  async topAlign(id) { await api('top_align', {id}); toast(`Навожу платформу над ID ${id} по верхней камере`, ''); },
  async topParallax() { await api('top_parallax', {dz: 40, z_floor: $('zPick').value}); toast('Замер параллакса: подъём на 40 мм и обратно', ''); },
  async handToggle() { const h = (VIS.hand || {}); if (h.on) await api('hand_stop', {}); else await api('hand_start', {camera: $('hdCam').value}); },
  async handCalibrate() { await api('hand_calibrate', {}); toast('Калибровка камеры платформы: робот сдвинется на ±шаг по X и Y', ''); },
  async handAlign() { await api('hand_align', {}); },
  async handAuto(on) { try { await api('hand_auto', {on, action: $('hdAction').value}); } catch (e) { toast(e.message, 'crit'); $('hdAutoChk').checked = false; } },
  handDetector: debounce(async () => { try { await api('hand_detector', {mode: $('hdDet').value, model: $('hdModel').value, conf: $('hdConf').value}); } catch (e) { toast(e.message, 'crit'); } }, 300),
  handParams: debounce(async () => { try { await api('hand_params', {step_mm: $('hdStep').value, tol_mm: $('hdTol').value}); } catch (e) { toast(e.message, 'crit'); } }, 500),
  async camHere() { await api('cam_cal_here'); },
  async camReset() { await api('cam_cal_reset'); },
  async detPick(id) { await api('det_pick', {id}); },
  // настройки
  async wsApply(save) {
    await api('limits', {x_limit: $('wx').value, y_limit: $('wy').value, z_min: $('wzmin').value, z_max: $('wzmax').value, z_home: $('wh').value, angle_min: $('amin').value, angle_max: $('amax').value, save});
    toast(save ? 'Границы записаны в плату · нужен SetPos' : 'Границы применены до перезагрузки · нужен SetPos', save ? 'ok' : 'warn');
  },
  async wsMax() { await api('limits_max'); toast('X/Y ±350, Z 450…1000 — записано · нужен SetPos', 'ok'); },
  async wsReset() { await api('limits_reset'); toast('Заводские значения, память платы стёрта', 'warn'); },
  async gearApply() { await api('gear', {value: $('gearIn').value, save: true}); toast('Редуктор записан · нужен SetPos', 'ok'); },
  async currentApply() { await api('current', {ma: $('ma').value, hold: $('hold').value, save: true}); },
  async guardApply() { await api('guard', {guard: $('guardIn').value, retract: $('retractIn').value, desync: $('desyncIn').value, bump: $('bumpIn').value, floor: $('floorIn').value, ceil: $('ceilIn').value, save: true}); toast(`Сторож: порог ${$('guardIn').value}°, отвод ${$('retractIn').value}°, рассинхрон ${$('desyncIn').value} имп, зона просвета ${$('floorIn').value}…${$('ceilIn').value} мм · сохранено`, 'ok'); },
  async vacPolarity() { await api('vac_polarity', {low: $('vacLowChk').checked}); toast($('vacLowChk').checked ? 'Реле включается низким уровнем' : 'Реле включается высоким уровнем', 'ok'); },
  async sagToggle() { const on = !ST.sag_on; await api('sag', {on, save: true}); toast(on ? 'Карта просадки включена' : 'Карта просадки выключена', 'ok'); },
  async sensorsReinit() { await api('imu_reinit', {}); await api('tof_reinit', {}); toast('Датчики переподняты', 'ok'); },
  async imuZero() { await api('imu_zero', {}); toast('Текущий наклон платформы принят за ноль', 'ok'); },
  async tofZero() { const mm = $('tofNowIn').value; await api('tof_zero', {mm}); toast(`Просвет привязан: сейчас под платформой ${mm} мм`, 'ok'); },
  async speedCtl(feed, ramp) { $('feedCtl').value = feed; $('rampCtl').value = ramp; await A.speedCtlApply(); },
  async speedCtlApply() { await api('speed', {feed: $('feedCtl').value, ramp: $('rampCtl').value, save: true}); toast(`Ход: ${$('feedCtl').value} мм/с, разгон ${$('rampCtl').value} мс · сохранено`, 'ok'); },
  async fixNow() { await api('fix', {}); toast('Подгон по энкодерам запущен', 'ok'); },
  async speedPreset(feed, ramp) { $('feedIn').value = feed; $('rampIn').value = ramp; await A.speedApply(); },
  async speedApply() { await api('speed', {feed: $('feedIn').value, value: $('speedIn').value, ramp: $('rampIn').value, save: true}); toast(`Скорость ${$('feedIn').value} мм/с, разгон ${$('rampIn').value} мс, потолок ${$('speedIn').value} об/мин · сохранено`, 'ok'); },
  async tolApply() { await api('set_verify', {on: $('verifyChk').checked, err_limit: $('tolRange').value}); toast('Допуск применён', 'ok'); },
  async saveCfg() { await api('save'); toast('Параметры сохранены в память платы', 'ok'); },
  async release() { await api('release'); toast('Защита от заклинивания снята'); },
  // лог
  clearLog() { LOG.length = 0; renderLog(); },
  async sendCmd() { const v = $('cmdIn').value.trim(); if (!v) return; await api('send_raw', {line: v}); $('cmdIn').value = ''; },
  async quickCmd(t) { await api('send_raw', {line: JSON.stringify({type: t})}); },
  renderLog, calPreview: debounce(async () => { if (!(CAL.top && CAL.bottom) || !$('dist').value) return; try { CAL = await api('cal_compute', {distance: $('dist').value, z_bottom_abs: $('zabs').value}); renderCal(); } catch (e) { $('calOut').textContent = '⚠ ' + e.message; } }, 400),
  wsPreview, tolInput,
  confInput: debounce(() => { $('confV').textContent = (+$('confRange').value).toFixed(2); api('vision_conf', {conf: $('confRange').value, cam_h: $('camH').value}).catch(() => {}); }, 300),
  pickParams: debounce(async () => { try { const r = await api('pick_params', {z_approach: $('zApp').value, z_pick: $('zPick').value, drop_x: $('dropX').value, drop_y: $('dropY').value, xy_limit: $('xyLim').value, min_conf: $('minConf').value, use_vacuum: $('vacChk').checked, firmware_cycle: $('fwCycleChk').checked, align_before_pick: $('alignChk').checked}); PICK = r.pick; AUTO = r.auto; $('pickHint').className = 'hint'; $('pickHint').textContent = 'Параметры применены. Z захвата больше Z подлёта (меньше Z = выше).'; renderState(); } catch (e) { $('pickHint').className = 'hint crit'; $('pickHint').textContent = e.message; } }, 500),
};
function wsPreview() { const x = +$('wx').value || 350, y = +$('wy').value || 350; $('miniBox').setAttribute('x', -x); $('miniBox').setAttribute('y', -y); $('miniBox').setAttribute('width', 2 * x); $('miniBox').setAttribute('height', 2 * y); $('miniT').textContent = `±${x}/${y} · Z ${$('wzmin').value}…${$('wzmax').value}`; }
function tolInput(el) { $('tolV').textContent = el.value; $('tolD').textContent = (el.value / (ST.steps_per_deg || 8.8888)).toFixed(2); }
function refreshPorts() { A.refreshPorts().catch(() => {}); }

/* ───────── привязка событий ───────── */
function parseArgs(str) { str = str.trim(); if (!str) return []; return JSON.parse('[' + str.replace(/'/g, '"') + ']'); }
document.addEventListener('click', e => {
  const el = e.target.closest('[data-act]'); if (!el || el.disabled) return;
  const m = el.dataset.act.match(/^(\w+)\((.*)\)$/); if (!m) return;
  const fn = A[m[1]]; if (!fn) { console.warn('нет действия', m[1]); return; }
  Promise.resolve().then(() => fn(...parseArgs(m[2]))).catch(err => console.debug(err));
});
document.addEventListener('input', e => { const el = e.target.closest('[data-in]'); if (!el) return; const fn = A[el.dataset.in]; if (fn) fn(el); });
document.addEventListener('change', e => {
  if (e.target === $('verifyChk')) api('set_verify', {on: e.target.checked}).catch(() => {});
  if (e.target === $('fixChk')) api('set_verify', {autofix: e.target.checked}).then(() => toast(e.target.checked ? 'Авто-подгон включён: промах после движения докручивается, поза при отпущенных моторах принимается сама' : 'Авто-подгон выключен — только предупреждения', e.target.checked ? 'ok' : 'warn')).catch(() => {});
  if (e.target === $('followChk')) { followBase = e.target.checked ? [1, 2, 3].map(i => +$('e' + i).textContent || 0) : null; api('cal_follow', {on: e.target.checked}).catch(() => {}); if (!e.target.checked) ['d1', 'd2', 'd3'].forEach(i => $(i).textContent = ''); }
  if (e.target === $('fwCycleChk') || e.target === $('vacChk') || e.target === $('alignChk')) A.pickParams();
  if (e.target === $('hdAutoChk')) A.handAuto(e.target.checked);
  if (e.target === $('hdDet') || e.target === $('hdModel')) A.handDetector();
  if (e.target === $('hdAction') && $('hdAutoChk').checked) A.handAuto(true);
  if (e.target === $('ccMirror')) api('cam_cal_mirror', {on: e.target.checked}).catch(() => {});
  if (e.target === $('vacLowChk')) A.vacPolarity().catch(() => {});
});
$('nav').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; document.querySelectorAll('#nav button').forEach(x => x.removeAttribute('aria-current')); b.setAttribute('aria-current', 'page'); document.querySelectorAll('.screen').forEach(s => s.classList.toggle('on', s.id === 's-' + b.dataset.s)); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') { e.preventDefault(); A.stop(); return; }      // СТОП работает из любого поля
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName) || e.target.isContentEditable) return;
  const m = {'1': 'control', '2': 'cal', '3': 'vision', '4': 'settings', '5': 'log'}[e.key]; if (m) { document.querySelector(`#nav [data-s="${m}"]`).click(); return; }
  if (!$('s-control').classList.contains('on') || !ST.synced) return;
  const j = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1]}[e.key];
  if (j) { e.preventDefault(); jog(...j); } if (e.key === 'PageUp') { e.preventDefault(); jogZ(-1); } if (e.key === 'PageDown') { e.preventDefault(); jogZ(1); }
});
function jog(dx, dy) { target = [ST.x + dx * step, ST.y + dy * step]; api('nudge', {dx: dx * step, dy: dy * step}).catch(() => { target = null; }); }
function jogZ(s) { api('nudge', {dz: s * step}).catch(() => {}); }
$('pad').addEventListener('click', e => { const b = e.target.closest('button'); if (!b || b.disabled) return; if (b.dataset.j) { const [dx, dy] = b.dataset.j.split(',').map(Number); jog(dx, dy); } if (b.dataset.z) jogZ(+b.dataset.z); });
$('stepChips').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; [...$('stepChips').children].forEach(x => x.setAttribute('aria-pressed', x === b)); step = +b.textContent; });
$('calStep').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; [...$('calStep').children].forEach(x => x.setAttribute('aria-pressed', x === b)); calStepN = +b.textContent; });
$('modelChips').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; [...$('modelChips').children].forEach(x => x.setAttribute('aria-pressed', x === b)); if (VIS.on) toast('Модель применится при следующем запуске зрения'); });
$('devChips').addEventListener('click', e => { const b = e.target.closest('button'); if (!b || b.disabled) return; [...$('devChips').children].forEach(x => x.setAttribute('aria-pressed', x === b)); api('vision_device', {key: b.dataset.dev}).catch(() => {}); });
$('seg').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; api('auto_mode', {mode: b.dataset.m}).catch(() => {}); });
$('signs').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; const dirs = [...(ST.motor_dir || [-1, -1, -1])]; const i = +b.dataset.m; dirs[i] *= -1; api('dirs', {dirs, save: true}).then(() => toast(`Мотор ${i + 1}: знак ${dirs[i] > 0 ? '+1' : '−1'} · сохранено · нужен SetPos`, 'warn')).catch(() => {}); });
$('logFilter').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; [...$('logFilter').children].forEach(x => x.setAttribute('aria-pressed', x === b)); logFilter = b.textContent; renderLog(); });
$('cmdIn').addEventListener('keydown', e => { if (e.key === 'Enter') A.sendCmd(); });

connectEvents();
