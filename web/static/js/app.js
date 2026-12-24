let selectedSymbol = 'BTC/USDT';
let selectedTF = '15m';
let currentFilter = 'all';
let allSignals = [];
let currentState = null;
let lastLogLen = 0;
let tvChart = null;
let tvLineSeries = null;
let tvPriceLines = [];
let tvChartKey = '';
let lastCommitteeToastKey = '';

const $ = (id) => document.getElementById(id);

// Safe DOM update helpers to prevent throws on missing elements
const setText = (id, txt) => { const el = $(id); if (el) el.textContent = txt; };
const setClass = (id, cls) => { const el = $(id); if (el) el.className = cls; };
const setAttr = (id, attr, val) => { const el = $(id); if (el) el.setAttribute(attr, val); };
const setStyle = (id, prop, val) => { const el = $(id); if (el) el.style.setProperty(prop, val); };
const setHTML = (id, html) => { const el = $(id); if (el) el.innerHTML = html; };

const COLORS = {
  green: '#4fd58f',
  red: '#ff6c61',
  gold: '#e7b84d',
  cyan: '#65d5ff',
  violet: '#cf9cff',
  ink: '#e7f0e8',
  muted: '#809085',
  grid: 'rgba(255,255,255,0.08)',
  panel: '#101812',
};

const fmt = (n, d = 2) => n != null && !Number.isNaN(Number(n)) ? Number(n).toFixed(d) : '-';
const fmtP = (n) => `${Number(n) >= 0 ? '+' : ''}${fmt(n, 2)}%`;
const fmtD = (n) => `${Number(n) >= 0 ? '+$' : '-$'}${Math.abs(Number(n || 0)).toFixed(2)}`;
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[c]));

function tpProgress(position) {
  const targets = [
    { label: 'TP1', price: position.tp1, done: position.tp1_done },
    { label: 'TP2', price: position.tp2, done: position.tp2_done },
    { label: 'TP3', price: position.tp3 ?? position.tp, done: position.tp3_done },
  ].filter((target) => target.price != null);
  const next = targets.find((target) => !target.done) || targets[targets.length - 1];
  if (!next) return formatPrice(position.tp);
  const done = targets
    .filter((target) => target.done)
    .map((target) => `${target.label} done`)
    .join(' / ');
  return `${next.label} ${formatPrice(next.price)}${done ? `<br><small>${done}</small>` : ''}`;
}
document.addEventListener('DOMContentLoaded', () => {
  const strategyForm = $('strategy-form');
  if (strategyForm) strategyForm.addEventListener('submit', submitStrategy);
  initPanelMaximize();
  updateClock();
  setInterval(updateClock, 1000);
  poll();
  setInterval(poll, 2500);
  window.addEventListener('resize', () => {
    if (currentState) {
      if (tvChart) {
        const chartNode = $('mainChart');
        if (chartNode) {
          tvChart.resize(Math.max(1, chartNode.clientWidth), Math.max(1, chartNode.clientHeight));
        }
      }
      drawSelectedChart();
      drawEquityChart(currentState);
    }
  });
});

// Any dock card or right-rail section can be opened full-screen: small
// panels stay compact in the grid, but their content is one click away
// from being fully readable. Esc or the backdrop closes.
function initPanelMaximize() {
  const panels = document.querySelectorAll('.hud-dock-card, .hud-right .rail-section');
  if (!panels.length) return;
  const backdrop = document.createElement('div');
  backdrop.className = 'panel-backdrop';
  backdrop.hidden = true;
  document.body.appendChild(backdrop);

  const closeAll = () => {
    document.querySelectorAll('.is-maximized').forEach((p) => p.classList.remove('is-maximized'));
    backdrop.hidden = true;
    window.dispatchEvent(new Event('resize'));
  };
  backdrop.addEventListener('click', closeAll);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeAll();
  });

  panels.forEach((panel) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'panel-max-btn';
    btn.title = 'Expand panel (Esc to close)';
    btn.setAttribute('aria-label', 'Expand panel');
    btn.textContent = '⤢';
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const wasOpen = panel.classList.contains('is-maximized');
      closeAll();
      if (!wasOpen) {
        panel.classList.add('is-maximized');
        backdrop.hidden = false;
      }
      window.dispatchEvent(new Event('resize'));
    });
    const head = panel.querySelector('.panel-head, .rail-head');
    if (head) {
      head.appendChild(btn);
    } else {
      btn.classList.add('floating');
      panel.appendChild(btn);
    }
  });
}

async function poll() {
  try {
    const response = await fetch('/api/state');
    const state = await response.json();
    updateAll(state);
  } catch (error) {
    setText('status-text', 'Disconnected');
    setClass('status-pill', 'status-pill');
  }
}

function updateAll(state) {
  currentState = state;
  allSignals = state.signals || [];
  if (!allSignals.some((signal) => signal.symbol === selectedSymbol) && allSignals[0]) {
    selectedSymbol = allSignals[0].symbol;
  }

  updateTopBar(state);
  updateLiveBanner(state);
  updateCriticalAlerts(state);
  updateLossStreak(state);
  updateDataHealth(state);
  updateScanner(state);
  updateChartAndIndicators();
  updateCharacters(state);
  updateFearGreed(state);
  updateNews(state);
  updateLogs(state);
  updatePositions(state);
  updateHistory(state);
  updateStrategy(state);
  updateRaven(state);
  updateAiCouncilWindow(state);
  updateCouncilBoard(state);
  drawEquityChart(state);
}

function updateClock() {
  setText('clock', new Date().toLocaleTimeString('ru-RU', { hour12: false }));
}

function updateTopBar(state) {
  const status = state.system_status;
  setText('status-text', status === 'scanning'
    ? `Scanning ${state.scan_progress?.current || 'market'}`
    : 'Live office');
  setClass('status-pill', `status-pill ${status === 'scanning' ? 'scanning' : 'idle'}`);
  setText('scan-label', `Scan #${state.scan_count || 0}`);
  setText('current-scan-sym', state.scan_progress?.current || '-');
  setText('scan-progress-text', `${state.scan_progress?.index || 0}/${state.scan_progress?.total || 12}`);

  const balance = Number(state.balance || 10000);
  const balEl = $('hdr-balance');
  if (balEl) {
    balEl.textContent = `$${balance.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    balEl.className = balance >= 10000 ? 'positive' : 'negative';
  }

  const pnl = Number(state.total_pnl || 0);
  const pnlEl = $('hdr-pnl');
  if (pnlEl) {
    pnlEl.textContent = fmtD(pnl);
    pnlEl.className = pnl >= 0 ? 'positive' : 'negative';
  }

  setText('hdr-winrate', state.win_rate != null ? `${Number(state.win_rate).toFixed(1)}%` : '-');
  const freeMargin = state.margin?.free;
  setText('hdr-margin', freeMargin != null
    ? `$${Number(freeMargin).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : '-');
  setText('hdr-open', (state.open_positions || []).length);
}

function updateLiveBanner(state) {
  const banner = $('live-banner');
  if (!banner) return;
  banner.hidden = !state.live_trading;
  if (!state.live_trading) return;

  const pauseBtn = $('live-pause-btn');
  const paused = !!state.live_paused;
  setText('live-banner-text', paused
    ? 'LIVE — REAL MONEY (BYBIT) — PAUSED'
    : 'LIVE — REAL MONEY (BYBIT)');
  if (pauseBtn) {
    pauseBtn.textContent = paused ? 'Resume' : 'Pause';
    pauseBtn.className = `live-pause-btn${paused ? ' paused' : ''}`;
  }
}

async function toggleLivePause() {
  const paused = currentState?.live_paused;
  try {
    await fetch('/api/live/pause', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paused: !paused }),
    });
    poll();
  } catch (error) {
    console.warn('[Live] Pause toggle failed:', error);
  }
}

function updateCriticalAlerts(state) {
  const banner = $('critical-alerts-banner');
  if (!banner) return;
  const alerts = state.critical_alerts || [];
  if (!alerts.length) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  banner.innerHTML = alerts.slice(-5).reverse().map((alert) => `
    <div class="critical-alert-item">
      <span class="ts">${esc(alert.ts)}</span>
      <span>🚨 ${esc(alert.message)}</span>
    </div>
  `).join('');
}

function updateLossStreak(state) {
  const banner = $('loss-streak-banner');
  if (!banner) return;
  const guard = state.desk_loss_guard || state.raven?.desk_loss_guard || {};
  const streak = state.loss_streak;
  if (guard.active) {
    const review = guard.review || {};
    const notes = review.notes || [];
    banner.hidden = false;
    banner.innerHTML = `
      <div class="streak-head">⛔ New entries paused: ${esc(review.summary || 'consecutive stop-like losses')}</div>
      ${notes.slice(0, 4).map((note) => `<div class="loss-streak-item"><span>${esc(note)}</span></div>`).join('')}
      <div class="loss-streak-item">
        <span class="tag">trades: ${(guard.evidence_trade_ids || []).map(esc).join(', ')}</span>
        <button class="live-pause-btn paused" type="button" onclick="resumeLossGuard()">Resume entries</button>
      </div>
    `;
    return;
  }
  if (!streak || !streak.trades || !streak.trades.length) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  const notes = [];
  if (streak.common_regime) notes.push(`regime: ${esc(streak.common_regime)}`);
  if (streak.common_close_reason) notes.push(`reason: ${esc(streak.common_close_reason)}`);
  if (streak.contra_trend_count) notes.push(`against trend: ${streak.contra_trend_count}`);
  banner.innerHTML = `
    <div class="streak-head">⚠️ ${streak.streak_len} consecutive losing trades (${fmtD(streak.total_pnl)})${notes.length ? ' -- ' + notes.join(', ') : ''}</div>
    ${streak.trades.map((t) => `
      <div class="loss-streak-item">
        <span class="tag">#${t.id}</span>
        <span>${esc(t.symbol)} / ${esc(t.playbook || '-')}</span>
        <span class="tag">${esc(t.action)} @ ${esc(t.regime || '?')}${t.contra_trend ? ' ⚡against trend' : ''}</span>
        <span class="tag">${esc(t.close_reason || '-')}</span>
        <span>${fmtD(t.pnl)}</span>
        ${t.mood_at_entry ? `<span class="tag">mood: ${esc(t.mood_at_entry)}</span>` : ''}
      </div>
    `).join('')}
  `;
}

async function resumeLossGuard() {
  try {
    await fetch('/api/loss-guard/resume', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ resume: true }),
    });
    poll();
  } catch (error) {
    console.warn('[Raven] Loss guard resume failed:', error);
  }
}

function updateDataHealth(state) {
  const health = state.data_health || {};
  const banner = $('data-banner');
  if (!banner) return;
  const stale = health.stale_symbols || [];

  if (health.mode === 'mock') {
    banner.hidden = false;
    banner.className = 'data-banner mock';
    banner.textContent = 'MOCK MODE — all data is generated and does not represent the market';
  } else if (stale.length) {
    banner.hidden = false;
    banner.className = 'data-banner stale';
    banner.textContent = `No fresh data: ${stale.map((s) => s.replace('/USDT', '')).join(', ')} — analysis is paused for these symbols`;
  } else {
    banner.hidden = true;
  }
}

function updateScanner(state) {
  const filtered = getFilteredSignals();
  const activeSignals = filtered.filter((signal) => signal.action !== 'hold').length;
  setText('signal-count', `${activeSignals} signals`);

  const tapeEl = $('scanner-tape');
  if (tapeEl) {
    tapeEl.innerHTML = allSignals.slice(0, 12).map((signal) => {
      const short = signal.symbol.replace('/USDT', '');
      const action = signal.action || 'hold';
      return `<button class="ticker-chip ${esc(action)}" type="button" onclick="selectSymbol('${esc(signal.symbol)}')">
        <strong>${esc(short)}</strong>
        <span>${fmtP(signal.change_24h || 0)}</span>
      </button>`;
    }).join('');
  }

  const tbody = $('scanner-tbody');
  if (!tbody) return;
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty-msg">Scanner is gathering data...</td></tr>';
    return;
  }

  tbody.innerHTML = filtered.map((signal) => {
    const scores = signal.scores || {};
    const rsi = signal.indicators?.['1h']?.rsi;
    const selected = signal.symbol === selectedSymbol ? ' selected' : '';
    const staleCls = signal.stale ? ' stale-row' : '';
    const change = Number(signal.change_24h || 0);
    return `<tr class="${selected}${staleCls}" tabindex="0" onclick="selectSymbol('${esc(signal.symbol)}')">
      <td>
        <div class="pair-cell">
          <span class="pair-name">${esc(signal.symbol)}</span>
          <span class="pair-vol">${formatVol(signal.volume_24h)}</span>
        </div>
      </td>
      <td>${formatPrice(signal.price)}</td>
      <td class="${change >= 0 ? 'positive' : 'negative'}">${fmtP(change)}</td>
      <td>${scorePill(scores['4h'])}</td>
      <td>${scorePill(scores['1h'])}</td>
      <td>${scorePill(scores['15m'])}</td>
      <td class="${Number(rsi) < 30 ? 'positive' : Number(rsi) > 70 ? 'negative' : ''}">${rsi != null ? fmt(rsi, 1) : '-'}</td>
      <td>${signal.stale ? '<span class="action-pill stale">STALE</span>' : actionPill(signal.action, signal.mtf_confluence)}</td>
    </tr>`;
  }).join('');
}

function getFilteredSignals() {
  return allSignals.filter((signal) => {
    if (currentFilter === 'all') return true;
    if (currentFilter === 'buy') return signal.action === 'buy';
    if (currentFilter === 'sell') return signal.action === 'sell';
    if (currentFilter === 'confluence') return signal.mtf_confluence || signal.strategy_match;
    return true;
  });
}

function updateChartAndIndicators() {
  const signal = selectedSignal();
  const mainChart = $('mainChart');
  if (!signal) {
    if (mainChart) drawHudChart(mainChart, [], { label: 'WAITING FOR DATA', color: COLORS.cyan });
    return;
  }

  setText('chart-symbol-label', `${signal.symbol} - ${selectedTF}`);
  drawSelectedChart();

  const indicators = signal.indicators?.[selectedTF] || {};
  const chart = signal.chart?.[selectedTF] || {};
  const macd = indicators.macd;
  const bb = indicators.bollinger;
  const stoch = indicators.stochastic;

  setChip('ind-rsi', `RSI: ${indicators.rsi != null ? fmt(indicators.rsi, 1) : '-'}`,
    indicators.rsi < 30 ? 'bullish' : indicators.rsi > 70 ? 'bearish' : '');
  setChip('ind-macd', `MACD: ${macd?.signal_label || '-'}`,
    macd?.signal_label === 'bullish' || macd?.signal_label === 'zero_cross_up' ? 'bullish'
      : macd?.signal_label === 'bearish' || macd?.signal_label === 'zero_cross_down' ? 'bearish' : '');
  setChip('ind-bb', `BB: ${bb?.signal || '-'}`,
    bb?.signal === 'at_lower_band' ? 'bullish' : bb?.signal === 'at_upper_band' ? 'bearish' : '');
  setChip('ind-stoch', `Stoch: ${stoch ? `${fmt(stoch.k, 1)} / ${stoch.signal}` : '-'}`,
    stoch?.signal === 'oversold' || stoch?.signal === 'bullish_cross' ? 'bullish'
      : stoch?.signal === 'overbought' || stoch?.signal === 'bearish_cross' ? 'bearish' : '');
  setChip('ind-atr', `ATR: ${indicators.atr != null ? fmt(indicators.atr, 4) : '-'}`, '');
  setChip('ind-ema', chart.cross && chart.cross !== 'none'
    ? chart.cross.replace('_', ' ').toUpperCase()
    : `Breakout: ${chart.breakout || 'none'}`, '');
}

function drawSelectedChart() {
  const signal = selectedSignal();
  const series = signal?.series?.[selectedTF] || [];
  const score = Number(signal?.scores?.[selectedTF] || signal?.decision?.composite_score || 0);
  const mainChart = $('mainChart');
  if (!mainChart) return;
  drawHudChart(mainChart, series, {
    label: `${selectedSymbol} ${selectedTF}`,
    color: score < -0.1 ? COLORS.red : score > 0.1 ? COLORS.green : COLORS.cyan,
    fill: true,
    levels: activeTradeLevels(signal),
  });
}

function updateCharacters(state) {
  const signal = selectedSignal();
  const action = signal?.action || 'hold';
  const symbol = signal?.symbol || selectedSymbol;
  const price = signal?.price ? formatPrice(signal.price) : '-';
  const confidence = signal?.confidence != null ? Math.round(Number(signal.confidence) * 100) : 0;
  const indicators = signal?.indicators?.[selectedTF] || {};
  const macdLabel = indicators.macd?.signal_label || 'neutral';
  const strategy = state.strategy || {};
  const fear = state.fear_greed || {};
  const openCount = (state.open_positions || []).length;

  setText('office-board-title', `${symbol} ${price} - confidence ${confidence}%`);
  const decisionEl = $('decision-chip');
  if (decisionEl) {
    decisionEl.textContent = action.toUpperCase();
    const decisionTone = action === 'buy' ? 'is-long' : action === 'sell' ? 'is-short' : 'is-hold';
    decisionEl.className = `decision-chip ${action} ${decisionTone}`;
  }
  setText('market-mode-value', state.system_status === 'scanning' ? 'SCANNING' : 'STANDBY');
  setText('consensus-value', `${confidence}%`);

  const direkLine = action === 'buy'
    ? 'Take it only after Barry approves.'
    : action === 'sell'
      ? 'Short is allowed if it passes risk checks.'
      : 'Waiting for team alignment.';
  const iglLine = `RSI ${indicators.rsi != null ? fmt(indicators.rsi, 1) : '-'}, MACD ${macdLabel}.`;
  const marginFreeText = state.margin?.free != null ? fmtD(state.margin.free).replace('+', '') : null;
  const barriLine = openCount
    ? `${openCount}/3 positions.${marginFreeText ? ` Free margin ${marginFreeText}.` : ''}`
    : 'Drawdown is limited; trades go through the risk filter.';
  const sovunLine = trimLine(state.news_report?.top_headline || 'Not enough news yet.', 92);
  const psikhLine = [fear.line || 'The crowd is neutral.', state.crowd_chatter?.line]
    .filter(Boolean).join(' ');
  const flashLine = strategy.last_match
    ? `Match ${strategy.last_match.symbol}: ${String(strategy.action || 'buy').toUpperCase()}.`
    : strategy.message || 'Ready for a strategy.';
  setText('direk-line', direkLine);
  setText('igl-line', iglLine);
  setText('barri-line', barriLine);
  setText('sovun-line', sovunLine);
  setText('psikh-line', psikhLine);
  setText('flash-line', flashLine);

  setText('sovun-badge', (state.news_report?.impact || 'neutral').replace('_', ' '));
  setText('psikh-badge', fear.label || 'Neutral');

  const openPositions = state.open_positions || [];
  const marginFree = Number(state.margin?.free ?? state.balance ?? 10000);
  const marginBase = Number(state.balance || 10000);
  const barriRisk = openPositions.length >= 3 || (marginBase > 0 && marginFree / marginBase < 0.15);

  setAgentMood('agent-direk', action === 'hold' ? 'active' : 'trade');
  setAgentMood('agent-igl', state.system_status === 'scanning' ? 'active' : '');
  setAgentMood('agent-barri', barriRisk ? 'risk' : (openPositions.length ? 'active' : ''));
  setAgentMood('agent-flash', signal?.strategy_match ? 'trade' : strategy.status === 'active' ? 'active' : '');
  setAgentMood('agent-sovun', state.news_report?.impact === 'panic' ? 'alert' : '');
  setAgentMood('agent-psikh', Number(fear.value || 50) < 25 || Number(fear.value || 50) > 80 ? 'alert' : '');

  // Feed the 3D office (module may still be loading on first polls)
  if (window.Office3D) {
    const closed = state.closed_trades || [];
    const lastClosed = closed.length
      ? closed.reduce((a, b) => (Number(b.id || 0) > Number(a.id || 0) ? b : a))
      : null;
    window.Office3D.update({
      board: { symbol, price, action, confidence },
      scanning: state.system_status === 'scanning',
      barriRisk,
      newsImpact: state.news_report?.impact || 'neutral',
      fearValue: Number(fear.value || 50),
      openCount: openPositions.length,
      closedCount: closed.length,
      lastClosedPnl: lastClosed?.pnl ?? 0,
      lines: {
        direk: direkLine, igl: iglLine, barri: barriLine, sovun: sovunLine,
        psikh: psikhLine, flash: flashLine,
        voron: document.getElementById('voron-line')?.textContent || '',
      },
    });
  }
}

function updateFearGreed(state) {
  const fear = state.fear_greed || { value: 50, label: 'Neutral', line: 'The market is calm.' };
  setStyle('fear-gauge', '--score', String(Number(fear.value || 50)));
  setText('fear-value', fear.value ?? 50);
  setText('fear-label', fear.label || 'Neutral');
  setText('fear-line', fear.line || 'The market is calm.');
}

function updateNews(state) {
  const report = state.news_report || {};
  const council = state.ai_council || {};
  const consensus = council.consensus || null;
  setText('news-impact-badge', (report.impact || 'neutral').replace('_', ' '));
  const sentiment = Number(report.sentiment || report.score || 0);
  const cls = sentiment > 0.1 ? 'pos' : sentiment < -0.1 ? 'neg' : '';
  const headline = report.top_headline || 'The news feed is empty.';
  const councilCls = consensus?.trade_permission === 'stand_down' || consensus?.market_bias === 'bearish'
    ? 'neg'
    : consensus?.market_bias === 'bullish' ? 'pos' : '';
  const councilBlock = consensus ? `
    <div class="news-item ${councilCls}">
      AI Council: ${esc(consensus.market_bias || 'neutral')} / ${esc(consensus.trade_permission || 'cautious')}
      <br>${esc(consensus.summary || '')}
    </div>
  ` : '';
  setHTML('news-block', `<div class="news-item ${cls}">${esc(headline)}</div>${councilBlock}`);
}

function updateLogs(state) {
  const logs = state.logs || [];
  setText('log-count', logs.length);
  if (logs.length === lastLogLen) return;
  lastLogLen = logs.length;

  const consoleEl = $('console');
  if (consoleEl) {
    consoleEl.innerHTML = logs.slice(-80).map((line) => {
      const cls = line.includes('ERROR') ? 'log-err'
        : line.includes('WARN') || line.includes('DENIED') ? 'log-warn'
          : line.includes('TRADE') || line.includes('CLOS') || line.includes('[Flash]') ? 'log-trade' : '';
      return `<span class="${cls}">${esc(line)}</span>`;
    }).join('\n');
    consoleEl.scrollTop = consoleEl.scrollHeight;
  }
}

function updatePositions(state) {
  const positions = state.open_positions || [];
  setText('open-pos-count', positions.length);
  const tbody = $('positions-tbody');
  if (!tbody) return;

  if (!positions.length) {
    tbody.innerHTML = '<tr><td colspan="12" class="empty-msg">No open positions.</td></tr>';
    return;
  }

  tbody.innerHTML = positions.map((position) => {
    const openPnl = Number(position.unrealized_pnl ?? position.pnl ?? 0);
    const lockedPnl = Number(position.locked_pnl ?? position.realized_partial ?? 0);
    const totalPnl = Number(position.total_position_pnl ?? (openPnl + lockedPnl));
    const openPct = Number(position.pnl_pct || 0);
    const totalPct = Number(position.total_position_pnl_pct ?? openPct);
    return `<tr>
      <td>#${position.id}</td>
      <td>${esc(position.symbol)}</td>
      <td class="${position.action === 'buy' ? 'positive' : 'negative'}">${esc(String(position.action || '').toUpperCase())}</td>
      <td>${formatPrice(position.entry_price)}</td>
      <td>${formatPrice(position.current_price || position.entry_price)}</td>
      <td>${fmt(position.leverage, 1)}x</td>
      <td class="negative">${formatPrice(position.sl)}</td>
      <td class="positive">${tpProgress(position)}</td>
      <td class="${openPnl >= 0 ? 'positive' : 'negative'}">${fmtD(openPnl)} (${fmtP(openPct)})</td>
      <td class="${lockedPnl >= 0 ? 'positive' : 'negative'}">${fmtD(lockedPnl)}</td>
      <td class="${totalPnl >= 0 ? 'positive' : 'negative'}">${fmtD(totalPnl)} (${fmtP(totalPct)})</td>
      <td><button class="close-btn" type="button" onclick="closePosition(${Number(position.id)})">Close</button></td>
    </tr>`;
  }).join('');
}

function updateHistory(state) {
  const trades = (state.closed_trades || []).slice().reverse();
  setText('closed-count-badge', `${trades.length} trades`);
  const tbody = $('history-tbody');
  if (!tbody) return;

  if (!trades.length) {
    tbody.innerHTML = '<tr><td colspan="10" class="empty-msg">Trade history is empty.</td></tr>';
    return;
  }

  tbody.innerHTML = trades.slice(0, 50).map((trade) => {
    const pnl = Number(trade.pnl || 0);
    return `<tr>
      <td>#${trade.id}</td>
      <td>${esc(trade.symbol)}</td>
      <td class="${trade.action === 'buy' ? 'positive' : 'negative'}">${esc(String(trade.action || '').toUpperCase())}</td>
      <td>${formatPrice(trade.entry_price)}</td>
      <td>${formatPrice(trade.exit_price)}</td>
      <td>${fmt(trade.leverage, 1)}x</td>
      <td>${esc(String(trade.close_reason || '-').replace('_', ' '))}</td>
      <td class="${pnl >= 0 ? 'positive' : 'negative'}">${fmtD(pnl)}</td>
      <td>${esc(String(trade.opened_at || '-').substring(11, 16))}</td>
      <td>${esc(String(trade.closed_at || '-').substring(11, 16))}</td>
    </tr>`;
  }).join('');
}

function strategyCompact(strategy) {
  const backtest = strategy.backtest ? {
    trades: strategy.backtest.trades,
    profit_factor: strategy.backtest.profit_factor,
    net_pnl: strategy.backtest.net_pnl,
    max_drawdown: strategy.backtest.max_drawdown,
    expectancy_r: strategy.backtest.expectancy_r,
    passed: strategy.backtest.passed,
  } : null;
  return {
    status: strategy.status || 'idle',
    action: strategy.action || 'buy',
    conditions: strategy.conditions || [],
    symbols: (strategy.symbols && strategy.symbols.length) ? strategy.symbols : 'all',
    expires_at: strategy.expires_at,
    max_positions: strategy.max_positions,
    leverage: strategy.requested_leverage,
    stop_loss_pct: strategy.stop_loss_pct,
    take_profit_pct: strategy.take_profit_pct,
    allowed_regimes: strategy.allowed_regimes || [],
    max_hold_hours: strategy.max_hold_hours,
    expected_r: strategy.expected_r,
    entry: strategy.entry_note,
    structural_stop: strategy.structural_stop_note,
    invalidation: strategy.invalidation_note,
    edge_contract: strategy.edge_contract || null,
    backtest_90d: backtest,
    last_match: strategy.last_match,
  };
}

function updateStrategy(state) {
  const strategy = state.strategy || {};
  setText('strategy-message', strategy.message || 'Flash is waiting for a command.');
  setText('strategy-json', JSON.stringify(strategyCompact(strategy), null, 2));
}

async function submitStrategy(event) {
  event.preventDefault();
  const inputEl = $('strategy-input');
  if (!inputEl) return;
  const prompt = inputEl.value.trim();
  if (!prompt) return;

  const button = $('strategy-submit');
  if (button) {
    button.disabled = true;
    button.textContent = 'Parsing...';
  }
  setText('strategy-message', 'Flash is reading the strategy.');

  try {
    const response = await fetch('/api/strategy', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
    });
    const strategy = await response.json();
    setText('strategy-message', strategy.message || 'Strategy updated.');
    setText('strategy-json', JSON.stringify(strategyCompact(strategy), null, 2));
    poll();
  } catch (error) {
    setText('strategy-message', 'Flash could not reach the backend.');
  } finally {
    if (button) {
      button.disabled = false;
      button.textContent = 'Activate';
    }
  }
}

async function closePosition(id) {
  await fetch(`/api/close/${id}`, { method: 'POST' });
  poll();
}

function selectSymbol(symbol) {
  selectedSymbol = symbol;
  if (currentState) updateAll(currentState);
}

function switchTF(tf) {
  selectedTF = tf;
  document.querySelectorAll('.tf-btn').forEach((button) => {
    button.classList.toggle('active', button.textContent === tf);
  });
  if (currentState) updateAll(currentState);
}

function setFilter(filter) {
  currentFilter = filter;
  document.querySelectorAll('.filter-btn').forEach((button) => {
    button.classList.toggle('active', button.getAttribute('onclick')?.includes(`'${filter}'`));
  });
  if (currentState) updateScanner(currentState);
}

function selectedSignal() {
  return allSignals.find((signal) => signal.symbol === selectedSymbol) || allSignals[0] || null;
}

function setChip(id, text, tone) {
  const chip = $(id);
  if (!chip) return;
  chip.textContent = text;
  chip.className = `ind-chip ${tone || ''}`.trim();
}

function setAgentMood(id, mood) {
  const node = $(id);
  if (!node) return;
  node.classList.remove('active', 'alert', 'trade', 'risk');
  if (mood) node.classList.add(mood);
  const status = mood === 'alert' || mood === 'risk'
    ? 'warning'
    : mood === 'trade'
      ? 'approved'
      : mood === 'active'
        ? 'active'
        : node.dataset.agent === 'flash'
          ? 'ready'
          : node.dataset.agent === 'igl' || node.dataset.agent === 'sovun' || node.dataset.agent === 'psikh'
            ? 'scanning'
            : 'waiting';
  node.dataset.status = status;
  const stateEl = node.querySelector('.agent-state');
  if (stateEl) {
    const labels = {
      waiting: 'WAIT',
      scanning: 'SCAN',
      active: 'ACTIVE',
      ready: 'READY',
      warning: 'WARNING',
      approved: 'APPROVED',
    };
    stateEl.innerHTML = `<i></i>${labels[status] || status.toUpperCase()}`;
  }
}

function scorePill(value) {
  const score = Number(value || 0);
  const cls = score > 0.1 ? 'bull' : score < -0.1 ? 'bear' : '';
  return `<span class="score-pill ${cls}">${fmt(score, 2)}</span>`;
}

function actionPill(action = 'hold', confluence = false) {
  const safeAction = ['buy', 'sell', 'hold'].includes(action) ? action : 'hold';
  return `<span class="action-pill ${safeAction}">${safeAction.toUpperCase()}${confluence ? ' *' : ''}</span>`;
}

function formatPrice(price) {
  const p = Number(price);
  if (!p) return '-';
  if (p > 1000) return `$${p.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (p > 1) return `$${fmt(p, 4)}`;
  return `$${fmt(p, 6)}`;
}

function formatVol(volume) {
  const v = Number(volume || 0);
  if (!v) return '-';
  if (v > 1e9) return `$${(v / 1e9).toFixed(1)}B`;
  if (v > 1e6) return `$${(v / 1e6).toFixed(1)}M`;
  return `$${(v / 1e3).toFixed(0)}K`;
}

function trimLine(text, length) {
  const value = String(text || '');
  return value.length > length ? `${value.slice(0, length - 1)}…` : value;
}

function drawEquityChart(state) {
  const equityChart = $('equityChart');
  if (!equityChart) return;
  const values = (state.equity_curve || []).map((point) => Number(point.equity ?? point.balance ?? 0));
  const last = values[values.length - 1] || 10000;
  drawSpark(equityChart, values, {
    label: '',
    color: last >= 10000 ? COLORS.green : COLORS.red,
    grid: false,
  });
}

function activeTradeLevels(signal) {
  const state = currentState || {};
  const symbol = signal?.symbol || selectedSymbol;
  const validations = (state.ai_trade_validations || []).slice().reverse();
  const validation = validations.find((item) => item?.candidate?.symbol === symbol) || validations[0];
  const candidate = validation?.candidate || {};
  const position = (state.open_positions || []).find((item) => item.symbol === symbol);
  return {
    entry: Number(candidate.proposed_entry || position?.entry_price || 0),
    stop: Number(candidate.stop_loss || position?.sl || 0),
    take: Number(candidate.take_profit || position?.tp || position?.tp2 || 0),
  };
}

function normalizeChartSeries(values) {
  const clean = (values || []).map((item, index) => {
    if (typeof item === 'number') {
      return { time: index + 1, value: Number(item) };
    }
    if (Array.isArray(item)) {
      return { time: index + 1, value: Number(item[item.length - 1]) };
    }
    const price = Number(item?.close ?? item?.price ?? item?.value ?? item?.c ?? 0);
    const rawTime = item?.time ?? item?.ts ?? item?.timestamp;
    const time = rawTime ? Math.floor(new Date(rawTime).getTime() / 1000) : index + 1;
    return { time: Number.isFinite(time) ? time : index + 1, value: price };
  }).filter((point) => Number.isFinite(point.value) && point.value > 0);
  return clean.length ? clean : [];
}

function fallbackCanvasFor(container) {
  if (container instanceof HTMLCanvasElement) return container;
  return container?.querySelector?.('canvas') || null;
}

function drawHudChart(container, values, options = {}) {
  const chartData = normalizeChartSeries(values);
  const fallback = fallbackCanvasFor(container);
  const hasLightweight = window.LightweightCharts && container && !(container instanceof HTMLCanvasElement);
  if (!hasLightweight || chartData.length < 2) {
    if (fallback) {
      fallback.style.display = 'block';
      drawSpark(fallback, chartData.map((point) => point.value), options);
    }
    return;
  }

  if (fallback) fallback.style.display = 'none';
  const key = `${selectedSymbol}:${selectedTF}`;
  if (!tvChart || tvChartKey !== key) {
    if (tvChart) {
      tvChart.remove();
      tvChart = null;
      tvLineSeries = null;
      tvPriceLines = [];
    }
    Array.from(container.children).forEach((child) => {
      if (child.id !== 'mainChartCanvas') child.remove();
    });
    tvChart = window.LightweightCharts.createChart(container, {
      width: Math.max(1, container.clientWidth),
      height: Math.max(1, container.clientHeight),
      layout: {
        background: { color: 'transparent' },
        textColor: '#9ab0a2',
        fontFamily: 'JetBrains Mono, Cascadia Mono, Consolas, monospace',
      },
      grid: {
        vertLines: { color: 'rgba(150, 180, 160, 0.08)' },
        horzLines: { color: 'rgba(150, 180, 160, 0.08)' },
      },
      rightPriceScale: { borderColor: 'rgba(150, 180, 160, 0.12)' },
      timeScale: { borderColor: 'rgba(150, 180, 160, 0.12)', visible: false },
      crosshair: { mode: window.LightweightCharts.CrosshairMode.Normal },
    });
    tvLineSeries = tvChart.addAreaSeries({
      lineColor: options.color || COLORS.cyan,
      topColor: 'rgba(101, 213, 255, 0.22)',
      bottomColor: 'rgba(101, 213, 255, 0.02)',
      lineWidth: 2,
    });
    tvChartKey = key;
  }

  tvLineSeries.applyOptions({
    lineColor: options.color || COLORS.cyan,
    topColor: options.color === COLORS.green ? 'rgba(79, 213, 143, 0.22)'
      : options.color === COLORS.red ? 'rgba(255, 108, 97, 0.2)'
        : 'rgba(101, 213, 255, 0.2)',
  });
  tvLineSeries.setData(chartData);
  tvPriceLines.forEach((line) => tvLineSeries.removePriceLine(line));
  tvPriceLines = [];

  const levels = options.levels || {};
  [
    ['ENTRY', levels.entry, COLORS.cyan],
    ['SL', levels.stop, COLORS.red],
    ['TP', levels.take, COLORS.green],
  ].forEach(([title, price, color]) => {
    if (!Number.isFinite(price) || price <= 0) return;
    tvPriceLines.push(tvLineSeries.createPriceLine({
      price,
      color,
      lineWidth: 1,
      lineStyle: window.LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title,
    }));
  });

  tvChart.timeScale().fitContent();
}

function drawSpark(canvas, values, options = {}) {
  if (!canvas) return;
  const box = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.floor(box.width));
  const height = Math.max(1, Math.floor(box.height));
  if (canvas.width !== Math.floor(width * ratio) || canvas.height !== Math.floor(height * ratio)) {
    canvas.width = Math.floor(width * ratio);
    canvas.height = Math.floor(height * ratio);
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = options.background || 'transparent';
  ctx.fillRect(0, 0, width, height);

  if (options.grid !== false) {
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i += 1) {
      const y = (height / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
  }

  const cleanValues = values.map(Number).filter((value) => Number.isFinite(value) && value > 0);
  if (cleanValues.length < 2) {
    ctx.fillStyle = COLORS.muted;
    ctx.font = '12px ui-monospace, Consolas, monospace';
    ctx.fillText(options.label || 'WAITING FOR DATA', 14, Math.max(22, height / 2));
    return;
  }

  const min = Math.min(...cleanValues);
  const max = Math.max(...cleanValues);
  const range = max - min || Math.max(max, 1) * 0.01;
  const pad = Math.max(8, Math.min(18, height * 0.12));
  const xStep = cleanValues.length > 1 ? width / (cleanValues.length - 1) : width;
  const points = cleanValues.map((value, index) => ({
    x: index * xStep,
    y: height - pad - ((value - min) / range) * (height - pad * 2),
  }));

  if (options.fill) {
    const fill = ctx.createLinearGradient(0, 0, 0, height);
    fill.addColorStop(0, `${options.color || COLORS.cyan}55`);
    fill.addColorStop(1, `${options.color || COLORS.cyan}00`);
    ctx.beginPath();
    ctx.moveTo(points[0].x, height - pad);
    points.forEach((point) => ctx.lineTo(point.x, point.y));
    ctx.lineTo(points[points.length - 1].x, height - pad);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
  }

  ctx.strokeStyle = options.color || COLORS.cyan;
  ctx.lineWidth = options.lineWidth || 2;
  ctx.beginPath();
  points.forEach((point, index) => {
    if (index === 0) ctx.moveTo(point.x, point.y);
    else ctx.lineTo(point.x, point.y);
  });
  ctx.stroke();

  const last = cleanValues[cleanValues.length - 1];
  ctx.fillStyle = COLORS.ink;
  ctx.font = width > 260 ? '12px ui-monospace, Consolas, monospace' : '10px ui-monospace, Consolas, monospace';
  if (options.label) {
    ctx.fillText(options.label, 12, 18);
  }
  if (width > 120) {
    const priceText = last > 1000 ? `$${last.toLocaleString('en-US', { maximumFractionDigits: 0 })}` : `$${fmt(last, last > 1 ? 3 : 5)}`;
    ctx.fillText(priceText, Math.max(12, width - 96), height - 12);
  }
}

/* ── Raven ── */
function ravenProposalEffect(proposal, observation) {
  if (proposal.effect) return `<br><small>${esc(proposal.effect)}</small>`;
  if (proposal.kind === 'strategy_hypothesis' || proposal.kind === 'strategy_switch') {
    return '<br><small>Retired: Raven now votes from order book flow instead of hypotheses.</small>';
  }
  if (proposal.kind === 'symbol_exclusion' || proposal.kind === 'review_flag') {
    return '<br><small>Approve = temporary block for this symbol/playbook only; existing positions stay untouched.</small>';
  }
  if (proposal.kind === 'desk_pause_review') {
    return '<br><small>Auto guard: new entries paused until manual resume.</small>';
  }
  return '';
}

function flowReasonText(reason) {
  const map = {
    book_and_flow_support_direction: 'Nearby liquidity and recent fills support the direction.',
    orderbook_supports_direction: 'The order book supports the direction, but trade flow remains moderate.',
    orderflow_against_direction: 'The order book and recent fills materially oppose the direction.',
    orderbook_lean_against_direction: 'The order book leans against entry, so Raven lowers confidence.',
    wide_spread: 'The spread is wide; entry could receive a worse price.',
    mixed_or_neutral_orderflow: 'The order book is mixed, so Raven neither strengthens nor weakens the signal.',
    orderflow_unavailable: 'Order-book data is temporarily unavailable; the signal is unchanged.',
    empty_orderbook: 'The exchange returned an empty order book; the signal is unchanged.',
    orderflow_source_not_configured: 'The order-book source is not configured for this mode.',
  };
  return map[reason] || 'Raven checked the order book and passed a soft vote to the shared filter.';
}

function moneyShort(value) {
  const n = Number(value || 0);
  if (!Number.isFinite(n) || n <= 0) return '-';
  if (n >= 1_000_000) return `$${fmt(n / 1_000_000, 2)}M`;
  if (n >= 1_000) return `$${fmt(n / 1_000, 1)}K`;
  return `$${fmt(n, 0)}`;
}

function updateRaven(state) {
  const raven = state.raven || {};
  const monitor = raven.orderflow_monitor || state.orderflow_monitor || {};
  const health = raven.orderflow_monitor_health || {};
  const lastGate = raven.last_orderflow || state.raven_orderflow_last || {};
  const isLive = Boolean(monitor.enabled && monitor.checked_at);
  const displayFlow = isLive ? monitor : lastGate;
  const metrics = displayFlow.metrics || {};
  const hasFlow = Boolean(displayFlow.checked_at);
  const pressure = isLive ? (monitor.pressure || 'balanced') : 'waiting';
  const status = isLive ? (monitor.status || 'live') : 'waiting';
  const gateDelta = Number(lastGate.confidence_delta || 0);
  const pressureScore = Number(
    isLive ? monitor.pressure_score : lastGate.score || 0
  );
  const bidDepth = Number(metrics.bid_depth_usdt || 0);
  const askDepth = Number(metrics.ask_depth_usdt || 0);
  const depthTotal = bidDepth + askDepth;
  const bidShare = depthTotal > 0 ? Math.max(6, Math.round((bidDepth / depthTotal) * 100)) : 0;
  const askShare = depthTotal > 0 ? Math.max(6, Math.round((askDepth / depthTotal) * 100)) : 0;
  const recentBuy = Number(metrics.recent_buy_usdt || 0);
  const recentSell = Number(metrics.recent_sell_usdt || 0);
  const tapeTotal = recentBuy + recentSell;
  const buyShare = tapeTotal > 0 ? Math.round((recentBuy / tapeTotal) * 100) : 50;
  const sellShare = 100 - buyShare;
  const covered = Number(health.symbols_covered || 0);
  const symbolsTotal = Number(health.symbols_total || 0);
  const verdictClass = isLive
    ? (status === 'error' ? 'caution' : pressure)
    : (lastGate.verdict || 'waiting');

  if (isLive) {
    setText('voron-line', `${monitor.symbol}: ${pressure.toUpperCase()} ${fmt(pressureScore, 2)}`);
    setText('voron-badge', `LIVE ${covered}/${symbolsTotal || '?'}`);
  } else {
    setText('voron-line', 'Connecting to the live Bybit order book...');
    setText('voron-badge', status === 'error' ? 'ERROR' : 'FLOW');
  }

  const agent = $('agent-voron');
  if (agent) {
    agent.dataset.status = isLive && status === 'live' ? 'active' : status === 'error' ? 'alert' : 'waiting';
    setAgentMood('agent-voron', isLive && status === 'live' ? 'trade' : status === 'error' ? 'alert' : '');
  }

  const badge = $('raven-flow-badge');
  if (badge) {
    badge.textContent = isLive ? `LIVE SCAN ${covered}/${symbolsTotal || '?'}` : 'CONNECTING';
    badge.className = `flow-mode-pill ${isLive ? 'live' : 'waiting'}`;
  }
  const verdictEl = $('raven-flow-verdict');
  if (verdictEl) {
    verdictEl.textContent = isLive
      ? (status === 'error' ? 'ERROR' : pressure.toUpperCase())
      : 'WAIT';
    verdictEl.className = `flow-verdict ${verdictClass}`;
  }

  setText('raven-flow-symbol', isLive
    ? `${monitor.symbol} · TICK ${monitor.sequence}`
    : 'Connecting...');
  setText('raven-flow-reason', isLive
    ? `Continuous Bybit scan: order book, spread, and ${moneyShort(tapeTotal)} recent fills. The bot performs a separate strict check before entry.`
    : 'The order-book monitor starts with the live bot and runs independently from trade-signal availability.');
  setText('raven-flow-delta', isLive ? pressure.toUpperCase() : 'WAIT');
  const deltaEl = $('raven-flow-delta');
  if (deltaEl) {
    deltaEl.className = `flow-delta ${
      pressure === 'buy' ? 'positive' : pressure === 'sell' ? 'negative' : ''
    }`;
  }
  setText('raven-confidence-before', isLive ? `BUY ${buyShare}%` : '-');
  setText('raven-confidence-after', isLive ? `SELL ${sellShare}%` : '-');
  const fill = $('raven-confidence-fill');
  if (fill) fill.style.width = `${isLive ? buyShare : 0}%`;

  setText('raven-bid-depth', bidDepth ? moneyShort(bidDepth) : '-');
  setText('raven-ask-depth', askDepth ? moneyShort(askDepth) : '-');
  const bidBar = $('raven-bid-bar');
  const askBar = $('raven-ask-bar');
  if (bidBar) bidBar.style.width = `${bidShare}%`;
  if (askBar) askBar.style.width = `${askShare}%`;

  setText('raven-spread', hasFlow ? `${fmt(metrics.spread_pct, 3)}%` : '-');
  setText('raven-imbalance', hasFlow ? fmt(metrics.book_imbalance, 3) : '-');
  setText('raven-trade-flow', hasFlow ? fmt(metrics.trade_flow, 3) : '-');
  setText('raven-score', hasFlow ? fmt(pressureScore, 3) : '-');

  const log = $('raven-flow-log');
  if (log) {
    const time = hasFlow
      ? `Updated: ${esc(displayFlow.checked_at)} · coverage ${covered}/${symbolsTotal || '?'}.`
      : 'Waiting for the first snapshot.';
    const gate = lastGate.checked_at
      ? `<span>Latest entry gate: ${esc(lastGate.symbol)} ${esc(String(lastGate.action || '').toUpperCase())}, ${esc(lastGate.reason)}, ${esc(lastGate.checked_at)}.</span>`
      : '<span>The trade gate has not run yet because there were no ready candidates.</span>';
    log.innerHTML = `<strong>${time}</strong>${gate}`;
  }
}

async function decideProposal(id, action) {
  try {
    const response = await fetch(`/api/raven/proposals/${id}/decide`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action }),
    });
    const result = await response.json();
    if (result.error) {
      console.warn('[Raven] Decide error:', result.error);
    }
    poll();
  } catch (error) {
    console.warn('[Raven] Decide fetch failed:', error);
  }
}

async function runRavenNow() {
  const btn = $('raven-run-btn');
  const metaEl = $('raven-meta');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Running...';
  }
  if (metaEl) metaEl.innerHTML = '<span>⏳ RAVEN is analyzing the market...</span>';
  try {
    const res = await fetch('/api/raven/run_now', { method: 'POST' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    setText('voron-line', 'Analysis completed.');
    poll();
  } catch (error) {
    console.warn('[Raven] Run now fetch failed:', error);
    if (metaEl) metaEl.innerHTML = '<span style="color:var(--red)">❌ Start failed — server unavailable</span>';
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Run';
    }
  }
}

function updateCouncilBoard(state) {
  const board = $('council-board');
  if (!board) return;
  const validations = (state.ai_trade_validations || []).slice(-4).reverse();
  const council = state.ai_council || {};
  const consensus = council.consensus || null;
  if (!validations.length) {
    board.innerHTML = `
      <div class="council-empty">
        ${consensus
          ? `Daily council: ${esc(consensus.market_bias)} / ${esc(consensus.trade_permission)}`
          : 'The council is waiting for a trade signal.'}
      </div>
    `;
    return;
  }

  board.innerHTML = validations.map((item) => {
    const candidate = item.candidate || {};
    const verdict = item.verdict || {};
    const status = String(item.status || 'pending');
    const votes = item.votes || [];
    const statusCls = ['approved', 'executed'].includes(status) ? 'ok'
      : ['rejected', 'reject', 'blocked', 'expired', 'not_executed'].includes(status) ? 'bad'
        : status === 'pivot' ? 'pivot' : 'wait';
    const discussion = (verdict.discussion || []).slice(0, 3);
    return `
      <article class="council-card ${statusCls}">
        <div class="council-card-head">
          <strong>${esc(candidate.symbol || '-')} ${esc(String(candidate.action || '').toUpperCase())}</strong>
          <span>${esc(status)}</span>
        </div>
        <div class="council-line">
          Entry ${formatPrice(candidate.proposed_entry)} / SL ${formatPrice(candidate.stop_loss)} / TP ${formatPrice(candidate.take_profit)}
        </div>
        <div class="council-verdict">
          ${esc(verdict.decision || 'WAIT')} ${verdict.reason ? `- ${esc(verdict.reason)}` : ''}
        </div>
        ${discussion.map((line) => `<div class="council-vote">${esc(line)}</div>`).join('')}
        ${votes.length && !discussion.length ? votes.slice(0, 3).map((vote) => `
          <div class="council-vote">${esc(vote.persona)}: ${esc(vote.verdict)} - ${esc(vote.reason)}</div>
        `).join('') : ''}
      </article>
    `;
  }).join('');
}

function statusTone(value) {
  const text = String(value || '').toLowerCase();
  if (['approve', 'approved', 'executed', 'normal', 'bullish'].includes(text)) return 'ok';
  if (['reject', 'rejected', 'blocked', 'expired', 'not_executed', 'stand_down', 'bearish', 'risk_off', 'error'].includes(text)) return 'bad';
  if (['pivot', 'cautious', 'partial'].includes(text)) return 'warn';
  return 'wait';
}

function updateAiConfidenceWidget(council, validations) {
  const latestVerdict = validations[0]?.verdict || {};
  const consensus = council.consensus || {};
  const value = latestVerdict.confidence != null
    ? Number(latestVerdict.confidence)
    : consensus.agreement != null
      ? Number(consensus.agreement)
      : 0;
  const pct = Math.max(0, Math.min(100, Math.round(value * 100)));
  setStyle('ai-confidence-gauge', '--score', String(pct));
  setText('ai-confidence-value', `${pct}%`);
  setText('ai-confidence-label', latestVerdict.decision || consensus.trade_permission || 'WAIT');
}

function showCommitteeToast(item) {
  const toast = $('committee-toast');
  if (!toast || !item) return;
  const verdict = item.verdict || {};
  const candidate = item.candidate || {};
  const decision = verdict.decision || item.status || '';
  if (!decision || String(decision).toUpperCase() === 'WAIT') return;
  const key = `${item.candidate_id || candidate.id || candidate.symbol || 'candidate'}:${decision}:${item.status || ''}`;
  if (key === lastCommitteeToastKey) return;
  lastCommitteeToastKey = key;
  const title = `${String(decision).toUpperCase()} ${candidate.symbol || ''} ${String(candidate.action || '').toUpperCase()}`.trim();
  setText('committee-toast-title', title || 'AI VERDICT');
  setText('committee-toast-text', verdict.reason || item.close_reason || 'The council made a decision.');
  toast.className = `committee-toast ${statusTone(decision)}`;
  toast.hidden = false;
  window.clearTimeout(showCommitteeToast._timer);
  showCommitteeToast._timer = window.setTimeout(() => {
    toast.hidden = true;
  }, 5200);
}

function updateAiCouncilWindow(state) {
  const panel = $('ai-council-window');
  if (!panel) return;

  const council = state.ai_council || {};
  const raven = state.raven || {};
  const llm = raven.llm || {};
  const validations = (state.ai_trade_validations || []).slice(-3).reverse();
  const votes = council.votes || [];
  const failures = council.seat_failures || [];
  const consensus = council.consensus || null;
  const requested = council.models_requested || [];
  const candidates = council.model_candidates || requested;
  const used = council.models_used || [];
  const error = council.error || '';
  const enabled = Boolean(error)
    || (council.enabled !== false && (llm.enabled || requested.length || votes.length || validations.length));
  updateAiConfidenceWidget(council, validations);
  if (validations[0]) showCommitteeToast(validations[0]);

  const statusText = error ? 'ERROR'
    : !enabled ? 'OFF'
      : validations.length ? String(validations[0].status || 'CHECK').toUpperCase()
        : consensus ? String(consensus.trade_permission || 'READY').toUpperCase()
          : votes.length ? 'PARTIAL' : 'WAIT';
  const statusEl = $('ai-council-status');
  if (statusEl) {
    statusEl.textContent = statusText;
    statusEl.className = statusTone(error ? 'error' : statusText);
  }

  const summary = consensus
    ? `${esc(consensus.market_bias || 'neutral')} / ${esc(consensus.trade_permission || 'cautious')}`
    : error
      ? `Error: ${esc(error)}`
      : enabled
        ? 'Enabled, waiting for a trade candidate'
        : 'OpenRouter/LLM disabled';

  const modelLine = requested.length
    ? `${used.length}/${requested.length} seats responded · reserve ${Math.max(0, candidates.length - requested.length)}`
    : llm.enabled
      ? `LLM ${llm.calls_today ?? 0}/${llm.daily_limit_hint ?? '-'}`
      : 'no active models';
  const healthLine = llm.account_blocked
    ? `Account temporarily blocked: ${esc(llm.account_block_reason || 'rate/budget')}`
    : (llm.circuit_tripped || []).length
      ? `Cooling-down models: ${(llm.circuit_tripped || []).slice(0, 3).map(esc).join(', ')}`
      : '';

  const agentRows = votes.length ? votes.slice(0, 5).map((vote) => {
    const verdict = vote.verdict || vote.trade_permission || vote.market_bias || 'watch';
    const line = vote.thesis || vote.reason || vote.invalidation || 'Response without a thesis.';
    const tone = statusTone(vote.verdict || vote.trade_permission || vote.market_bias);
    return `
      <div class="ai-agent-row ${tone}">
        <div class="ai-agent-main">
          <strong>${esc(vote.persona || 'agent')}</strong>
          <span>${esc(vote.model || '')}</span>
        </div>
        <p>${esc(line)}</p>
        <span class="ai-agent-verdict">${esc(verdict)}</span>
      </div>
    `;
  }).join('') : `
    <div class="ai-empty">
      ${enabled
        ? 'Votes have not arrived yet. If this stays empty, check ERROR status or the Trade Log.'
        : 'The council is not running: check the OpenRouter key and LLM setting.'}
    </div>
  `;
  const failureRows = failures.length ? failures.slice(0, 5).map((failure) => {
    const attempts = failure.attempts || [];
    const attemptLine = attempts.length
      ? attempts.map((a) => `${a.ok ? 'OK' : 'FAIL'} ${a.model || '-'} (${a.reason || '-'})`).join(' · ')
      : (failure.error || 'no attempts');
    return `
      <div class="ai-agent-row bad">
        <div class="ai-agent-main">
          <strong>${esc(failure.persona || 'agent')}</strong>
          <span>${esc(failure.error || 'failed')}</span>
        </div>
        <p>${esc(attemptLine)}</p>
        <span class="ai-agent-verdict">fallback</span>
      </div>
    `;
  }).join('') : '';

  const validationRows = validations.length ? validations.map((item) => {
    const candidate = item.candidate || {};
    const verdict = item.verdict || {};
    const decision = verdict.decision || item.status || 'WAIT';
    const tone = statusTone(decision);
    const tradeVotes = item.votes || [];
    const validationFailures = item.seat_failures || [];
    const voteLine = tradeVotes.length ? tradeVotes.slice(0, 5).map((vote) => {
      const voteTone = statusTone(vote.verdict);
      return `
        <div class="ai-vote-line ${voteTone}">
          <strong>${esc(vote.persona || 'agent')}</strong>
          <span>${esc(vote.verdict || 'WAIT')}</span>
          <p>${esc(vote.reason || vote.invalidation || '')}</p>
        </div>
      `;
    }).join('') : '<div class="ai-empty small">Models are still discussing this entry.</div>';
    const failureLine = validationFailures.length ? validationFailures.slice(0, 5).map((failure) => {
      const attempts = failure.attempts || [];
      const attemptLine = attempts.length
        ? attempts.map((a) => `${a.ok ? 'OK' : 'FAIL'} ${a.model || '-'} (${a.reason || '-'})`).join(' · ')
        : (failure.error || 'no attempts');
      return `
        <div class="ai-vote-line bad">
          <strong>${esc(failure.persona || 'agent')}</strong>
          <span>fallback</span>
          <p>${esc(attemptLine)}</p>
        </div>
      `;
    }).join('') : '';
    return `
      <article class="ai-validation-card ${tone}">
        <div class="ai-validation-head">
          <strong>${esc(candidate.symbol || '-')} ${esc(String(candidate.action || '').toUpperCase())}</strong>
          <span>${esc(decision)}</span>
        </div>
        <div class="ai-price-line">
          Entry ${formatPrice(candidate.proposed_entry)} · SL ${formatPrice(candidate.stop_loss)} · TP ${formatPrice(candidate.take_profit)}
        </div>
        <p>${esc(verdict.reason || item.close_reason || 'Waiting for the final verdict.')}</p>
        ${voteLine}
        ${failureLine}
      </article>
    `;
  }).join('') : `
    <div class="ai-empty small">
      There are no trade candidates yet. When the scanner finds BUY/SELL, this panel will show the five-model debate before entry.
    </div>
  `;

  panel.innerHTML = `
    <div class="ai-status-grid">
      <div class="ai-status-cell">
        <span>Status</span>
        <strong>${summary}</strong>
      </div>
      <div class="ai-status-cell">
        <span>Models</span>
        <strong>${esc(modelLine)}</strong>
      </div>
      ${healthLine ? `
        <div class="ai-status-cell">
          <span>Diagnostics</span>
          <strong>${healthLine}</strong>
        </div>
      ` : ''}
    </div>
    <div class="ai-window-section">
      <div class="ai-section-title">
        <span>Daily council</span>
        <strong>${council.partial ? 'partial' : consensus ? 'consensus' : 'waiting'}</strong>
      </div>
      <div class="ai-agent-list">${agentRows}${failureRows}</div>
    </div>
    <div class="ai-window-section">
      <div class="ai-section-title">
        <span>Pre-trade validation</span>
        <strong>${validations.length ? `${validations.length} latest` : 'idle'}</strong>
      </div>
      <div class="ai-validation-list">${validationRows}</div>
    </div>
  `;
}

