/**
 * script.js — Smart City Traffic Optimization System
 * ─────────────────────────────────────────────────────────────────────────────
 * Connects the dashboard to the FastAPI backend:
 *
 *   generateTraffic()  → GET  /traffic?mode=<mode>
 *   optimizeTraffic()  → POST /optimize
 *   runBenchmark()     → POST /benchmark
 *   predictTraffic()   → POST /predict
 *
 * Auto-refresh: every 5 seconds calls generateTraffic() with current mode.
 */

'use strict';

// ── Config ──────────────────────────────────────────────────────────────────
const API_BASE = 'http://127.0.0.1:8000';

// ── App state ────────────────────────────────────────────────────────────────
let lastTrafficData = null;   // most recent /traffic response
let predictionChart = null;   // Chart.js instance
let currentMode = 'normal'; // active scenario mode
let autoRefreshActive = true;   // auto-refresh toggle state
let autoRefreshTimer = null;   // setInterval handle
let countdownTimer = null;   // countdown setInterval handle
let countdownSec = 5;      // seconds until next refresh
let prevTrafficData = null;   // for trend arrows

// Ceilings for progress bars
const MAX_DISPLAY_VEHICLES = 400;
const MAX_GREEN_SEC = 80;
const REFRESH_INTERVAL_MS = 5000;

// ════════════════════════════════════════════════════════════════════════════
// BOOT — runs on DOMContentLoaded
// ════════════════════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
    checkApiStatus();
    startAutoRefresh();
});

// ════════════════════════════════════════════════════════════════════════════
// API HEALTH CHECK
// ════════════════════════════════════════════════════════════════════════════
async function checkApiStatus() {
    const dotEl = document.querySelector('.dot.pulse');
    const textEl = document.getElementById('api-status-text');

    try {
        const res = await fetch(`${API_BASE}/`);
        if (res.ok) {
            dotEl.className = 'dot online';
            textEl.textContent = 'API Online — Ready';
        } else throw new Error('Non-OK');
    } catch {
        dotEl.className = 'dot offline';
        textEl.textContent = 'API Offline — Start the FastAPI server';
    }
}

// ════════════════════════════════════════════════════════════════════════════
// SCENARIO SELECTION
// Sets the active mode and loads traffic immediately.
// ════════════════════════════════════════════════════════════════════════════
function setScenario(mode) {
    currentMode = mode;

    // Update button active states
    ['normal', 'rush', 'emergency'].forEach(m => {
        const btn = document.getElementById(`scenario-${m}`);
        btn.classList.remove('active', 'rush', 'emergency');
    });

    const activeBtn = document.getElementById(`scenario-${mode}`);
    activeBtn.classList.add('active');
    if (mode === 'rush') activeBtn.classList.add('rush');
    if (mode === 'emergency') activeBtn.classList.add('emergency');

    // Reset countdown and load data now
    resetCountdown();
    generateTraffic();
}

// ════════════════════════════════════════════════════════════════════════════
// AUTO-REFRESH — 5-second interval
// ════════════════════════════════════════════════════════════════════════════
function startAutoRefresh() {
    stopAutoRefresh();
    autoRefreshActive = true;
    updateToggleUI();

    autoRefreshTimer = setInterval(() => {
        generateTraffic();
        resetCountdown();
    }, REFRESH_INTERVAL_MS);

    startCountdown();
    document.getElementById('refresh-badge').hidden = false;
}

function stopAutoRefresh() {
    if (autoRefreshTimer) clearInterval(autoRefreshTimer);
    if (countdownTimer) clearInterval(countdownTimer);
    autoRefreshTimer = null;
    countdownTimer = null;
    autoRefreshActive = false;
    updateToggleUI();
    document.getElementById('refresh-badge').hidden = true;
}

function toggleAutoRefresh() {
    if (autoRefreshActive) stopAutoRefresh();
    else startAutoRefresh();
}

function resetCountdown() {
    countdownSec = Math.round(REFRESH_INTERVAL_MS / 1000);
    updateCountdownDisplay();
}

function startCountdown() {
    if (countdownTimer) clearInterval(countdownTimer);
    countdownSec = Math.round(REFRESH_INTERVAL_MS / 1000);
    countdownTimer = setInterval(() => {
        countdownSec = Math.max(0, countdownSec - 1);
        updateCountdownDisplay();
    }, 1000);
}

function updateCountdownDisplay() {
    const el = document.getElementById('refresh-countdown');
    if (el) el.textContent = countdownSec;
}

function updateToggleUI() {
    const btn = document.getElementById('toggle-autorefresh');
    if (!btn) return;
    if (autoRefreshActive) btn.classList.add('active');
    else btn.classList.remove('active');
}

// ════════════════════════════════════════════════════════════════════════════
// FUNCTION 1 — generateTraffic()
// GET /traffic?mode=<mode>
// Updates road cards, bars, badges, trend arrows, hero stats
// ════════════════════════════════════════════════════════════════════════════
async function generateTraffic() {
    const btn = document.getElementById('btn-generate');
    setLoading(btn, true);

    try {
        const res = await fetch(`${API_BASE}/traffic?mode=${currentMode}`);
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || 'API error');
        }

        const data = await res.json();

        // Save previous for trend arrows
        prevTrafficData = lastTrafficData ? { ...lastTrafficData } : null;
        lastTrafficData = data;

        // ── Update road cards ──────────────────────────────────────────────
        ['A', 'B', 'C', 'D'].forEach(road => {
            const key = `road${road}`;
            const count = data[key] ?? 0;

            animateNumber(`val-road${road}`, count);

            const pct = Math.min((count / MAX_DISPLAY_VEHICLES) * 100, 100);
            const bar = document.getElementById(`bar-road${road}`);
            bar.style.width = pct + '%';

            const { label, cssClass, cardClass } = congestionTier(count);

            const badge = document.getElementById(`badge-road${road}`);
            badge.textContent = label;
            badge.className = `road-badge ${cssClass}`;

            const card = document.getElementById(`card-road${road}`);
            card.className = `road-card ${cardClass}`;

            bar.style.background = tierBarGradient(cardClass);

            // Flash animation on update
            card.classList.remove('updated');
            void card.offsetWidth;          // reflow to restart animation
            card.classList.add('updated');

            // Trend arrow
            const trendEl = document.getElementById(`trend-road${road}`);
            if (trendEl && prevTrafficData) {
                const prev = prevTrafficData[key] ?? count;
                const delta = count - prev;
                if (delta > 5) {
                    trendEl.textContent = `▲ +${delta}`;
                    trendEl.className = 'road-trend up';
                } else if (delta < -5) {
                    trendEl.textContent = `▼ ${delta}`;
                    trendEl.className = 'road-trend down';
                } else {
                    trendEl.textContent = '● steady';
                    trendEl.className = 'road-trend same';
                }
            }
        });

        // ── Hero stats: live vehicle total ────────────────────────────────
        const total = ['A', 'B', 'C', 'D'].reduce((s, r) => s + (data[`road${r}`] ?? 0), 0);
        const heroVeh = document.getElementById('hero-vehicles');
        if (heroVeh) heroVeh.textContent = total.toLocaleString();

        // ── Mode tag ──────────────────────────────────────────────────────
        const modeTag = document.getElementById('mode-tag');
        const modeLabel = document.getElementById('mode-tag-label');
        modeTag.hidden = false;
        modeLabel.textContent = modeDisplayName(data.mode);

        // ── Timestamp ─────────────────────────────────────────────────────
        const tsRow = document.getElementById('traffic-timestamp');
        tsRow.hidden = false;
        document.getElementById('traffic-ts').textContent =
            new Date(data.timestamp).toLocaleTimeString();

        // ── Live badge ────────────────────────────────────────────────────
        document.getElementById('live-badge').hidden = false;

        // API dot — confirm still online
        document.querySelector('.dot').className = 'dot online';

    } catch (err) {
        showToast(`generateTraffic failed: ${err.message}`, 'error');
        console.error('[generateTraffic]', err);
    } finally {
        setLoading(btn, false);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// FUNCTION 2 — optimizeTraffic()
// POST /optimize
// ════════════════════════════════════════════════════════════════════════════
async function optimizeTraffic() {
    const btn = document.getElementById('btn-optimize');

    if (!lastTrafficData) {
        showToast('Please generate traffic data first.', 'info');
        return;
    }

    setLoading(btn, true);

    const body = {
        roadA: lastTrafficData.roadA,
        roadB: lastTrafficData.roadB,
        roadC: lastTrafficData.roadC,
        roadD: lastTrafficData.roadD,
    };

    try {
        const res = await fetch(`${API_BASE}/optimize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || 'API error');
        }

        const data = await res.json();
        const timing = data.best_timing;

        ['A', 'B', 'C', 'D'].forEach(road => {
            const seconds = timing[`road${road}`] ?? 0;
            const pct = Math.min((seconds / MAX_GREEN_SEC) * 100, 100);
            document.getElementById(`tbar-${road}`).style.width = pct + '%';
            document.getElementById(`tval-${road}`).textContent = `${seconds} sec`;
        });

        const metaEl = document.getElementById('opt-meta');
        metaEl.hidden = false;
        document.getElementById('cycle-time').textContent = timing.cycle_time ?? '—';
        document.getElementById('min-wait').textContent =
            timing.min_waiting_time !== undefined
                ? Number(timing.min_waiting_time).toLocaleString() : '—';
        document.getElementById('combinations').textContent =
            (data.combinations_evaluated ?? 5000).toLocaleString();

        showToast('Signal timings optimised!', 'success');

    } catch (err) {
        showToast(`optimizeTraffic failed: ${err.message}`, 'error');
        console.error('[optimizeTraffic]', err);
    } finally {
        setLoading(btn, false);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// FUNCTION 3 — runBenchmark()
// POST /benchmark
// Also updates GPU section stats + speedup banner
// ════════════════════════════════════════════════════════════════════════════
async function runBenchmark() {
    const btn = document.getElementById('btn-benchmark');

    if (!lastTrafficData) {
        showToast('Please generate traffic data first.', 'info');
        return;
    }

    setLoading(btn, true);

    const body = {
        roadA: lastTrafficData.roadA,
        roadB: lastTrafficData.roadB,
        roadC: lastTrafficData.roadC,
        roadD: lastTrafficData.roadD,
    };

    try {
        const res = await fetch(`${API_BASE}/benchmark`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || 'API error');
        }

        const data = await res.json();

        document.getElementById('bm-cpu').textContent = formatSec(data.cpu_time);
        document.getElementById('bm-gpu').textContent = formatSec(data.gpu_time);
        document.getElementById('bm-speedup').textContent = `${data.speedup}×`;

        const noteEl = document.getElementById('bench-note');
        noteEl.hidden = false;
        document.getElementById('bench-note-text').textContent = data.note ?? '';

        // ── Speedup banner ────────────────────────────────────────────────
        const bannerEl = document.getElementById('speedup-banner');
        if (data.speedup > 1) {
            bannerEl.hidden = false;
            document.getElementById('speedup-banner-text').textContent =
                `GPU Acceleration Active 🚀 — ${data.speedup}× faster than CPU`;
        } else {
            bannerEl.hidden = true;
        }

        // ── GPU section stats ─────────────────────────────────────────────
        const heroSpeedupEl = document.getElementById('hero-speedup');
        const gpuLastSpeedEl = document.getElementById('gpu-last-speedup');
        const gpuBadgeEl = document.getElementById('gpu-speedup-badge');

        if (heroSpeedupEl) heroSpeedupEl.textContent = `${data.speedup}×`;
        if (gpuLastSpeedEl) gpuLastSpeedEl.textContent = `${data.speedup}×`;
        if (gpuBadgeEl && data.speedup > 1) gpuBadgeEl.hidden = false;

        showToast(`Benchmark complete — GPU was ${data.speedup}× faster!`, 'success');

    } catch (err) {
        showToast(`runBenchmark failed: ${err.message}`, 'error');
        console.error('[runBenchmark]', err);
    } finally {
        setLoading(btn, false);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// FUNCTION 4 — predictTraffic()
// POST /predict
// Updates prediction cards and Chart.js bar chart
// ════════════════════════════════════════════════════════════════════════════
async function predictTraffic() {
    const btn = document.getElementById('btn-predict');

    if (!lastTrafficData) {
        showToast('Please generate traffic data first.', 'info');
        return;
    }

    setLoading(btn, true);

    const body = {
        roadA: lastTrafficData.roadA,
        roadB: lastTrafficData.roadB,
        roadC: lastTrafficData.roadC,
        roadD: lastTrafficData.roadD,
    };

    try {
        const res = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || 'API error');
        }

        const data = await res.json();
        const pred = data.prediction;

        ['A', 'B', 'C', 'D'].forEach(road => {
            const key = `road${road}`;
            const count = Math.round(pred[key] ?? 0);

            animateNumber(`pred-val-${road}`, count);

            const pct = Math.min((count / MAX_DISPLAY_VEHICLES) * 100, 100);
            const bar = document.getElementById(`pred-bar-${road}`);
            bar.style.width = pct + '%';
            bar.style.background = 'linear-gradient(90deg, #9C27B0, #E040FB)';

            const { label, cssClass, cardClass } = congestionTier(count);
            const badge = document.getElementById(`pred-badge-${road}`);
            badge.textContent = label;
            badge.className = `road-badge ${cssClass}`;

            const card = document.getElementById(`pred-card-${road}`);
            card.className = `road-card predict-card ${cardClass}`;
        });

        document.getElementById('chart-wrap').hidden = false;
        document.getElementById('predict-horizon').hidden = false;

        const currentValues = ['A', 'B', 'C', 'D'].map(r => lastTrafficData[`road${r}`] ?? 0);
        const predictedValues = ['A', 'B', 'C', 'D'].map(r => Math.round(pred[`road${r}`] ?? 0));
        updatePredictionChart(currentValues, predictedValues);

        showToast('AI prediction complete! Chart updated.', 'success');

    } catch (err) {
        showToast(`predictTraffic failed: ${err.message}`, 'error');
        console.error('[predictTraffic]', err);
    } finally {
        setLoading(btn, false);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// HELPER — updatePredictionChart()
// Creates or updates the grouped Chart.js bar chart
// ════════════════════════════════════════════════════════════════════════════
function updatePredictionChart(currentValues, predictedValues) {
    const ctx = document.getElementById('predictionChart').getContext('2d');

    const chartData = {
        labels: ['Road A', 'Road B', 'Road C', 'Road D'],
        datasets: [
            {
                label: 'Current',
                data: currentValues,
                backgroundColor: 'rgba(77, 168, 218, 0.85)',
                borderColor: 'rgba(25, 118, 210, 1)',
                borderWidth: 2,
                borderRadius: 8,
                borderSkipped: false,
            },
            {
                label: 'Predicted',
                data: predictedValues,
                backgroundColor: 'rgba(156, 39, 176, 0.85)',
                borderColor: 'rgba(224, 64, 251, 1)',
                borderWidth: 2,
                borderRadius: 8,
                borderSkipped: false,
            },
        ],
    };

    const chartOptions = {
        responsive: true,
        maintainAspectRatio: true,
        animation: { duration: 700, easing: 'easeOutCubic' },
        plugins: {
            legend: { display: false },
            tooltip: {
                backgroundColor: 'rgba(10,15,30,0.92)',
                titleColor: '#e0e6ff',
                bodyColor: '#b0bec5',
                borderColor: 'rgba(77,168,218,0.4)',
                borderWidth: 1,
                padding: 12,
                callbacks: {
                    label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y} vehicles`,
                },
            },
        },
        scales: {
            x: {
                grid: { color: 'rgba(255,255,255,0.07)' },
                ticks: { color: '#90a4ae', font: { family: 'Inter', size: 13, weight: '500' } },
            },
            y: {
                beginAtZero: true,
                max: MAX_DISPLAY_VEHICLES,
                grid: { color: 'rgba(255,255,255,0.07)' },
                ticks: { color: '#90a4ae', font: { family: 'Inter', size: 12 } },
                title: {
                    display: true,
                    text: 'Vehicles',
                    color: '#90a4ae',
                    font: { family: 'Inter', size: 13, weight: '500' },
                },
            },
        },
    };

    if (predictionChart) {
        predictionChart.data = chartData;
        predictionChart.update();
    } else {
        predictionChart = new Chart(ctx, { type: 'bar', data: chartData, options: chartOptions });
    }
}

// ════════════════════════════════════════════════════════════════════════════
// HELPER UTILITIES
// ════════════════════════════════════════════════════════════════════════════

/** Show a loading spinner inside a button. */
function setLoading(btn, loading) {
    if (!btn) return;
    if (loading) {
        btn.disabled = true;
        btn._originalHTML = btn.innerHTML;
        btn.innerHTML = `<span class="spinner"></span> Loading…`;
    } else {
        btn.disabled = false;
        btn.innerHTML = btn._originalHTML ?? btn.innerHTML;
    }
}

/** Display a slide-in toast notification. */
let _toastTimer = null;
function showToast(message, type = 'info') {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    toast.className = `toast ${type}`;
    toast.hidden = false;
    clearTimeout(_toastTimer);
    _toastTimer = setTimeout(() => { toast.hidden = true; }, 3500);
}

/**
 * Animate a numeric counter from its current displayed value to target.
 */
function animateNumber(elementId, target, duration = 600) {
    const el = document.getElementById(elementId);
    if (!el) return;
    const from = parseInt(el.textContent) || 0;
    const start = performance.now();

    function step(now) {
        const progress = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        el.textContent = Math.round(from + (target - from) * eased);
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}

/** Return congestion tier metadata based on vehicle count. */
function congestionTier(count) {
    if (count <= 80) return { label: 'Low', cssClass: 'congestion-low', cardClass: 'clear' };
    if (count <= 150) return { label: 'Moderate', cssClass: 'congestion-moderate', cardClass: 'moderate' };
    if (count <= 250) return { label: 'High', cssClass: 'congestion-high', cardClass: 'moderate' };
    return { label: 'Critical', cssClass: 'congestion-critical', cardClass: 'congested' };
}

/** Return bar gradient CSS matching the congestion class. */
function tierBarGradient(cardClass) {
    switch (cardClass) {
        case 'congested': return 'linear-gradient(90deg, #FF1744, #FF6D00)';
        case 'moderate': return 'linear-gradient(90deg, #F57F17, #FFD600)';
        default: return 'linear-gradient(90deg, #1976D2, #4DA8DA)';
    }
}

/** Convert a mode string to a display-friendly label. */
function modeDisplayName(mode) {
    return { normal: 'Normal', rush: 'Rush Hour', emergency: 'Emergency' }[mode] ?? mode;
}

/** Format seconds to readable digits. */
function formatSec(val) {
    if (val == null) return '—';
    if (val < 0.01) return val.toFixed(6);
    if (val < 1) return val.toFixed(4);
    return val.toFixed(3);
}

// ════════════════════════════════════════════════════════════════════════════
// MANUAL SENSOR INPUT FUNCTIONS
// ════════════════════════════════════════════════════════════════════════════

/** syncSlider — called when number input changes; keeps slider in sync. */
function syncSlider(road) {
    const input = document.getElementById(`input-road${road}`);
    const slider = document.getElementById(`slider-road${road}`);
    let val = parseInt(input.value) || 0;
    val = Math.max(0, Math.min(500, val));
    slider.value = val;
}

/** syncInput — called when slider moves; keeps number input in sync. */
function syncInput(road) {
    const slider = document.getElementById(`slider-road${road}`);
    const input = document.getElementById(`input-road${road}`);
    input.value = slider.value;
}

/** applyPreset — fills all four inputs + sliders at once. */
function applyPreset(a, b, c, d) {
    const vals = { A: a, B: b, C: c, D: d };
    ['A', 'B', 'C', 'D'].forEach(road => {
        const input = document.getElementById(`input-road${road}`);
        const slider = document.getElementById(`slider-road${road}`);
        input.value = vals[road];
        slider.value = vals[road];
    });
    showToast(`Preset applied: A=${a}, B=${b}, C=${c}, D=${d}`, 'info');
}

/**
 * loadManualData — validates inputs, injects into lastTrafficData,
 * updates road cards so Optimize / Predict / Benchmark can use the values.
 */
function loadManualData() {
    const values = {};
    const roads = ['A', 'B', 'C', 'D'];

    for (const road of roads) {
        const raw = document.getElementById(`input-road${road}`).value;
        const num = parseInt(raw);
        if (isNaN(num) || num < 0 || num > 500) {
            showToast(`Road ${road}: enter a number between 0 and 500.`, 'error');
            document.getElementById(`input-road${road}`).focus();
            return;
        }
        values[road] = num;
    }

    // Pause auto-refresh so manual data is not overwritten
    if (autoRefreshActive) {
        stopAutoRefresh();
        showToast('Auto-refresh paused — using your AMD controller data.', 'info');
    }

    prevTrafficData = lastTrafficData ? { ...lastTrafficData } : null;
    lastTrafficData = {
        roadA: values.A, roadB: values.B,
        roadC: values.C, roadD: values.D,
        mode: 'manual',
        timestamp: new Date().toISOString(),
    };

    // Update road cards
    roads.forEach(road => {
        const count = values[road];
        animateNumber(`val-road${road}`, count);

        const pct = Math.min((count / MAX_DISPLAY_VEHICLES) * 100, 100);
        const bar = document.getElementById(`bar-road${road}`);
        bar.style.width = pct + '%';

        const { label, cssClass, cardClass } = congestionTier(count);
        bar.style.background = tierBarGradient(cardClass);

        const badge = document.getElementById(`badge-road${road}`);
        badge.textContent = label;
        badge.className = `road-badge ${cssClass}`;

        const card = document.getElementById(`card-road${road}`);
        card.className = `road-card ${cardClass}`;
        card.classList.remove('updated');
        void card.offsetWidth;
        card.classList.add('updated');

        // Trend vs previous
        if (prevTrafficData) {
            const prev = prevTrafficData[`road${road}`] ?? count;
            const delta = count - prev;
            const trendEl = document.getElementById(`trend-road${road}`);
            if (trendEl) {
                if (delta > 5) { trendEl.textContent = `\u25b2 +${delta}`; trendEl.className = 'road-trend up'; }
                else if (delta < -5) { trendEl.textContent = `\u25bc ${delta}`; trendEl.className = 'road-trend down'; }
                else { trendEl.textContent = '\u25cf steady'; trendEl.className = 'road-trend same'; }
            }
        }
    });

    // Hero total
    const total = values.A + values.B + values.C + values.D;
    const heroVeh = document.getElementById('hero-vehicles');
    if (heroVeh) heroVeh.textContent = total.toLocaleString();

    // Timestamp
    const tsRow = document.getElementById('traffic-timestamp');
    if (tsRow) {
        tsRow.hidden = false;
        document.getElementById('traffic-ts').textContent =
            new Date().toLocaleTimeString() + ' (manual input)';
    }

    document.getElementById('live-badge').hidden = false;

    const modeTag = document.getElementById('mode-tag');
    if (modeTag) {
        modeTag.hidden = false;
        document.getElementById('mode-tag-label').textContent = 'Manual / AMD Controller';
    }

    document.getElementById('manual-note').hidden = false;
    showToast(`Data loaded: A=${values.A} B=${values.B} C=${values.C} D=${values.D}`, 'success');
}

/**
 * runAll — one-click full demo pipeline:
 *   1. Validate + load manual inputs into the system
 *   2. Run signal optimization (POST /optimize)
 *   3. Run AI prediction   (POST /predict)
 */
async function runAll() {
    loadManualData();
    if (!lastTrafficData || lastTrafficData.mode !== 'manual') return;

    showToast('Running full pipeline: Optimize → Predict…', 'info');
    await delay(600);
    await optimizeTraffic();
    await delay(400);
    await predictTraffic();
    showToast('Full pipeline complete!', 'success');
}

/** Simple delay helper for sequential async steps. */
function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

