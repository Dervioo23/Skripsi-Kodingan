/**
 * Fastbiller Decision Support Dashboard
 * JavaScript for Charts, DSS, and Category Intelligence
 */

// ============================================
// GLOBAL VARIABLES
// ============================================

let dashboardData = null;
let forecastChart = null;
let weeklyChart = null;
let monthlyChart = null;
let categoriesChart = null;
let currentHorizon = 1;

// Chart.js default options
Chart.defaults.color = 'rgba(255, 255, 255, 0.7)';
Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.1)';
Chart.defaults.font.family = "'Inter', sans-serif";

// ============================================
// DATA LOADING
// ============================================

async function loadDashboardData() {
    try {
        const response = await fetch('/api/dashboard-data');
        dashboardData = await response.json();

        updateKPIs(dashboardData.kpis);
        updateAlerts(dashboardData.alerts, dashboardData.recommendations);
        createForecastChart(dashboardData.forecast_chart);
        createWeeklyChart(dashboardData.weekly_pattern);
        createMonthlyChart(dashboardData.monthly_pattern);
        createCategoriesChart(dashboardData.top_categories);

        // Load initial decision support for H-1
        await loadDecisions(1);

        // Update timestamp
        document.getElementById('updateTime').textContent = dashboardData.last_updated;
        document.querySelector('.update-icon').style.animation = 'none';

    } catch (error) {
        console.error('Error loading dashboard data:', error);
    }
}

async function loadDecisions(horizon) {
    try {
        const decisionsResponse = await fetch(`/api/decisions/${horizon}`);
        const decisions = await decisionsResponse.json();
        updateHorizonDecisions(decisions);
    } catch (e) {
        console.error('Error loading decisions:', e);
    }
}

// ============================================
// KPI UPDATES
// ============================================

function updateKPIs(kpis) {
    document.getElementById('kpiH1').textContent = kpis.h1_prediction;

    const h1TrendEl = document.getElementById('kpiH1Trend');
    const trendValue = kpis.h1_trend;
    const trendIcon = trendValue >= 0 ? '🔼' : '🔽';
    h1TrendEl.innerHTML = `
        <span class="trend-icon">${trendIcon}</span>
        <span class="trend-value">${trendValue >= 0 ? '+' : ''}${trendValue}% vs aktual terakhir</span>
    `;
    h1TrendEl.className = `kpi-trend ${trendValue >= 0 ? 'positive' : 'negative'}`;

    document.getElementById('kpiH7').textContent = kpis.h7_prediction;
    document.getElementById('kpiH7Total').textContent = `Total: ${kpis.h7_total.toLocaleString()} transaksi`;

    document.getElementById('kpiH30').textContent = kpis.h30_prediction;
    document.getElementById('kpiH30Total').textContent = `Total: ${kpis.h30_total.toLocaleString()} transaksi`;

    document.getElementById('kpiAccuracy').textContent = kpis.avg_accuracy;
    document.getElementById('kpiMape').textContent = `MAPE: ~${kpis.h1_mape}%`;
}

// ============================================
// ALERTS & RECOMMENDATIONS
// ============================================

function updateAlerts(alerts, recommendations) {
    const alertsList = document.getElementById('alertsList');
    alertsList.innerHTML = alerts.map(alert => `
        <div class="alert-item ${alert.type}">
            <span class="alert-icon">${alert.icon}</span>
            <span class="alert-message">${alert.message}</span>
        </div>
    `).join('');

    const recList = document.getElementById('recommendationsList');
    recList.innerHTML = recommendations.map(rec => `
        <div class="recommendation-item">
            <div class="recommendation-header">
                <span class="recommendation-icon">${rec.icon}</span>
                <span class="recommendation-title">${rec.title}</span>
            </div>
            <p class="recommendation-message">${rec.message}</p>
        </div>
    `).join('');
}

// ============================================
// DECISION SUPPORT SYSTEM
// ============================================

function updateHorizonDecisions(decisions) {
    // Update horizon badge
    const badge = document.getElementById('horizonBadge');
    if (badge) {
        badge.textContent = decisions.horizon_label;
    }

    // Update confidence bar
    updateConfidenceBar(decisions.confidence);

    // Update summary
    const summaryEl = document.getElementById('decisionSummary');
    if (summaryEl) {
        summaryEl.innerHTML = `
            <div class="decision-summary-box">
                <p class="summary-text">${decisions.summary}</p>
                <div class="metrics-row">
                    <span class="metric">📊 Akurasi: ${decisions.metrics.accuracy}%</span>
                    <span class="metric">📈 Tren: ${decisions.metrics.trend_pct > 0 ? '+' : ''}${decisions.metrics.trend_pct}%</span>
                    <span class="metric">📉 Std: ±${decisions.metrics.pred_std}</span>
                </div>
            </div>
        `;
    }

    // Update alerts with priority badges
    const alertsList = document.getElementById('alertsList');
    if (alertsList && decisions.alerts.length > 0) {
        alertsList.innerHTML = decisions.alerts.map(alert => `
            <div class="alert-item ${alert.type}">
                <span class="alert-icon">${alert.icon}</span>
                <span class="alert-message">${alert.message}</span>
                ${alert.priority ? `<span class="priority-badge priority-${alert.priority}">${alert.priority.toUpperCase()}</span>` : ''}
            </div>
        `).join('');
    }

    // Update recommendations with priority badges
    const recList = document.getElementById('recommendationsList');
    if (recList) {
        recList.innerHTML = decisions.recommendations.map(rec => `
            <div class="recommendation-item priority-border-${rec.priority || 'low'}">
                <div class="recommendation-header">
                    <span class="recommendation-icon">${rec.icon}</span>
                    <span class="recommendation-title">${rec.title}</span>
                    ${rec.priority ? `<span class="priority-badge priority-${rec.priority}">${rec.priority.toUpperCase()}</span>` : ''}
                </div>
                <p class="recommendation-message">${rec.message}</p>
            </div>
        `).join('');
    }

    // Update category intelligence
    updateCategoryIntelligence(decisions.category_recommendations);
}

function updateConfidenceBar(confidence) {
    if (!confidence || !confidence.level) return;

    const fill = document.getElementById('confidenceFill');
    const value = document.getElementById('confidenceValue');
    const detail = document.getElementById('confidenceDetail');
    const bar = document.getElementById('confidenceBar');

    if (fill) {
        fill.style.width = `${confidence.accuracy}%`;
        fill.className = `confidence-fill confidence-${confidence.color}`;
    }
    if (value) {
        value.textContent = `${confidence.label} (${confidence.accuracy}%)`;
        value.className = `confidence-value text-${confidence.color}`;
    }
    if (detail) {
        detail.textContent = `Akurasi: ${confidence.accuracy}% | MAPE: ${confidence.mape}%`;
    }
    if (bar) {
        bar.className = `confidence-bar confidence-bar-${confidence.color}`;
    }
}

function updateCategoryIntelligence(categoryRecs) {
    if (!categoryRecs) return;

    // Count statuses
    let rising = 0, stable = 0, declining = 0, intermittent = 0;
    categoryRecs.forEach(r => {
        if (r.status === 'rising') rising++;
        else if (r.status === 'declining') declining++;
        else if (r.status === 'intermittent') intermittent++;
        else stable++;
    });

    document.getElementById('catRisingCount').textContent = rising;
    document.getElementById('catStableCount').textContent = stable;
    document.getElementById('catDecliningCount').textContent = declining;
    document.getElementById('catIntermittentCount').textContent = intermittent;

    // Render category recommendation cards
    const grid = document.getElementById('categoryRecsGrid');
    if (!grid) return;

    if (categoryRecs.length === 0) {
        grid.innerHTML = '<p class="no-data-text">Tidak ada rekomendasi kategori untuk horizon ini.</p>';
        return;
    }

    grid.innerHTML = categoryRecs.map(rec => {
        const statusIcons = {
            'rising': '📈',
            'declining': '📉',
            'stable': '➡️',
            'intermittent': '⚡'
        };
        const statusLabels = {
            'rising': 'Naik',
            'declining': 'Turun',
            'stable': 'Stabil',
            'intermittent': 'Intermittent'
        };

        const icon = statusIcons[rec.status] || '📊';
        const statusLabel = statusLabels[rec.status] || 'N/A';

        return `
            <div class="category-rec-card status-${rec.status}">
                <div class="cat-rec-header">
                    <div class="cat-rec-title-row">
                        <span class="cat-rec-icon">${icon}</span>
                        <span class="cat-rec-name">${rec.category}</span>
                    </div>
                    <div class="cat-rec-badges">
                        <span class="status-badge status-badge-${rec.status}">${statusLabel} ${rec.trend_pct > 0 ? '+' : ''}${rec.trend_pct}%</span>
                        <span class="priority-badge priority-${rec.priority}">${rec.priority.toUpperCase()}</span>
                    </div>
                </div>
                <div class="cat-rec-body">
                    <p class="cat-rec-insight">${rec.insight}</p>
                    <div class="cat-rec-share">
                        <div class="share-bar-track">
                            <div class="share-bar-fill" style="width: ${Math.min(rec.share_pct, 100)}%"></div>
                        </div>
                        <span class="share-text">Share: ${rec.share_pct}%</span>
                    </div>
                    ${rec.actions.length > 0 ? `
                    <div class="cat-rec-actions">
                        <span class="actions-label">Aksi yang Direkomendasikan:</span>
                        <ul class="actions-list">
                            ${rec.actions.map(a => `<li>${a}</li>`).join('')}
                        </ul>
                    </div>` : ''}
                </div>
            </div>
        `;
    }).join('');
}

// ============================================
// FORECAST CHART
// ============================================

function createForecastChart(data) {
    const ctx = document.getElementById('forecastChart').getContext('2d');

    if (forecastChart) {
        forecastChart.destroy();
    }

    const labels = data.labels.slice(-60);
    const actual = data.actual.slice(-60);
    const predicted = data.predicted.slice(-60);

    forecastChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Aktual',
                    data: actual,
                    borderColor: 'rgba(59, 130, 246, 1)',
                    backgroundColor: 'rgba(59, 130, 246, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 2,
                    pointHoverRadius: 6
                },
                {
                    label: 'Prediksi',
                    data: predicted,
                    borderColor: 'rgba(16, 185, 129, 1)',
                    backgroundColor: 'rgba(16, 185, 129, 0.1)',
                    borderWidth: 2,
                    borderDash: [5, 5],
                    fill: false,
                    tension: 0.4,
                    pointRadius: 2,
                    pointHoverRadius: 6
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: 'index'
            },
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        usePointStyle: true,
                        padding: 20
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 15, 26, 0.9)',
                    padding: 12,
                    titleFont: { size: 14, weight: 'bold' },
                    bodyFont: { size: 13 },
                    borderColor: 'rgba(99, 102, 241, 0.5)',
                    borderWidth: 1
                },
                title: {
                    display: true,
                    text: data.title || `Forecast H-${data.horizon}`,
                    font: { size: 14, weight: 'bold' },
                    color: 'rgba(255, 255, 255, 0.9)',
                    padding: { bottom: 10 }
                }
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: {
                        maxTicksLimit: 10,
                        maxRotation: 45,
                        font: { size: 10 }
                    }
                },
                y: {
                    beginAtZero: true,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    title: {
                        display: true,
                        text: 'Jumlah Transaksi'
                    }
                }
            }
        }
    });
}

// ============================================
// WEEKLY PATTERN CHART
// ============================================

function createWeeklyChart(data) {
    const ctx = document.getElementById('weeklyChart').getContext('2d');

    if (weeklyChart) {
        weeklyChart.destroy();
    }

    const maxVal = Math.max(...data.values);
    const minVal = Math.min(...data.values.filter(v => v > 0));

    const colors = data.values.map(val => {
        if (val === maxVal) return 'rgba(16, 185, 129, 0.8)';
        if (val === minVal) return 'rgba(239, 68, 68, 0.8)';
        return 'rgba(99, 102, 241, 0.8)';
    });

    weeklyChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab', 'Min'],
            datasets: [{
                label: 'Rata-rata Transaksi',
                data: data.values,
                backgroundColor: colors,
                borderRadius: 8,
                borderSkipped: false
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(15, 15, 26, 0.9)',
                    padding: 12
                }
            },
            scales: {
                x: { grid: { display: false } },
                y: {
                    beginAtZero: true,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                }
            }
        }
    });
}

// ============================================
// MONTHLY PATTERN CHART
// ============================================

function createMonthlyChart(data) {
    const ctx = document.getElementById('monthlyChart').getContext('2d');

    if (monthlyChart) {
        monthlyChart.destroy();
    }

    monthlyChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: data.labels,
            datasets: [{
                label: 'Rata-rata Transaksi',
                data: data.values,
                borderColor: 'rgba(139, 92, 246, 1)',
                backgroundColor: 'rgba(139, 92, 246, 0.2)',
                borderWidth: 3,
                fill: true,
                tension: 0.4,
                pointRadius: 4,
                pointBackgroundColor: 'rgba(139, 92, 246, 1)',
                pointBorderColor: 'white',
                pointBorderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(15, 15, 26, 0.9)',
                    padding: 12
                }
            },
            scales: {
                x: { grid: { display: false } },
                y: {
                    beginAtZero: true,
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                }
            }
        }
    });
}

// ============================================
// TOP CATEGORIES CHART
// ============================================

function createCategoriesChart(data) {
    const ctx = document.getElementById('categoriesChart').getContext('2d');

    if (categoriesChart) {
        categoriesChart.destroy();
    }

    if (!data || !data.labels || data.labels.length === 0) {
        ctx.font = '14px Inter';
        ctx.fillStyle = 'rgba(255, 255, 255, 0.5)';
        ctx.textAlign = 'center';
        ctx.fillText('Data kategori tidak tersedia', ctx.canvas.width / 2, ctx.canvas.height / 2);
        return;
    }

    const barColors = [
        'rgba(99, 102, 241, 0.85)',
        'rgba(139, 92, 246, 0.85)',
        'rgba(59, 130, 246, 0.85)',
        'rgba(16, 185, 129, 0.85)',
        'rgba(245, 158, 11, 0.85)'
    ];

    categoriesChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: data.labels,
            datasets: [{
                data: data.values,
                backgroundColor: barColors,
                borderColor: 'rgba(15, 15, 26, 0.8)',
                borderWidth: 2,
                hoverOffset: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '55%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        padding: 12,
                        usePointStyle: true,
                        pointStyle: 'circle',
                        font: { size: 11 }
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 15, 26, 0.9)',
                    padding: 12,
                    callbacks: {
                        label: function (context) {
                            const total = context.dataset.data.reduce((a, b) => a + b, 0);
                            const pct = ((context.raw / total) * 100).toFixed(1);
                            return `${context.label}: ${context.raw.toLocaleString()} (${pct}%)`;
                        }
                    }
                }
            }
        }
    });
}

// ============================================
// HORIZON TOGGLE
// ============================================

function setupHorizonToggle() {
    const buttons = document.querySelectorAll('.toggle-btn');

    buttons.forEach(btn => {
        btn.addEventListener('click', async () => {
            buttons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            const horizon = parseInt(btn.dataset.horizon);
            currentHorizon = horizon;

            try {
                // Fetch forecast chart data
                const forecastResponse = await fetch(`/api/forecast/${horizon}`);
                const forecastData = await forecastResponse.json();
                createForecastChart(forecastData);

                // Fetch horizon-specific decision support
                await loadDecisions(horizon);

            } catch (error) {
                console.error('Error loading forecast data:', error);
            }
        });
    });
}

// ============================================
// INITIALIZATION
// ============================================

document.addEventListener('DOMContentLoaded', () => {
    loadDashboardData();
    setupHorizonToggle();

    // Auto-refresh every 5 minutes
    setInterval(loadDashboardData, 5 * 60 * 1000);
});
