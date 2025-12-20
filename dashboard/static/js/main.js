// Initialize Lucide Icons
lucide.createIcons();

// Global Chart Instances
let trendChart, productsChart, categoriesChart, heatmapChart;

// Configuration
const colors = {
    primary: '#4f46e5',
    secondary: '#7c3aed',
    success: '#10b981',
    warning: '#f59e0b',
    danger: '#ef4444',
    info: '#3b82f6',
    slate: '#64748b'
};

// ============================================================
// CORE FUNCTIONS
// ============================================================

async function fetchData(endpoint, params = {}) {
    const url = new URL(endpoint, window.location.origin);
    Object.keys(params).forEach(key => url.searchParams.append(key, params[key]));
    
    try {
        const response = await fetch(url);
        return await response.json();
    } catch (error) {
        console.error(`Error fetching from ${endpoint}:`, error);
        showToast('Gagal memuat data dari server', 'danger');
        return null;
    }
}

function showToast(message, type = 'success') {
    const toast = document.getElementById('toast');
    const toastMsg = document.getElementById('toast-msg');
    const toastIconBg = document.getElementById('toast-icon-bg');
    
    toastMsg.innerText = message;
    
    // Reset colors
    toastIconBg.className = 'p-1 rounded-full';
    if (type === 'success') toastIconBg.classList.add('bg-green-100', 'text-green-600');
    else if (type === 'danger') toastIconBg.classList.add('bg-red-100', 'text-red-600');
    else toastIconBg.classList.add('bg-blue-100', 'text-blue-600');
    
    toast.classList.remove('translate-y-24', 'opacity-0');
    
    setTimeout(() => {
        toast.classList.add('translate-y-24', 'opacity-0');
    }, 3000);
}

// ============================================================
// DATA LOADERS
// ============================================================

async function updateKPIs() {
    const data = await fetchData('/api/kpis');
    if (!data) return;

    document.getElementById('kpi-pred-tomorrow').innerText = data.pred_tomorrow;
    document.getElementById('kpi-mape').innerText = `MAPE: ${data.mape_h1}%`;
    document.getElementById('kpi-avg-daily').innerText = data.avg_daily;
    document.getElementById('kpi-total-days').innerText = data.total_days;
    document.getElementById('kpi-pred-7days').innerText = data.pred_7days;
    document.getElementById('kpi-pred-nominal').innerText = `Rp ${data.pred_nominal_7days.toLocaleString('id-ID')}`;
    
    // Update Stock Badge
    const badge = document.getElementById('stock-badge');
    const label = document.getElementById('stock-label');
    
    badge.className = 'px-3 py-1 rounded-full text-[10px] font-bold uppercase flex items-center gap-1.5 ';
    if (data.stock_status === 'success') {
        badge.classList.add('bg-green-100', 'text-green-600');
        label.innerText = 'STOK AMAN';
    } else if (data.stock_status === 'warning') {
        badge.classList.add('bg-amber-100', 'text-amber-600');
        label.innerText = 'STOK WASPADA';
    } else {
        badge.classList.add('bg-red-100', 'text-red-600');
        label.innerText = 'STOK KRITIS';
    }

    // Zero Days Info
    const zeroData = await fetchData('/api/zero_days');
    if (zeroData) {
        document.getElementById('kpi-zero-days').innerText = zeroData.zero_days;
        document.getElementById('kpi-zero-pct').innerText = `${zeroData.percentage}%`;
        document.getElementById('kpi-zero-streak').innerText = zeroData.recent_streak;
    }

    document.getElementById('current-date-text').innerText = `Data per ${new Date().toLocaleDateString('id-ID', { day: 'numeric', month: 'long', year: 'numeric' })}`;
}

async function renderTrendChart() {
    const horizon = document.getElementById('horizon-select').value;
    const days = document.getElementById('days-select').value;
    
    const data = await fetchData('/api/trend', { horizon, days });
    if (!data) return;

    const options = {
        series: [
            { name: 'Aktual', data: data.actual },
            { name: 'Prediksi', data: data.predicted }
        ],
        chart: {
            height: 350,
            type: 'area',
            toolbar: { show: false },
            zoom: { enabled: false },
            fontFamily: 'Plus Jakarta Sans'
        },
        colors: [colors.primary, colors.secondary],
        dataLabels: { enabled: false },
        stroke: { curve: 'smooth', width: [3, 3], dashArray: [0, 5] },
        fill: {
            type: 'gradient',
            gradient: {
                shadeIntensity: 1,
                opacityFrom: 0.45,
                opacityTo: 0.05,
                stops: [20, 100, 100, 100]
            }
        },
        xaxis: {
            categories: data.dates,
            labels: {
                style: { colors: colors.slate, fontSize: '10px' },
                rotate: -45,
                hideOverlappingLabels: true
            },
            axisBorder: { show: false },
            axisTicks: { show: false }
        },
        yaxis: {
            labels: { style: { colors: colors.slate, fontSize: '10px' } }
        },
        grid: {
            borderColor: '#f1f5f9',
            strokeDashArray: 4
        },
        tooltip: {
            x: { format: 'dd MMM yyyy' },
            theme: 'light'
        },
        legend: {
            position: 'top',
            horizontalAlign: 'right'
        }
    };

    if (trendChart) trendChart.destroy();
    trendChart = new ApexCharts(document.querySelector("#trend-chart"), options);
    trendChart.render();
}

async function renderProductsChart() {
    const data = await fetchData('/api/top_products');
    if (!data) return;

    const options = {
        series: [{ name: 'Total Transaksi', data: data.values }],
        chart: {
            type: 'bar',
            height: 350,
            toolbar: { show: false },
            fontFamily: 'Plus Jakarta Sans'
        },
        plotOptions: {
            bar: {
                borderRadius: 8,
                horizontal: true,
                distributed: true,
                barHeight: '60%'
            }
        },
        colors: [colors.primary, '#6366f1', '#818cf8', '#a5b4fc', '#c7d2fe', '#e0e7ff', '#f1f5f9'],
        dataLabels: { enabled: false },
        xaxis: {
            categories: data.products,
            labels: { style: { colors: colors.slate, fontSize: '10px' } }
        },
        yaxis: {
            labels: { style: { colors: colors.slate, fontSize: '10px' } }
        },
        grid: { borderColor: '#f1f5f9' },
        legend: { show: false }
    };

    if (productsChart) productsChart.destroy();
    productsChart = new ApexCharts(document.querySelector("#products-chart"), options);
    productsChart.render();
}

async function renderCategoriesChart() {
    const data = await fetchData('/api/categories');
    if (!data) return;

    const options = {
        series: data.values,
        labels: data.categories,
        chart: {
            type: 'donut',
            height: 350,
            fontFamily: 'Plus Jakarta Sans'
        },
        colors: [colors.primary, colors.secondary, colors.success, colors.warning, colors.danger, colors.info],
        dataLabels: { enabled: false },
        plotOptions: {
            pie: {
                donut: {
                    size: '75%',
                    labels: {
                        show: true,
                        total: {
                            show: true,
                            label: 'Total',
                            formatter: function (w) {
                                return w.globals.seriesTotals.reduce((a, b) => a + b, 0)
                            }
                        }
                    }
                }
            }
        },
        legend: {
            position: 'bottom',
            fontSize: '10px'
        }
    };

    if (categoriesChart) categoriesChart.destroy();
    categoriesChart = new ApexCharts(document.querySelector("#categories-chart"), options);
    categoriesChart.render();
}

async function renderHeatmapChart() {
    const data = await fetchData('/api/heatmap');
    if (!data) return;

    const options = {
        series: [{ name: 'Rata-rata Transaksi', data: data.values }],
        chart: {
            height: 350,
            type: 'bar',
            toolbar: { show: false },
            fontFamily: 'Plus Jakarta Sans'
        },
        plotOptions: {
            bar: {
                borderRadius: 10,
                columnWidth: '50%',
            }
        },
        colors: [colors.secondary],
        dataLabels: { enabled: false },
        xaxis: {
            categories: data.days,
            labels: { style: { colors: colors.slate, fontSize: '10px' } }
        },
        yaxis: {
            labels: { style: { colors: colors.slate, fontSize: '10px' } }
        },
        grid: { borderColor: '#f1f5f9' }
    };

    if (heatmapChart) heatmapChart.destroy();
    heatmapChart = new ApexCharts(document.querySelector("#heatmap-chart"), options);
    heatmapChart.render();
}

async function renderRecommendations() {
    const data = await fetchData('/api/recommendations');
    if (!data) return;

    const tbody = document.getElementById('recommendations-table');
    tbody.innerHTML = '';

    data.recommendations.forEach(rec => {
        const priorityClass = rec.priority === 'high' ? 'bg-red-100 text-red-600' : 
                            (rec.priority === 'medium' ? 'bg-amber-100 text-amber-600' : 'bg-green-100 text-green-600');
        
        const tr = document.createElement('tr');
        tr.className = 'border-b border-slate-50 hover:bg-slate-50 transition-colors';
        tr.innerHTML = `
            <td class="py-4 px-2">
                <div class="font-bold text-slate-700 text-sm">${rec.category}</div>
                <div class="text-[10px] text-slate-400">Prediksi 7 Hari Ke Depan</div>
            </td>
            <td class="py-4 px-2 text-right font-medium text-slate-600">${rec.pred_transactions} Trx</td>
            <td class="py-4 px-2 text-right font-bold text-slate-800">Rp ${rec.estimated_nominal.toLocaleString('id-ID')}</td>
            <td class="py-4 px-2 text-center">
                <span class="px-2 py-1 rounded-md text-[9px] font-bold uppercase ${priorityClass}">${rec.priority}</span>
            </td>
        `;
        tbody.appendChild(tr);
    });
}

// ============================================================
// EVENT LISTENERS
// ============================================================

document.getElementById('horizon-select').addEventListener('change', renderTrendChart);
document.getElementById('days-select').addEventListener('change', renderTrendChart);

document.getElementById('upload-btn').addEventListener('click', () => {
    document.getElementById('file-input').click();
});

document.getElementById('file-input').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/upload_log', {
            method: 'POST',
            body: formData
        });
        const result = await response.json();
        
        if (result.success) {
            showToast(`Berhasil mengunggah ${result.records} data!`, 'success');
            // Refresh dashboard
            initDashboard();
        } else {
            showToast(result.message, 'danger');
        }
    } catch (error) {
        showToast('Gagal mengunggah file', 'danger');
    }
});

// ============================================================
// INITIALIZATION
// ============================================================

function initDashboard() {
    updateKPIs();
    renderTrendChart();
    renderProductsChart();
    renderCategoriesChart();
    renderHeatmapChart();
    renderRecommendations();
}

// Startup
document.addEventListener('DOMContentLoaded', initDashboard);
