// Global variables
let trendChart, topProductsChart, categoriesChart;
let currentHorizon = 'h7';
let currentDays = 60;

// Update current time
function updateTime() {
    const now = new Date();
    document.getElementById('currentTime').textContent = now.toLocaleString('id-ID', {
        weekday: 'long',
        year: 'numeric',
        month: 'long',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
    });
}
setInterval(updateTime, 1000);
updateTime();

// Format currency
function formatCurrency(value) {
    return new Intl.NumberFormat('id-ID', {
        style: 'currency',
        currency: 'IDR',
        minimumFractionDigits: 0,
        maximumFractionDigits: 0
    }).format(value);
}

// Load KPIs
async function loadKPIs() {
    try {
        const response = await fetch('/api/kpis');
        const data = await response.json();
        
        document.getElementById('kpiPredTomorrow').textContent = data.pred_tomorrow + ' trx';
        document.getElementById('kpiMape').textContent = data.mape_h7 + '%';
        document.getElementById('kpiAvgDaily').textContent = data.avg_daily + ' trx';
        
        const statusBadge = document.getElementById('kpiStockStatus');
        statusBadge.className = `status-badge ${data.stock_status}`;
        statusBadge.innerHTML = `<i class="fas fa-${data.stock_status === 'success' ? 'check-circle' : data.stock_status === 'warning' ? 'exclamation-circle' : 'times-circle'}"></i> ${data.stock_label}`;
    } catch (error) {
        console.error('Error loading KPIs:', error);
    }
}

// Load Trend Chart
async function loadTrendChart(days = 60) {
    try {
        const response = await fetch(`/api/trend?horizon=${currentHorizon}&days=${days}`);
        const data = await response.json();
        
        const ctx = document.getElementById('trendChart').getContext('2d');
        
        if (trendChart) trendChart.destroy();
        
        trendChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.dates,
                datasets: [
                    {
                        label: 'Aktual',
                        data: data.actual,
                        borderColor: '#6366f1',
                        backgroundColor: 'rgba(99, 102, 241, 0.1)',
                        fill: true,
                        tension: 0.4,
                        pointRadius: 0,
                        pointHoverRadius: 6
                    },
                    {
                        label: 'Prediksi',
                        data: data.predicted,
                        borderColor: '#f59e0b',
                        backgroundColor: 'transparent',
                        borderDash: [5, 5],
                        tension: 0.4,
                        pointRadius: 0,
                        pointHoverRadius: 6
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: { color: '#94a3b8', usePointStyle: true }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        ticks: { color: '#64748b', maxTicksLimit: 10 }
                    },
                    y: {
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        ticks: { color: '#64748b' }
                    }
                },
                interaction: {
                    intersect: false,
                    mode: 'index'
                }
            }
        });
    } catch (error) {
        console.error('Error loading trend chart:', error);
    }
}

// Load Top Products Chart
async function loadTopProductsChart() {
    try {
        const response = await fetch('/api/top_products');
        const data = await response.json();
        
        const ctx = document.getElementById('topProductsChart').getContext('2d');
        
        if (topProductsChart) topProductsChart.destroy();
        
        const colors = [
            '#6366f1', '#8b5cf6', '#a855f7', '#d946ef', '#ec4899',
            '#f43f5e', '#f97316', '#eab308', '#84cc16', '#22c55e'
        ];
        
        topProductsChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.products,
                datasets: [{
                    data: data.values,
                    backgroundColor: colors,
                    borderRadius: 6
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255,255,255,0.05)' },
                        ticks: { color: '#64748b' }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: '#94a3b8', font: { size: 11 } }
                    }
                }
            }
        });
    } catch (error) {
        console.error('Error loading top products:', error);
    }
}

// Load Categories Chart
async function loadCategoriesChart() {
    try {
        const response = await fetch('/api/categories');
        const data = await response.json();
        
        // Populate filter dropdown
        const filterCategory = document.getElementById('filterCategory');
        filterCategory.innerHTML = '<option value="all">Semua Kategori</option>';
        data.categories.forEach(cat => {
            filterCategory.innerHTML += `<option value="${cat}">${cat}</option>`;
        });
        
        const ctx = document.getElementById('categoriesChart').getContext('2d');
        
        if (categoriesChart) categoriesChart.destroy();
        
        const colors = [
            '#6366f1', '#8b5cf6', '#ec4899', '#f43f5e', '#f97316',
            '#eab308', '#22c55e', '#14b8a6', '#0ea5e9', '#6366f1'
        ];
        
        categoriesChart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: data.categories.slice(0, 8),
                datasets: [{
                    data: data.values.slice(0, 8),
                    backgroundColor: colors,
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'right',
                        labels: {
                            color: '#94a3b8',
                            usePointStyle: true,
                            padding: 15,
                            font: { size: 11 }
                        }
                    }
                },
                cutout: '60%'
            }
        });
    } catch (error) {
        console.error('Error loading categories:', error);
    }
}

// Load Heatmap
async function loadHeatmap() {
    try {
        const response = await fetch('/api/heatmap');
        const data = await response.json();
        
        const container = document.getElementById('heatmapContainer');
        container.innerHTML = '';
        
        const maxVal = Math.max(...data.values);
        const minVal = Math.min(...data.values);
        
        data.days.forEach((day, index) => {
            const val = data.values[index];
            const intensity = (val - minVal) / (maxVal - minVal);
            
            let bgColor;
            if (intensity > 0.7) {
                bgColor = 'rgba(99, 102, 241, 0.8)';
            } else if (intensity > 0.4) {
                bgColor = 'rgba(99, 102, 241, 0.5)';
            } else {
                bgColor = 'rgba(99, 102, 241, 0.2)';
            }
            
            container.innerHTML += `
                <div class="heatmap-cell" style="background: ${bgColor}">
                    <span class="day">${day.slice(0, 3)}</span>
                    <span class="value">${val}</span>
                </div>
            `;
        });
    } catch (error) {
        console.error('Error loading heatmap:', error);
    }
}

// Load Zero Days Alert
async function loadZeroDays() {
    try {
        const response = await fetch('/api/zero_days');
        const data = await response.json();
        
        const container = document.getElementById('zeroDaysAlert');
        
        if (data.percentage > 10 || data.recent_streak > 0) {
            container.innerHTML = `
                <div class="alert-card">
                    <i class="fas fa-exclamation-triangle"></i>
                    <div>
                        <h4>Terdeteksi Pola Hari Sepi</h4>
                        <p>${data.zero_days} dari ${data.total_days} hari (${data.percentage}%) tidak ada transaksi.</p>
                        ${data.recent_streak > 0 ? `<p class="mt-2"><strong>Perhatian:</strong> ${data.recent_streak} hari berturut-turut tanpa transaksi!</p>` : ''}
                    </div>
                </div>
            `;
        } else {
            container.innerHTML = `
                <div class="alert-card" style="background: rgba(16, 185, 129, 0.1); border-color: rgba(16, 185, 129, 0.3);">
                    <i class="fas fa-check-circle" style="color: #34d399;"></i>
                    <div>
                        <h4 style="color: #6ee7b7;">Aktivitas Stabil</h4>
                        <p>Hanya ${data.percentage}% hari tanpa transaksi. Performa baik!</p>
                    </div>
                </div>
            `;
        }
    } catch (error) {
        console.error('Error loading zero days:', error);
    }
}

// Load Recommendations
async function loadRecommendations() {
    try {
        const response = await fetch('/api/recommendations');
        const data = await response.json();
        
        const tbody = document.getElementById('recommendationBody');
        tbody.innerHTML = '';
        
        data.recommendations.forEach(rec => {
            tbody.innerHTML += `
                <tr>
                    <td><strong>${rec.category}</strong></td>
                    <td>${rec.pred_transactions} transaksi</td>
                    <td>${formatCurrency(rec.estimated_nominal)}</td>
                    <td><span class="priority-badge ${rec.priority}">${rec.priority.toUpperCase()}</span></td>
                </tr>
            `;
        });
    } catch (error) {
        console.error('Error loading recommendations:', error);
    }
}

// Load Model Performance
async function loadModelPerformance() {
    try {
        const response = await fetch('/api/model_performance');
        const data = await response.json();
        
        const container = document.getElementById('modelPerfGrid');
        container.innerHTML = '';
        
        data.performance.forEach(perf => {
            container.innerHTML += `
                <div class="model-perf-card">
                    <h4>${perf.label}</h4>
                    <div class="metric">${perf.mape}%</div>
                    <div class="metric-label">MAPE</div>
                </div>
            `;
        });
    } catch (error) {
        console.error('Error loading model performance:', error);
    }
}

// Upload file
async function uploadFile(input) {
    const file = input.files[0];
    if (!file) return;
    
    const formData = new FormData();
    formData.append('file', file);
    
    const statusDiv = document.getElementById('uploadStatus');
    statusDiv.innerHTML = '<span style="color: #94a3b8;"><i class="fas fa-spinner fa-spin"></i> Mengupload...</span>';
    
    try {
        const response = await fetch('/api/upload_log', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();
        
        if (data.success) {
            statusDiv.innerHTML = `<span style="color: #34d399;"><i class="fas fa-check-circle"></i> ${data.message} (${data.records} records)</span>`;
        } else {
            statusDiv.innerHTML = `<span style="color: #f87171;"><i class="fas fa-times-circle"></i> ${data.message}</span>`;
        }
    } catch (error) {
        statusDiv.innerHTML = `<span style="color: #f87171;"><i class="fas fa-times-circle"></i> Error uploading file</span>`;
    }
}

// Apply filters
function applyFilters() {
    currentHorizon = document.getElementById('filterHorizon').value;
    loadTrendChart(currentDays);
    loadKPIs();
}

// Horizon tabs
document.querySelectorAll('.horizon-tab').forEach(tab => {
    tab.addEventListener('click', function() {
        document.querySelectorAll('.horizon-tab').forEach(t => t.classList.remove('active'));
        this.classList.add('active');
        currentDays = parseInt(this.dataset.days);
        loadTrendChart(currentDays);
    });
});

// Initialize dashboard
document.addEventListener('DOMContentLoaded', function() {
    loadKPIs();
    loadTrendChart(60);
    loadTopProductsChart();
    loadCategoriesChart();
    loadHeatmap();
    loadZeroDays();
    loadRecommendations();
    loadModelPerformance();
});