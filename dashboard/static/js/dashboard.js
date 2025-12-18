document.addEventListener('DOMContentLoaded', function() {
    loadKPIs();
    loadCharts();
    loadInsights();
    setupFilters();
    setupUpload();
});

function loadKPIs() {
    fetch('/api/kpi')
        .then(res => res.json())
        .then(data => {
            document.getElementById('kpi-pred-besok').innerText = data.total_prediksi_besok;
            document.getElementById('kpi-mape').innerText = data.mape_h7;
            document.getElementById('kpi-stok').innerText = data.status_stok;
            document.getElementById('kpi-avg').innerText = data.avg_daily_sales;
        });
}

function loadCharts() {
    // Trend Chart
    fetch('/api/charts/trends')
        .then(res => res.json())
        .then(data => {
            new Chart(document.getElementById('trendChart'), {
                type: 'line',
                data: {
                    labels: data.labels,
                    datasets: [
                        { label: 'Aktual', data: data.actual, borderColor: '#3b82f6', tension: 0.3 },
                        { label: 'Prediksi', data: data.prediction, borderColor: '#f59e0b', borderDash: [5, 5], tension: 0.3 }
                    ]
                },
                options: { responsive: true, plugins: { legend: { labels: { color: 'white' } } } }
            });
        });

    // Top Products
    fetch('/api/charts/top-products')
        .then(res => res.json())
        .then(data => {
            new Chart(document.getElementById('topProductChart'), {
                type: 'bar',
                data: {
                    labels: data.labels,
                    datasets: [{ label: 'Total Transaksi', data: data.values, backgroundColor: '#3b82f6' }]
                },
                options: { responsive: true, scales: { y: { beginAtZero: true } } }
            });
        });

    // Weekly Pattern
    fetch('/api/charts/weekly-pattern')
        .then(res => res.json())
        .then(data => {
            new Chart(document.getElementById('weeklyPatternChart'), {
                type: 'line',
                data: {
                    labels: data.labels,
                    datasets: [{ label: 'Rerata Harian', data: data.values, borderColor: '#22c55e', fill: true, backgroundColor: 'rgba(34, 197, 94, 0.1)' }]
                }
            });
        });

    // Categories Pie
    fetch('/api/charts/categories')
        .then(res => res.json())
        .then(data => {
            new Chart(document.getElementById('categoryChart'), {
                type: 'pie',
                data: {
                    labels: data.labels,
                    datasets: [{ data: data.values, backgroundColor: ['#3b82f6', '#f59e0b', '#22c55e', '#ef4444'] }]
                }
            });
        });
}

function loadInsights() {
    fetch('/api/insights')
        .then(res => res.json())
        .then(data => {
            const tableBody = document.querySelector('#recommendation-table tbody');
            tableBody.innerHTML = '';
            data.recommendations.forEach(r => {
                tableBody.innerHTML += `<tr><td>${r.item}</td><td>${r.msg}</td></tr>`;
            });

            const alertList = document.getElementById('alert-list');
            alertList.innerHTML = '';
            data.alerts.forEach(a => {
                alertList.innerHTML += `<li>${a}</li>`;
            });
        });
}

function setupFilters() {
    document.getElementById('horizon-filter').addEventListener('change', (e) => {
        console.log('Changing horizon to:', e.target.value);
        loadKPIs(); // Re-load based on horizon
    });
}

function setupUpload() {
    const form = document.getElementById('upload-form');
    form.addEventListener('submit', (e) => {
        e.preventDefault();
        const fileInput = document.getElementById('logFile');
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        fetch('/api/upload', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            document.getElementById('upload-status').innerText = data.message || data.error;
        });
    });
}

function showPage(page) {
    if (page === 'upload') {
        document.getElementById('upload-modal').style.display = 'block';
    }
}

function closeModal() {
    document.getElementById('upload-modal').style.display = 'none';
}
