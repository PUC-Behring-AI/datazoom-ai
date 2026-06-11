// Evaluations page — chart and confusion-matrix logic.
// Usage: call initEvals(sections, evalsDir, runsDirs) after the DOM is ready.
//   sections  — array serialised by the Flask /evals route
//   evalsDir  — current configured root directory (empty string if unset)
//   runsDirs  — list of *.runs subdirectory names inside evalsDir

(function (global) {
  'use strict';

  // ── Bar charts ─────────────────────────────────────────────────────────────

  // Dataset order must match the order produced by _build_chart_data() in
  // the Flask back-end.
  var METRIC_ORDER = ['f1', 'accuracy', 'precision', 'recall'];

  var charts = {};   // canvasId → Chart instance

  function buildChart(canvasId, section, activeMetric) {
    var ctx = document.getElementById(canvasId);
    if (!ctx) return;

    charts[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: section.chart_labels,
        datasets: section.datasets.map(function (ds, i) {
          var metric = METRIC_ORDER[i];
          return {
            label: ds.label,
            data: ds.data,
            backgroundColor: ds.backgroundColor + 'cc',
            borderColor: ds.backgroundColor,
            borderWidth: 1,
            borderRadius: 3,
            hidden: metric !== activeMetric,
          };
        }),
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: function (ctx) {
                return ' ' + ctx.dataset.label + ': '
                  + (ctx.parsed.x * 100).toFixed(1) + '%';
              },
            },
          },
        },
        scales: {
          x: {
            min: 0,
            max: 1,
            ticks: {
              callback: function (v) {
                return (v * 100).toFixed(0) + '%';
              },
            },
            grid: { color: '#e5e7eb' },
          },
          y: {
            ticks: { font: { size: 12 } },
            grid: { display: false },
          },
        },
      },
    });
  }

  function setChartMetric(canvasId, metric) {
    var chart = charts[canvasId];
    if (!chart) return;
    chart.data.datasets.forEach(function (ds, i) {
      chart.setDatasetVisibility(i, METRIC_ORDER[i] === metric);
    });
    chart.update();
  }

  // ── Confusion matrix ───────────────────────────────────────────────────────

  var cmCharts = new Map();   // Map<canvas element, Chart instance>

  // Viridis colormap (matches matplotlib "viridis")
  var COLORMAP_STOPS = [
    [ 68,   1,  84],
    [ 59,  82, 139],
    [ 33, 145, 140],
    [ 94, 201,  98],
    [253, 231,  37],
  ];

  function colormap(t) {
    var n = COLORMAP_STOPS.length - 1;
    var i = Math.min(n - 1, Math.floor(t * n));
    var f = t * n - i;
    var a = COLORMAP_STOPS[i], b = COLORMAP_STOPS[i + 1];
    return [
      Math.round(a[0] + f * (b[0] - a[0])),
      Math.round(a[1] + f * (b[1] - a[1])),
      Math.round(a[2] + f * (b[2] - a[2])),
    ];
  }

  function cmColor(intensity) {
    var rgb = colormap(intensity);
    return 'rgb(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ')';
  }

  // Custom plugin: draw count labels at cell centres.
  var cmLabelsPlugin = {
    id: 'cmLabels',
    afterDatasetsDraw: function (chart) {
      var ctx2  = chart.ctx;
      var area  = chart.chartArea;
      if (!area) return;
      var n = chart._cmN;
      var maxVal = chart._cmMax;
      var fontSize = Math.max(9, Math.min(14,
        Math.floor(Math.min(area.width, area.height) / n * 0.32)));
      chart.getDatasetMeta(0).data.forEach(function (el, i) {
        var d = chart.data.datasets[0].data[i];
        if (!d) return;
        var cp = el.getCenterPoint ? el.getCenterPoint()
                                   : el.getProps(['x', 'y'], true);
        var intensity = maxVal > 0 ? d.v / maxVal : 0;
        ctx2.save();
        ctx2.fillStyle = intensity < 0.45 ? '#fff' : '#1a1a2e';
        ctx2.font = 'bold ' + fontSize + 'px system-ui,sans-serif';
        ctx2.textAlign = 'center';
        ctx2.textBaseline = 'middle';
        ctx2.fillText(d.v, cp.x, cp.y);
        ctx2.restore();
      });
    },
  };

  // Custom plugin: draw a vertical gradient legend bar on the right.
  var cmLegendPlugin = {
    id: 'cmLegend',
    afterDraw: function (chart) {
      var ctx2   = chart.ctx;
      var area   = chart.chartArea;
      if (!area) return;
      var maxVal = chart._cmMax;
      var legendW = 60;

      var barX = area.right + 12;
      var barY = area.top;
      var barW = 14;
      var barH = area.bottom - area.top;

      // Gradient from bottom (0 = dark purple) to top (max = yellow)
      var grad = ctx2.createLinearGradient(0, barY + barH, 0, barY);
      COLORMAP_STOPS.forEach(function (stop, i) {
        grad.addColorStop(
          i / (COLORMAP_STOPS.length - 1),
          'rgb(' + stop[0] + ',' + stop[1] + ',' + stop[2] + ')'
        );
      });

      ctx2.save();
      ctx2.fillStyle = grad;
      ctx2.fillRect(barX, barY, barW, barH);
      ctx2.strokeStyle = '#d1d5db';
      ctx2.lineWidth = 1;
      ctx2.strokeRect(barX, barY, barW, barH);

      var ticks = [
        { t: 0,   label: '0',                     y: barY + barH },
        { t: 0.5, label: Math.round(maxVal / 2),  y: barY + barH / 2 },
        { t: 1,   label: maxVal,                  y: barY },
      ];
      ctx2.fillStyle  = '#6b7280';
      ctx2.font       = '10px system-ui,sans-serif';
      ctx2.textAlign  = 'left';
      ticks.forEach(function (tick) {
        ctx2.strokeStyle = '#9ca3af';
        ctx2.beginPath();
        ctx2.moveTo(barX + barW, tick.y);
        ctx2.lineTo(barX + barW + 4, tick.y);
        ctx2.stroke();
        ctx2.fillStyle    = '#6b7280';
        ctx2.textBaseline = tick.t === 0 ? 'bottom'
                          : tick.t === 1 ? 'top' : 'middle';
        ctx2.fillText(tick.label, barX + barW + 6, tick.y);
      });

      ctx2.restore();
    },
  };

  function renderMatrix(wrap, runFile, labels, matrix) {
    var title   = wrap.querySelector('.confusion-matrix-title');
    var canvas  = wrap.querySelector('.confusion-matrix-canvas');

    title.textContent = 'Confusion matrix — ' + runFile;

    var existingChart = cmCharts.get(canvas);
    if (existingChart) { existingChart.destroy(); }

    var maxVal = 0;
    matrix.forEach(function (row) {
      row.forEach(function (v) { if (v > maxVal) maxVal = v; });
    });

    var data = [];
    matrix.forEach(function (row, i) {
      row.forEach(function (val, j) {
        data.push({ x: labels[j], y: labels[i], v: val });
      });
    });

    var n = labels.length;
    var minCellPx = 52;
    var legendW   = 60;

    var containerEl = wrap.querySelector('.confusion-matrix-container');
    containerEl.style.height = (n * minCellPx + 80) + 'px';

    var chart = new Chart(canvas, {
      type: 'matrix',
      data: {
        datasets: [{
          label: 'Count',
          data: data,
          backgroundColor: function (ctx) {
            var item = ctx.dataset.data[ctx.dataIndex];
            var val  = item ? item.v : 0;
            var intensity = maxVal > 0 ? val / maxVal : 0;
            return cmColor(intensity);
          },
          borderColor: 'rgba(209,213,219,0.4)',
          borderWidth: 1,
          width: function (ctx) {
            var a = ctx.chart.chartArea;
            return a ? (a.width / n) - 1 : minCellPx;
          },
          height: function (ctx) {
            var a = ctx.chart.chartArea;
            return a ? (a.height / n) - 1 : minCellPx;
          },
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        layout: { padding: { right: legendW } },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: function () { return ''; },
              label: function (ctx) {
                var d = ctx.dataset.data[ctx.dataIndex];
                return ['True: ' + d.y, 'Predicted: ' + d.x, 'Count: ' + d.v];
              },
            },
          },
        },
        scales: {
          x: {
            type: 'category',
            labels: labels,
            offset: true,
            position: 'top',
            title: { display: true, text: 'Predicted', font: { weight: '600' } },
            grid: { display: false },
            ticks: { font: { size: 12 }, maxRotation: 30 },
          },
          y: {
            type: 'category',
            labels: labels.slice().reverse(),
            offset: true,
            title: { display: true, text: 'True', font: { weight: '600' } },
            grid: { display: false },
            ticks: { font: { size: 12 } },
          },
        },
      },
      plugins: [cmLabelsPlugin, cmLegendPlugin],
    });

    // Attach metadata used by plugins
    chart._cmN   = n;
    chart._cmMax = maxVal;

    cmCharts.set(canvas, chart);
    wrap.hidden = false;
  }

  // ── Public initialiser ─────────────────────────────────────────────────────

  global.initEvals = function (sections, evalsDir, runsDirs) {
    evalsDir = evalsDir || '';
    runsDirs = runsDirs || [];

    // ── Dir setup panel ──────────────────────────────────────────────────────

    var setupPanel = document.getElementById('eval-setup-panel');
    var dirInput   = document.getElementById('eval-dir-input');
    var dirBtn     = document.getElementById('eval-dir-btn');
    var dirError   = document.getElementById('eval-dir-error');
    var filterBar  = document.getElementById('eval-filter-bar');

    if (dirBtn) {
      dirBtn.addEventListener('click', function () {
        var dir = dirInput ? dirInput.value.trim() : '';
        if (!dir) return;
        dirBtn.disabled = true;
        dirError.hidden = true;
        fetch('/evals/configure', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ dir: dir }),
        })
          .then(function (r) { return r.json(); })
          .then(function (data) {
            dirBtn.disabled = false;
            if (data.error) {
              dirError.textContent = data.error;
              dirError.hidden = false;
            } else {
              window.location.reload();
            }
          })
          .catch(function (err) {
            dirBtn.disabled = false;
            dirError.textContent = 'Erro: ' + err;
            dirError.hidden = false;
          });
      });

      // Allow Enter key in the input
      if (dirInput) {
        dirInput.addEventListener('keydown', function (e) {
          if (e.key === 'Enter') dirBtn.click();
        });
      }
    }

    // "Trocar pasta de avaliações" button — unhides the setup panel
    var changeDirBtn = document.getElementById('eval-change-dir-btn');
    if (changeDirBtn) {
      changeDirBtn.addEventListener('click', function () {
        if (setupPanel) {
          setupPanel.hidden = false;
          setupPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          if (dirInput) dirInput.focus();
        }
      });
    }

    // ── Map picker panel ─────────────────────────────────────────────────────

    var mapPanel   = document.getElementById('eval-map-panel');
    var mapName    = document.getElementById('eval-map-name');
    var mapSelect  = document.getElementById('eval-map-select');
    var mapConfirm = document.getElementById('eval-map-confirm');
    var mapCancel  = document.getElementById('eval-map-cancel');
    var mapError   = document.getElementById('eval-map-error');

    var pendingSpecId = null;

    function showMapPicker(specId, specName) {
      pendingSpecId = specId;
      if (mapName)  mapName.textContent = specName;
      if (mapError) mapError.hidden = true;

      // Reset select to placeholder and mark already-used dirs
      if (mapSelect) {
        mapSelect.value = '';
        Array.from(mapSelect.options).forEach(function (opt) {
          if (!opt.value) return; // skip placeholder
          var usedBy = sections.find(function (s) {
            return s.mapped && s.run_dir === opt.value && s.id !== specId;
          });
          opt.disabled = !!usedBy;
        });
      }

      if (mapPanel) {
        mapPanel.hidden = false;
        mapPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }

    function hideMapPicker() {
      if (mapPanel) mapPanel.hidden = true;
      pendingSpecId = null;
    }

    if (mapCancel) {
      mapCancel.addEventListener('click', hideMapPicker);
    }

    if (mapConfirm) {
      mapConfirm.addEventListener('click', function () {
        var specId  = pendingSpecId;
        var runsDir = mapSelect ? mapSelect.value : '';
        if (!specId || !runsDir) {
          if (mapError) {
            mapError.textContent = 'Selecione uma pasta antes de confirmar.';
            mapError.hidden = false;
          }
          return;
        }

        // Lock the entire page while the request is in flight
        var overlay = null;

        function lockPage() {
          document.querySelectorAll('.eval-filter-btn').forEach(function (b) {
            b.disabled = true;
          });
          if (mapConfirm) mapConfirm.disabled = true;
          if (mapCancel)  mapCancel.disabled  = true;
          if (mapSelect)  mapSelect.disabled  = true;
          if (mapConfirm) mapConfirm.textContent = 'Carregando…';
          overlay = document.createElement('div');
          overlay.className = 'page-loading-overlay';
          overlay.innerHTML = '<div class="page-loading-spinner">Carregando…</div>';
          document.body.appendChild(overlay);
        }

        function unlockPage() {
          document.querySelectorAll('.eval-filter-btn').forEach(function (b) {
            b.disabled = false;
          });
          if (mapConfirm) mapConfirm.disabled = false;
          if (mapCancel)  mapCancel.disabled  = false;
          if (mapSelect)  mapSelect.disabled  = false;
          if (mapConfirm) mapConfirm.textContent = 'Confirmar';
          if (overlay) { overlay.remove(); overlay = null; }
        }

        lockPage();
        if (mapError) mapError.hidden = true;

        fetch('/evals/map', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ spec_id: specId, runs_dir: runsDir }),
        })
          .then(function (r) { return r.json(); })
          .then(function (data) {
            if (data.error) {
              unlockPage();
              mapError.textContent = data.error;
              mapError.hidden = false;
            } else {
              // Stay locked — page is about to reload
              window.location.reload();
            }
          })
          .catch(function (err) {
            unlockPage();
            mapError.textContent = 'Erro: ' + err;
            mapError.hidden = false;
          });
      });
    }

    // ── Section toggle buttons ───────────────────────────────────────────────

    document.querySelectorAll('.eval-filter-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var targetId  = btn.dataset.target;
        var isMapped  = btn.dataset.mapped === 'true';
        var sectionEl = document.getElementById(targetId);
        var isActive  = btn.getAttribute('aria-pressed') === 'true';

        // Unmapped: show map picker (or setup panel if no dir configured)
        if (!isMapped) {
          if (!evalsDir) {
            if (setupPanel) {
              setupPanel.hidden = false;
              setupPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            }
          } else {
            var sec = sections.find(function (s) { return s.id === targetId; });
            showMapPicker(targetId, sec ? sec.name : targetId);
          }
          return;
        }

        // Mapped: toggle section visibility
        if (isActive) {
          btn.setAttribute('aria-pressed', 'false');
          sectionEl.hidden = true;
          // Clear selected row and confusion matrix
          sectionEl.querySelectorAll('.eval-run-row.selected').forEach(function (r) {
            r.classList.remove('selected');
          });
          var wrap = sectionEl.querySelector('.confusion-matrix-wrap');
          if (wrap) wrap.hidden = true;
        } else {
          btn.setAttribute('aria-pressed', 'true');
          sectionEl.hidden = false;

          var sectionData  = sections.find(function (s) { return s.id === targetId; });
          var sectionIndex = sections.indexOf(sectionData);
          var canvasId     = 'chart-' + (sectionIndex + 1);

          if (sectionData && !charts[canvasId]) {
            buildChart(canvasId, sectionData, 'f1');
          }
        }
      });
    });

    // ── Remap buttons (change .runs folder for a mapped section) ────────────

    document.querySelectorAll('.eval-remap-btn').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var targetId = btn.dataset.target;
        var sec = sections.find(function (s) { return s.id === targetId; });
        showMapPicker(targetId, sec ? sec.name : targetId);
      });
    });

    // ── Hide confusion matrix when the data table is collapsed ───────────────

    document.querySelectorAll('.eval-table-details').forEach(function (details) {
      details.addEventListener('toggle', function () {
        if (!details.open) {
          var sectionEl = details.closest('.eval-section');
          sectionEl.querySelectorAll('.eval-run-row.selected').forEach(function (r) {
            r.classList.remove('selected');
          });
          var wrap = sectionEl.querySelector('.confusion-matrix-wrap');
          if (wrap) wrap.hidden = true;
        }
      });
    });

    // ── Per-section metric buttons ───────────────────────────────────────────

    document.querySelectorAll('.eval-section').forEach(function (sectionEl) {
      var sectionId    = sectionEl.id;
      var sectionData  = sections.find(function (s) { return s.id === sectionId; });
      var sectionIndex = sections.indexOf(sectionData);
      var canvasId     = 'chart-' + (sectionIndex + 1);

      sectionEl.querySelectorAll('.eval-metric-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
          sectionEl.querySelectorAll('.eval-metric-btn').forEach(function (b) {
            b.setAttribute('aria-pressed', 'false');
          });
          btn.setAttribute('aria-pressed', 'true');
          setChartMetric(canvasId, btn.dataset.metric);
        });
      });
    });

    // ── Confusion matrix row click ───────────────────────────────────────────

    document.querySelectorAll('.eval-run-row').forEach(function (row) {
      row.addEventListener('click', function () {
        var sectionEl = row.closest('.eval-section');
        var wrap      = sectionEl.querySelector('.confusion-matrix-wrap');
        var runDir    = row.dataset.dir;
        var runFile   = row.dataset.file;

        // Deselect if same row clicked again
        if (row.classList.contains('selected')) {
          row.classList.remove('selected');
          wrap.hidden = true;
          return;
        }

        // Deselect any previously selected row in this section
        sectionEl.querySelectorAll('.eval-run-row.selected').forEach(function (r) {
          r.classList.remove('selected');
        });
        row.classList.add('selected');

        var loadingEl   = wrap.querySelector('.confusion-matrix-loading');
        var errorEl     = wrap.querySelector('.confusion-matrix-error');
        var containerEl = wrap.querySelector('.confusion-matrix-container');
        loadingEl.hidden   = false;
        errorEl.hidden     = true;
        containerEl.hidden = true;
        wrap.hidden        = false;

        fetch('/evals/confusion-matrix?dir=' + encodeURIComponent(runDir)
              + '&file=' + encodeURIComponent(runFile))
          .then(function (r) { return r.json(); })
          .then(function (data) {
            loadingEl.hidden = true;
            if (data.error) {
              errorEl.textContent = 'Erro: ' + data.error;
              errorEl.hidden = false;
            } else {
              containerEl.hidden = false;
              renderMatrix(wrap, runFile, data.labels, data.matrix);
            }
          })
          .catch(function (err) {
            loadingEl.hidden = true;
            errorEl.textContent = 'Erro ao carregar: ' + err;
            errorEl.hidden = false;
          });
      });
    });
  };

}(window));
