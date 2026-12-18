<?php
declare(strict_types=1);

$csvPath = getenv('STEAM_CSV_PATH') ?: __DIR__ . '/../experiments_results.csv';
$rows = [];
if (file_exists($csvPath) && ($handle = fopen($csvPath, 'r')) !== false) {
    $headers = fgetcsv($handle, 0, ',', '"', '\\');
    if ($headers !== false) {
        while (($data = fgetcsv($handle, 0, ',', '"', '\\')) !== false) {
            if (count($data) === count($headers)) {
                $rows[] = array_combine($headers, $data);
            }
        }
    }
    fclose($handle);
}

$datasetFilter = $_GET['dataset'] ?? 'ALL';
$suiteFilter = $_GET['suite'] ?? 'ALL';

$filtered = array_values(array_filter($rows, static function (array $r) use ($datasetFilter, $suiteFilter): bool {
    if ($datasetFilter !== 'ALL' && ($r['dataset'] ?? '') !== $datasetFilter) {
        return false;
    }
    if ($suiteFilter !== 'ALL' && ($r['suite'] ?? '') !== $suiteFilter) {
        return false;
    }
    return true;
}));

$datasets = array_values(array_unique(array_column($rows, 'dataset')));
$suites = array_values(array_unique(array_column($rows, 'suite')));
$hostName = explode(':', $_SERVER['HTTP_HOST'] ?? 'localhost')[0];
$studioUrl = 'http://' . $hostName . ':8080';
?>
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>STEAM PHP Experiment Portal</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .wrap { max-width: 1100px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 22px; }
    .pill { background: #1e293b; border: 1px solid #334155; padding: 6px 12px; border-radius: 999px; font-size: 13px; color: #94a3b8; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; margin-bottom: 20px; }
    form.filters { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    select, button { background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 8px; padding: 6px 10px; }
    button { background: #4f46e5; border-color: #4f46e5; cursor: pointer; font-weight: 600; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }
    th { color: #94a3b8; font-weight: 600; }
    a { color: #38bdf8; text-decoration: none; }
    pre { background: #0f172a; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 12px; color: #cbd5e1; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>STEAM PHP Experiment &amp; Report Portal</h1>
        <div style="color:#94a3b8;font-size:13px;">Server-side PHP <?= htmlspecialchars(PHP_VERSION) ?> viewer &amp; proxy for Core i7 <code>--lite</code> backend</div>
      </div>
      <div class="pill">
        <a href="<?= htmlspecialchars($studioUrl) ?>" target="_blank">Open Angular Studio (:8080)</a> &middot;
        <a href="api.php?action=summary" target="_blank">Summary JSON</a> &middot;
        <a href="api.php?action=csv" target="_blank">CSV JSON</a>
      </div>
    </header>

    <div class="card">
      <h3 style="margin-top:0;">Live Core i7 <code>--lite</code> Inference (via PHP Proxy)</h3>
      <div class="filters">
        <label>Dataset:
          <select id="runDataset">
            <option value="Beauty">Beauty</option>
            <option value="Sports">Sports</option>
            <option value="Yelp">Yelp</option>
          </select>
        </label>
        <label>Rounds:
          <select id="runRounds">
            <option value="1">1</option>
            <option value="2">2</option>
            <option value="3" selected>3</option>
            <option value="5">5</option>
          </select>
        </label>
        <label><input type="checkbox" id="runRollback" checked /> Rollback</label>
        <label><input type="checkbox" id="runPopAware" checked /> Pop-Aware</label>
        <label><input type="checkbox" id="runGraphCheck" checked /> Graph</label>
        <button type="button" onclick="runViaPhp()">Run via PHP Proxy</button>
      </div>
      <pre id="runOutput" style="display:none; margin-top:12px;"></pre>
    </div>

    <div class="card">
      <form method="get" class="filters">
        <label>Dataset:
          <select name="dataset">
            <option value="ALL">ALL</option>
            <?php foreach ($datasets as $d): ?>
              <option value="<?= htmlspecialchars((string)$d) ?>" <?= $datasetFilter === $d ? 'selected' : '' ?>><?= htmlspecialchars((string)$d) ?></option>
            <?php endforeach; ?>
          </select>
        </label>
        <label>Suite:
          <select name="suite">
            <option value="ALL">ALL</option>
            <?php foreach ($suites as $s): ?>
              <option value="<?= htmlspecialchars((string)$s) ?>" <?= $suiteFilter === $s ? 'selected' : '' ?>><?= htmlspecialchars((string)$s) ?></option>
            <?php endforeach; ?>
          </select>
        </label>
        <button type="submit">Filter</button>
        <span class="pill"><?= count($filtered) ?> row(s)</span>
      </form>
    </div>

    <div class="card" style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Suite</th>
            <th>Dataset</th>
            <th>Variant</th>
            <th>Split</th>
            <th>Seed</th>
            <th>HR@5</th>
            <th>HR@10</th>
            <th>MRR@5</th>
            <th>MRR@10</th>
            <th>Runtime (s)</th>
          </tr>
        </thead>
        <tbody>
          <?php if (empty($filtered)): ?>
            <tr><td colspan="10">No experiment rows found in <code>experiments_results.csv</code>.</td></tr>
          <?php else: ?>
            <?php foreach ($filtered as $r): ?>
              <tr>
                <td><?= htmlspecialchars((string)($r['suite'] ?? '')) ?></td>
                <td><?= htmlspecialchars((string)($r['dataset'] ?? '')) ?></td>
                <td><?= htmlspecialchars((string)($r['variant'] ?? '')) ?></td>
                <td><?= htmlspecialchars((string)($r['split'] ?? '')) ?></td>
                <td><?= htmlspecialchars((string)($r['seed'] ?? '')) ?></td>
                <td><?= number_format((float)($r['hr@5'] ?? 0), 4) ?></td>
                <td><?= number_format((float)($r['hr@10'] ?? 0), 4) ?></td>
                <td><?= number_format((float)($r['mrr@5'] ?? 0), 4) ?></td>
                <td><?= number_format((float)($r['mrr@10'] ?? 0), 4) ?></td>
                <td><?= htmlspecialchars((string)($r['runtime_sec'] ?? '')) ?></td>
              </tr>
            <?php endforeach; ?>
          <?php endif; ?>
        </tbody>
      </table>
    </div>
  </div>
  <script>
    async function runViaPhp() {
      const out = document.getElementById('runOutput');
      out.style.display = 'block';
      out.textContent = 'Running Core i7 --lite inference...';
      const resp = await fetch('api.php?action=run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: document.getElementById('runDataset').value,
          rounds: Number(document.getElementById('runRounds').value),
          rollback: document.getElementById('runRollback').checked,
          pop_aware: document.getElementById('runPopAware').checked,
          graph_check: document.getElementById('runGraphCheck').checked,
        }),
      });
      const data = await resp.json();
      out.textContent = JSON.stringify({
        mode: data.mode,
        dataset: data.dataset,
        runtime_ms: data.runtime_ms,
        round_stats: data.round_stats,
        top_5_recommendations: data.recommendations,
      }, null, 2);
    }
  </script>
</body>
</html>
