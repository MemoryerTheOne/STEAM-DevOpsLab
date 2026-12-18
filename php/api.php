<?php
declare(strict_types=1);

header('Content-Type: application/json; charset=utf-8');

$csvPath = getenv('STEAM_CSV_PATH') ?: __DIR__ . '/../experiments_results.csv';
$backendUrl = getenv('STEAM_BACKEND_URL') ?: 'http://127.0.0.1:8080';

function readExperimentCsv(string $csvPath): array
{
    $rows = [];
    if (!file_exists($csvPath) || ($handle = fopen($csvPath, 'r')) === false) {
        return $rows;
    }
    $headers = fgetcsv($handle, 0, ',', '"', '\\');
    if ($headers !== false) {
        while (($data = fgetcsv($handle, 0, ',', '"', '\\')) !== false) {
            if (count($data) === count($headers)) {
                $rows[] = array_combine($headers, $data);
            }
        }
    }
    fclose($handle);
    return $rows;
}

$action = $_GET['action'] ?? 'summary';

if ($action === 'health') {
    echo json_encode([
        'status' => 'ok',
        'service' => 'steam-php-portal',
        'php_version' => PHP_VERSION,
        'csv_exists' => file_exists($csvPath),
        'backend_url' => $backendUrl,
    ]);
    exit;
}

if ($action === 'summary') {
    $rows = readExperimentCsv($csvPath);
    $datasets = array_values(array_unique(array_column($rows, 'dataset')));
    $suites = array_values(array_unique(array_column($rows, 'suite')));
    $bestHr10 = 0.0;
    $bestMrr10 = 0.0;
    foreach ($rows as $r) {
        $bestHr10 = max($bestHr10, (float)($r['hr@10'] ?? 0));
        $bestMrr10 = max($bestMrr10, (float)($r['mrr@10'] ?? 0));
    }
    echo json_encode([
        'status' => 'ok',
        'total_rows' => count($rows),
        'datasets' => $datasets,
        'suites' => $suites,
        'best_hr10' => $bestHr10,
        'best_mrr10' => $bestMrr10,
    ]);
    exit;
}

if ($action === 'csv') {
    $rows = readExperimentCsv($csvPath);
    echo json_encode(['count' => count($rows), 'rows' => $rows]);
    exit;
}

if ($action === 'run' && $_SERVER['REQUEST_METHOD'] === 'POST') {
    $rawBody = file_get_contents('php://input') ?: '{}';
    $ctx = stream_context_create([
        'http' => [
            'method' => 'POST',
            'header' => "Content-Type: application/json\r\n",
            'content' => $rawBody,
            'timeout' => 30,
        ],
    ]);
    $resp = @file_get_contents(rtrim($backendUrl, '/') . '/api/run', false, $ctx);
    if ($resp === false) {
        http_response_code(502);
        echo json_encode(['error' => 'Failed to reach Python Core i7 backend at ' . $backendUrl]);
        exit;
    }
    echo $resp;
    exit;
}

http_response_code(400);
echo json_encode(['error' => 'Unsupported action']);
