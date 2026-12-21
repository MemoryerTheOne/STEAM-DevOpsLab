<?php
declare(strict_types=1);

header('Content-Type: application/json; charset=utf-8');

$origin = $_SERVER['HTTP_ORIGIN'] ?? '';
if ($origin === (getenv('CORS_ORIGIN') ?: 'http://localhost:4200')) {
    header('Access-Control-Allow-Origin: ' . $origin);
    header('Vary: Origin');
    header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
    header('Access-Control-Allow-Headers: Content-Type');
}
if ($_SERVER['REQUEST_METHOD'] === 'OPTIONS') {
    http_response_code(204);
    exit;
}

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

if (in_array($action, ['run', 'results'], true)) {
    $method = $action === 'run' ? 'POST' : 'GET';
    if ($_SERVER['REQUEST_METHOD'] !== $method) {
        http_response_code(405);
        header('Allow: ' . $method);
        exit('{"error":"Method not allowed"}');
    }
    $options = ['method' => $method, 'timeout' => 45];
    if ($method === 'POST') {
        $body = file_get_contents('php://input', false, null, 0, 4097);
        $data = json_decode($body);
        if (strlen($body) > 4096 || !is_object($data) || in_array(null, (array)$data, true)
            || ($data->dataset ?? 'Beauty') !== 'Beauty'
            || !in_array($data->rounds ?? 3, [1, 2, 3, 5], true)
            || !in_array($data->seq_idx ?? 0, range(0, 9), true)
            || !in_array($data->rollback_level ?? 'seq', ['seq', 'edit'], true)) {
            http_response_code(422);
            exit('{"error":"Invalid Beauty inference parameters"}');
        }
        foreach (['rollback', 'pop_aware', 'graph_check'] as $key) {
            if (property_exists($data, $key) && !is_bool($data->$key)) {
                http_response_code(422);
                exit('{"error":"Expected boolean switches"}');
            }
        }
        $options['header'] = 'Content-Type: application/json';
        $options['content'] = $body;
    }
    $ctx = stream_context_create(['http' => $options]);
    $resp = @file_get_contents(rtrim($backendUrl, '/') . '/api/' . $action, false, $ctx);
    if ($resp === false) {
        http_response_code(502);
        exit('{"error":"Model unavailable"}');
    }
    echo $resp;
    exit;
}

http_response_code(400);
echo json_encode(['error' => 'Unsupported action']);
