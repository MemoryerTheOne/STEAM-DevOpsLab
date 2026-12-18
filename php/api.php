<?php
declare(strict_types=1);

header('Content-Type: application/json; charset=utf-8');

$csvPath = getenv('STEAM_CSV_PATH') ?: __DIR__ . '/../experiments_results.csv';
$backendUrl = getenv('STEAM_BACKEND_URL') ?: 'http://127.0.0.1:8080';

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

if ($action === 'csv') {
    $rows = [];
    if (file_exists($csvPath) && ($handle = fopen($csvPath, 'r')) !== false) {
        $headers = fgetcsv($handle);
        if ($headers !== false) {
            while (($data = fgetcsv($handle)) !== false) {
                if (count($data) === count($headers)) {
                    $rows[] = array_combine($headers, $data);
                }
            }
        }
        fclose($handle);
    }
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
