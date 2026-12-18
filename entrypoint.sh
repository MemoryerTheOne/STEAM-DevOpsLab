#!/bin/sh
set -e

# Start PHP Experiment Portal on port 8081 in the background
php -S 0.0.0.0:8081 -t /app/php &

# Start Python Core i7 --lite backend + Angular frontend on port 8080
exec python server.py --port 8080
