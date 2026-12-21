FROM php:8.3-cli AS check
COPY php/*.php /src/
RUN php -l /src/api.php && php -l /src/index.php
FROM php:8.3-apache
COPY --from=check /src/ /var/www/html/
COPY experiments_results.csv /var/www/experiments_results.csv
