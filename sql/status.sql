-- Forecasts by date and status, issued method only
SELECT origin, MIN(issued_at) AS issued_at, model,
       SUM(status = 'scored') AS scored, SUM(status = 'pending') AS pending, SUM(status = 'missing') AS missing, SUM(status = 'unavailable') AS unavailable
FROM forecast_status WHERE is_champion = 1 GROUP BY origin, model ORDER BY origin DESC;

-- Refused forecasts
SELECT origin, model, reason, COUNT(*) AS forecasts, MIN(rejected_at) AS first_refused_at
FROM rejected GROUP BY origin, model, reason ORDER BY origin DESC, model;

-- Issued method against the last count, same keys
SELECT c.origin, COUNT(*) AS forecasts, ROUND(AVG(c.wis), 1) AS issued_wis, ROUND(AVG(b.wis), 1) AS last_count_wis,
       ROUND(100.0 * (AVG(c.wis) / AVG(b.wis) - 1), 1) AS percent_worse, ROUND(100.0 * AVG(c.in_95), 1) AS held_by_95_range
FROM forecast_status c JOIN forecast_status b USING (origin, location, horizon)
WHERE c.is_champion = 1 AND b.model = 'persistence' AND b.arm = 'original' AND c.status = 'scored' AND b.status = 'scored'
GROUP BY c.origin ORDER BY c.origin DESC;

-- Every method, all scored dates
SELECT arm, model, COUNT(*) AS forecasts, COUNT(DISTINCT origin) AS dates, ROUND(AVG(wis), 1) AS wis, ROUND(100.0 * AVG(in_95), 1) AS held_by_95_range
FROM forecast_status WHERE status = 'scored' GROUP BY arm, model ORDER BY wis;
