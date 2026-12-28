"""eICU-CRD 2.0: per in-hospital-death stay, true death time, start of calendar day of death, and all vital-record hours.
Outputs patient-level derived data to data/derived/eicu_deathtime.parquet (git-ignored); prints aggregates only.
"""
import os
import sys
import time
import duckdb

E = os.environ.get("EICU_DIR")
if not E:
    sys.exit("EICU_DIR is not set (path to eICU-CRD 2.0 raw dir)")
ROOT = os.environ.get("PF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTD = f"{ROOT}/data/derived"
os.makedirs(OUTD, exist_ok=True)

con = duckdb.connect()
con.execute("SET threads=16; SET memory_limit='48GB'; SET preserve_insertion_order=false; SET enable_progress_bar=false")
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def rd(name):
    return f"read_csv('{E}/{name}.csv.gz', header=true, quote='\"', strict_mode=false, sample_size=200000)"


con.execute(f"""
CREATE TABLE dead AS
SELECT c.stay_id, c.t_death_h AS cohort_death_h,
       p.hospitaldischargeoffset AS hoff,
       p.hospitaldischargeoffset / 60.0 AS death_h_true,
       p.hospitaldischargeoffset / 60.0
         - (hour(try_cast(p.hospitaldischargetime24 AS TIME)) * 60 + minute(try_cast(p.hospitaldischargetime24 AS TIME))) / 60.0
         AS day_start_h,
       p.unitdischargeoffset / 60.0 AS unit_disch_h,
       (p.unitdischargestatus = 'Expired') AS died_in_unit
FROM read_parquet('{ROOT}/data/eicu_cohort72.parquet') c
JOIN (SELECT patientunitstayid, hospitaldischargeoffset, hospitaldischargetime24, hospitaldischargestatus,
             unitdischargeoffset, unitdischargestatus FROM {rd('patient')}) p
  ON p.patientunitstayid = c.stay_id
WHERE c.t_death_h IS NOT NULL""")
log(f"dead stays: {con.execute('SELECT count(*) FROM dead').fetchone()[0]}")

con.execute(f"""
CREATE TABLE vp AS
SELECT v.patientunitstayid stay_id, v.observationoffset o
FROM {rd('vitalPeriodic')} v SEMI JOIN dead d ON d.stay_id = v.patientunitstayid
WHERE v.observationoffset >= 0 AND (v.heartrate IS NOT NULL OR v.respiration IS NOT NULL OR v.sao2 IS NOT NULL
  OR v.temperature IS NOT NULL OR v.systemicsystolic IS NOT NULL OR v.systemicdiastolic IS NOT NULL)""")
log("vitalPeriodic done")
con.execute(f"""
CREATE TABLE va AS
SELECT v.patientunitstayid stay_id, v.observationoffset o
FROM {rd('vitalAperiodic')} v SEMI JOIN dead d ON d.stay_id = v.patientunitstayid
WHERE v.observationoffset >= 0 AND (v.noninvasivesystolic IS NOT NULL OR v.noninvasivediastolic IS NOT NULL)""")
log("vitalAperiodic done")
con.execute(f"""
CREATE TABLE nc AS
SELECT n.patientunitstayid stay_id, n.nursingchartoffset o
FROM {rd('nurseCharting')} n SEMI JOIN dead d ON d.stay_id = n.patientunitstayid
WHERE n.nursingchartoffset >= 0
  AND n.nursingchartcelltypevalname IN ('Temperature (C)', 'Heart Rate', 'Respiratory Rate', 'O2 Saturation',
                                        'Non-Invasive BP Systolic', 'Non-Invasive BP Diastolic')
  AND n.nursingchartvalue IS NOT NULL AND trim(n.nursingchartvalue) <> ''""")
log("nurseCharting done")

con.execute(f"""
COPY (
  WITH allv AS (SELECT * FROM vp UNION ALL SELECT * FROM va UNION ALL SELECT * FROM nc),
  agg AS (
    SELECT a.stay_id, max(a.o) / 60.0 AS last_vital_h,
           list_sort(list(DISTINCT CAST(floor(a.o / 60.0) AS SMALLINT))) AS vital_hours
    FROM allv a JOIN dead d USING (stay_id) WHERE a.o <= d.hoff GROUP BY a.stay_id)
  SELECT d.stay_id, d.death_h_true, d.day_start_h, d.unit_disch_h, d.died_in_unit,
         g.last_vital_h, g.vital_hours, coalesce(len(g.vital_hours), 0) AS n_vital_hours
  FROM dead d LEFT JOIN agg g USING (stay_id) ORDER BY d.stay_id
) TO '{OUTD}/eicu_deathtime.parquet' (FORMAT parquet)""")
log("written")

r = con.execute(f"""
WITH t AS (SELECT t.*, d.cohort_death_h FROM read_parquet('{OUTD}/eicu_deathtime.parquet') t JOIN dead d USING (stay_id))
SELECT count(*), max(abs(death_h_true - cohort_death_h)),
       count(last_vital_h),
       quantile_cont(death_h_true - last_vital_h, [0.25, 0.5, 0.75]),
       avg(CASE WHEN last_vital_h IS NOT NULL THEN (last_vital_h >= day_start_h - 24)::INT END),
       avg(died_in_unit::INT)
FROM t""").fetchone()
log(f"n dead stays = {r[0]}; with >=1 vital record = {r[2]}")
log(f"max |death_h_true - cohort t_death_h| = {r[1]:.4g} h")
log(f"death_h_true - last_vital_h (h): Q1={r[3][0]:.2f} median={r[3][1]:.2f} Q3={r[3][2]:.2f}")
log(f"share last vital on death date or day before = {r[4]:.3f}")
log(f"share died in unit = {r[5]:.3f}")
