"""
Graph retrieval layer: a library of parameterised Cypher templates.

Rules (brief section 2):
  * the language model never writes Cypher; every query below is fixed text,
  * user text is never concatenated into Cypher: everything variable is a $parameter,
  * Milestone 2 labels, relationships and directions are used unchanged:
        (Race)-[:AT_CIRCUIT]->(Circuit)     (Race)-[:IN_SEASON]->(Season)
        (Result)-[:FOR_RACE]->(Race)        (Result)-[:BY_DRIVER]->(Driver)
        (Result)-[:FOR_CONSTRUCTOR]->(Constructor)   (Result)-[:HAS_STATUS]->(Status)
        (Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...)
        (PitStop)-[:FOR_RACE|BY_DRIVER]->(...)
  * every template returns named columns and ends with LIMIT or an aggregation.

Each template may also have a `graph` query (same parameters) that returns the paths behind the
answer, so the interface can draw the subgraph (nodes, edges, relationship statements).
"""
from dataclasses import dataclass, field
from typing import Optional

# Constant lists passed as parameters (never user text).
NON_START = ['Did not qualify', 'Did not prequalify', 'Withdrew', '107% Rule']
MECHANICAL = ['Engine', 'Gearbox', 'Transmission', 'Clutch', 'Hydraulics', 'Electrical', 'Radiator',
              'Suspension', 'Brakes', 'Differential', 'Overheating', 'Mechanical', 'Driveshaft',
              'Fuel pressure', 'Water pressure', 'Throttle', 'Steering', 'Technical', 'Electronics',
              'Heat shield fire', 'Exhaust', 'Oil leak', 'Water leak', 'Fuel pump', 'Track rod',
              'Oil pressure', 'Engine fire', 'Wheel rim', 'Pneumatics', 'Wheel bearing', 'Fuel system',
              'Oil line', 'Launch control', 'Power loss', 'Vibrations', 'Drivetrain', 'Ignition',
              'Chassis', 'Battery', 'Halfshaft', 'Crankshaft', 'Alternator', 'Oil pump', 'Fuel leak',
              'Injection', 'Distributor', 'Turbo', 'CV joint', 'Water pump', 'Spark plugs', 'Fuel pipe',
              'Oil pipe', 'Axle', 'Water pipe', 'Magneto', 'Supercharger', 'Engine misfire', 'Power Unit',
              'ERS', 'Brake duct', 'Cooling system']
CONSTANTS = {'non_start': NON_START, 'mechanical': MECHANICAL}

DATA_COVERAGE = "The knowledge graph covers World Championship seasons 1950-2024 (the Milestone 2 CSVs)."

# A reusable year / circuit / Grand-Prix filter (all optional parameters; NULL = no filter)
RACE_FILTER = """($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
  AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)
  AND ($gp_name IS NULL OR race.name = $gp_name)"""


@dataclass
class Template:
    id: str
    intent: str
    description: str
    cypher: str
    required: list                      # slot names that must be filled
    optional: list = field(default_factory=list)
    scope: str = ""                     # what the figures cover / exclude (goes into the LLM prompt)
    graph: Optional[str] = None         # subgraph query (graphical results only)
    hops: int = 1                       # longest relationship chain used


TEMPLATES = {}


def _add(t):
    TEMPLATES[t.id] = t


# ------------------------------------------------------------------ 1. Driver performance
_add(Template(
    id="driver_stats", intent="driver_performance",
    description="Starts, wins, podiums, points, poles-from-grid and average finish of one driver, "
                "optionally limited to seasons, a circuit or a Grand Prix",
    required=["driver"], optional=["year_from", "year_to", "circuit", "gp_name"], hops=3,
    scope="Counts are race starts (entries that did not start are excluded). Wins/podiums use the official "
          "classified position. Points are the race points stored on each result (sprint-race points are not in "
          "the graph). Starts from pole = grid position 1.",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {RACE_FILTER}
  AND NOT st.status IN $non_start
RETURN d.forename + ' ' + d.surname AS driver,
       count(res) AS starts,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(res.points) AS points,
       sum(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS starts_from_pole,
       round(toFloat(sum(res.positionOrder)) / count(res), 2) AS avg_finish_position,
       min(res.position) AS best_finish,
       sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified_finishes,
       min(race.year) AS first_season_in_filter,
       max(race.year) AS last_season_in_filter
"""))

# ------------------------------------------------------------------ 2. Constructor performance
_add(Template(
    id="constructor_stats", intent="constructor_performance",
    description="Entries, wins, podiums, points and one-two finishes of a constructor over seasons",
    required=["constructor"], optional=["year_from", "year_to", "circuit", "gp_name"], hops=3,
    scope="Counts are car entries that started (both cars count). Points are race points from the results "
          "(sprint points and constructors'-championship penalties are not in the graph).",
    cypher=f"""
MATCH (con:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {RACE_FILTER}
  AND NOT st.status IN $non_start
WITH con, race, collect(res) AS cars
WITH con, race, cars,
     size([r IN cars WHERE r.position = 1]) AS race_win,
     size([r IN cars WHERE r.position <= 2]) AS top2
RETURN con.constructor_name AS constructor,
       count(race) AS races,
       sum(size(cars)) AS car_starts,
       sum(race_win) AS wins,
       sum(size([r IN cars WHERE r.position <= 3])) AS podiums,
       sum(CASE WHEN top2 = 2 THEN 1 ELSE 0 END) AS one_two_finishes,
       sum(reduce(p = 0.0, r IN cars | p + r.points)) AS points,
       min(race.year) AS first_season_in_filter,
       max(race.year) AS last_season_in_filter
"""))

_add(Template(
    id="constructor_reliability", intent="constructor_performance",
    description="Reliability of a constructor over a period: classified-finish rate, mechanical "
                "retirements and the most common retirement causes",
    required=["constructor"], optional=["year_from", "year_to"], hops=2,
    scope="Reliability = share of started entries that were classified at the finish (status 'Finished' or "
          "'+n Laps'), as in Milestone 2. Mechanical retirements use the Milestone 1 list of car-failure statuses; "
          "accidents and collisions are not mechanical.",
    cypher="""
MATCH (con:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
  AND NOT st.status IN $non_start
WITH con, collect(st.status) AS statuses, min(race.year) AS y1, max(race.year) AS y2
WITH con, statuses, y1, y2,
     size([s IN statuses WHERE s = 'Finished' OR s STARTS WITH '+']) AS classified,
     size([s IN statuses WHERE s IN $mechanical]) AS mechanical_dnfs,
     [s IN statuses WHERE NOT (s = 'Finished' OR s STARTS WITH '+')] AS dnf
UNWIND (CASE WHEN size(dnf) = 0 THEN [null] ELSE dnf END) AS cause
WITH con, statuses, y1, y2, classified, mechanical_dnfs, cause, count(cause) AS n
ORDER BY n DESC
WITH con, statuses, y1, y2, classified, mechanical_dnfs,
     [x IN collect({cause: cause, n: n}) WHERE x.cause IS NOT NULL][0..3] AS top
RETURN con.constructor_name AS constructor,
       y1 AS first_season_in_filter, y2 AS last_season_in_filter,
       size(statuses) AS car_starts,
       classified AS classified_finishes,
       round(toFloat(classified) / size(statuses), 3) AS reliability,
       mechanical_dnfs,
       round(toFloat(mechanical_dnfs) / size(statuses), 3) AS mechanical_dnf_rate,
       [x IN top | x.cause + ' (' + toString(x.n) + ')'] AS top_retirement_causes
"""))

# ------------------------------------------------------------------ 3. Head-to-head
_add(Template(
    id="h2h_teammates", intent="head_to_head",
    description="Two drivers as team-mates: shared races per constructor and who finished ahead",
    required=["driver", "driver_b"], optional=["constructor", "year_from", "year_to"], hops=4,
    scope="Only races where both drivers drove for the SAME constructor (team-mates). 'Ahead' compares the "
          "official finishing order (positionOrder), including retirements.",
    cypher="""
MATCH (a:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driver_b_id})
MATCH (ra)-[:FOR_CONSTRUCTOR]->(con:Constructor)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE ($constructor_id IS NULL OR con.constructorId = $constructor_id)
  AND ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
RETURN a.forename + ' ' + a.surname AS driver_a, b.forename + ' ' + b.surname AS driver_b,
       con.constructor_name AS constructor,
       min(race.year) AS first_season, max(race.year) AS last_season,
       count(DISTINCT race) AS shared_races,
       sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS driver_a_ahead,
       sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS driver_b_ahead,
       sum(ra.points) AS driver_a_points, sum(rb.points) AS driver_b_points
ORDER BY shared_races DESC
LIMIT 10
"""))

_add(Template(
    id="h2h_all_races", intent="head_to_head",
    description="Two drivers in every race they both started (any team): who finished ahead",
    required=["driver", "driver_b"], optional=["year_from", "year_to"], hops=3,
    scope="All races both drivers entered, whatever their teams (they were not team-mates here). 'Ahead' "
          "compares the official finishing order (positionOrder).",
    cypher="""
MATCH (a:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driver_b_id})
WHERE ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
RETURN a.forename + ' ' + a.surname AS driver_a, b.forename + ' ' + b.surname AS driver_b,
       min(race.year) AS first_season, max(race.year) AS last_season,
       count(DISTINCT race) AS shared_races,
       sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS driver_a_ahead,
       sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS driver_b_ahead,
       sum(ra.points) AS driver_a_points, sum(rb.points) AS driver_b_points
"""))

# ------------------------------------------------------------------ 4. Race and circuit facts
RACE_MATCH = """MATCH (race:Race {year: $year})-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($gp_name IS NULL OR race.name = $gp_name) AND ($circuit_id IS NULL OR c.circuitId = $circuit_id)"""

_add(Template(
    id="race_podium", intent="race_facts",
    description="Winner and podium of one race (Grand Prix + season, or circuit + season)",
    required=["year", "race_or_circuit"], optional=["gp_name", "circuit"], hops=2,
    scope="Podium = the first three in the official classification (positionOrder 1-3) of that race.",
    cypher=RACE_MATCH + """
MATCH (res:Result)-[:FOR_RACE]->(race)
WHERE res.positionOrder <= 3
MATCH (res)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
RETURN race.name AS race, race.year AS season, race.date AS date, c.circuit_name AS circuit,
       res.positionOrder AS position, d.forename + ' ' + d.surname AS driver,
       con.constructor_name AS constructor, res.grid AS grid, res.time AS race_time, res.points AS points
ORDER BY date, position
LIMIT 9
""",
    graph=RACE_MATCH + """
MATCH p1 = (res:Result)-[:FOR_RACE]->(race)
WHERE res.positionOrder <= 3
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver)
MATCH p3 = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
MATCH p4 = (race)-[:AT_CIRCUIT]->(c)
RETURN p1, p2, p3, p4
LIMIT 9
"""))

_add(Template(
    id="circuit_profile", intent="race_facts",
    description="Where a circuit is and which World Championship races were held there",
    required=["circuit"], optional=["year_from", "year_to"], hops=1,
    scope="Races = World Championship rounds stored in the graph at this circuit (1950-2024).",
    cypher="""
MATCH (c:Circuit {circuitId: $circuit_id})
OPTIONAL MATCH (race:Race)-[:AT_CIRCUIT]->(c)
WHERE ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
WITH c, race ORDER BY race.date
WITH c, collect(race) AS races
RETURN c.circuit_name AS circuit, c.circuit_loc AS location, c.circuit_country AS country,
       c.lat AS latitude, c.lng AS longitude,
       size(races) AS races_held,
       CASE WHEN size(races) = 0 THEN null ELSE races[0].year END AS first_season,
       CASE WHEN size(races) = 0 THEN null ELSE races[-1].year END AS last_season,
       [r IN races | r.name][-1] AS latest_race_name,
       [r IN races[-5..] | toString(r.year) + ' ' + r.name] AS last_5_races
""",
    graph="""
MATCH (c:Circuit {circuitId: $circuit_id})
MATCH p = (race:Race)-[:AT_CIRCUIT]->(c)
WHERE ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
WITH p, race ORDER BY race.date DESC
RETURN p
LIMIT 10
"""))

_add(Template(
    id="circuit_winners", intent="race_facts",
    description="Drivers with the most wins at a circuit (optionally within seasons)",
    required=["circuit"], optional=["year_from", "year_to"], hops=2,
    scope="Wins = classified position 1 in a World Championship race held at this circuit.",
    cypher="""
MATCH (c:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.position = 1
  AND ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
WITH c, d, res, race ORDER BY race.year
RETURN c.circuit_name AS circuit, d.forename + ' ' + d.surname AS driver, count(res) AS wins,
       collect(race.year) AS winning_seasons
ORDER BY wins DESC, driver
LIMIT 5
"""))

# ------------------------------------------------------------------ 5. Qualifying and grid
_add(Template(
    id="driver_qualifying", intent="qualifying_grid",
    description="A driver's qualifying record: poles, front rows, Q3 appearances, average qualifying position",
    required=["driver"], optional=["year_from", "year_to", "circuit", "gp_name"], hops=3,
    scope="From the Qualifying nodes (qualifying data exist from 1994 and are complete only from 2003; the "
          "Q3 session exists from 2006). Pole = qualifying position 1.",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE {RACE_FILTER}
RETURN d.forename + ' ' + d.surname AS driver,
       count(q) AS qualifying_sessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS pole_positions,
       sum(CASE WHEN q.position <= 2 THEN 1 ELSE 0 END) AS front_row_qualifying,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances,
       round(toFloat(sum(q.position)) / count(q), 2) AS avg_qualifying_position,
       min(q.position) AS best_qualifying_position,
       min(race.year) AS first_season_in_filter, max(race.year) AS last_season_in_filter
"""))

_add(Template(
    id="race_qualifying", intent="qualifying_grid",
    description="Pole sitter and top qualifiers of one race",
    required=["year", "race_or_circuit"], optional=["gp_name", "circuit"], hops=2,
    scope="Qualifying classification of that race (qualifying position 1 = pole).",
    cypher=RACE_MATCH + """
MATCH (q:Qualifying)-[:FOR_RACE]->(race)
WHERE q.position <= 3
MATCH (q)-[:BY_DRIVER]->(d:Driver)
MATCH (q)-[:FOR_CONSTRUCTOR]->(con:Constructor)
RETURN race.name AS race, race.year AS season, race.round AS round, q.position AS qualifying_position,
       d.forename + ' ' + d.surname AS driver, con.constructor_name AS constructor,
       q.q1 AS q1, q.q2 AS q2, q.q3 AS q3
ORDER BY round, qualifying_position
LIMIT 6
""",
    graph=RACE_MATCH + """
MATCH p1 = (q:Qualifying)-[:FOR_RACE]->(race)
WHERE q.position <= 3
MATCH p2 = (q)-[:BY_DRIVER]->(:Driver)
MATCH p3 = (q)-[:FOR_CONSTRUCTOR]->(:Constructor)
RETURN p1, p2, p3
LIMIT 6
"""))

_add(Template(
    id="grid_gains", intent="qualifying_grid",
    description="Drivers who gained the most places from the starting grid to the finish in one race",
    required=["year", "race_or_circuit"], optional=["gp_name", "circuit"], hops=2,
    scope="Places gained = grid position - official finishing position (positionOrder). Pit-lane starters "
          "(grid 0) are left out because they have no grid slot.",
    cypher=RACE_MATCH + """
MATCH (res:Result)-[:FOR_RACE]->(race)
WHERE res.grid > 0
MATCH (res)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
RETURN race.name AS race, race.year AS season, d.forename + ' ' + d.surname AS driver,
       con.constructor_name AS constructor, res.grid AS grid, res.positionOrder AS finish_position,
       res.grid - res.positionOrder AS places_gained
ORDER BY places_gained DESC, finish_position
LIMIT 5
""",
    graph=RACE_MATCH + """
MATCH (res:Result)-[:FOR_RACE]->(race)
WHERE res.grid > 0
WITH race, res ORDER BY res.grid - res.positionOrder DESC, res.positionOrder LIMIT 5
MATCH p1 = (res)-[:FOR_RACE]->(race)
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver)
RETURN p1, p2
LIMIT 5
"""))

_add(Template(
    id="season_poles", intent="qualifying_grid",
    description="Drivers with the most pole positions in a season (or range of seasons)",
    required=["year_from"], optional=["year_to"], hops=2,
    scope="Pole = qualifying position 1 in the Qualifying nodes (complete from 2003).",
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)
WHERE q.position = 1 AND race.year >= $year_from AND race.year <= coalesce($year_to, $year_from)
RETURN d.forename + ' ' + d.surname AS driver, count(q) AS pole_positions,
       min(race.year) AS first_season, max(race.year) AS last_season
ORDER BY pole_positions DESC, driver
LIMIT 5
"""))

# ------------------------------------------------------------------ 6. Pit stops and strategy
_add(Template(
    id="race_fastest_pitstops", intent="pit_stops",
    description="Fastest pit stops of one race",
    required=["year", "race_or_circuit"], optional=["gp_name", "circuit"], hops=2,
    scope="Pit-stop duration is the pit-lane time stored in the graph (entry to exit, in seconds), not the "
          "stationary time. Pit-stop data exist from 2011.",
    cypher=RACE_MATCH + """
MATCH (p:PitStop)-[:FOR_RACE]->(race)
MATCH (p)-[:BY_DRIVER]->(d:Driver)
RETURN race.name AS race, race.year AS season, d.forename + ' ' + d.surname AS driver,
       p.lap AS lap, p.stop AS stop_number, p.milliseconds / 1000.0 AS duration_seconds
ORDER BY p.milliseconds ASC
LIMIT 5
""",
    graph=RACE_MATCH + """
MATCH (p:PitStop)-[:FOR_RACE]->(race)
WITH race, p ORDER BY p.milliseconds ASC LIMIT 5
MATCH p1 = (p)-[:FOR_RACE]->(race)
MATCH p2 = (p)-[:BY_DRIVER]->(:Driver)
RETURN p1, p2
LIMIT 5
"""))

_add(Template(
    id="race_slowest_pitstops", intent="pit_stops",
    description="Slowest pit stops of one race",
    required=["year", "race_or_circuit"], optional=["gp_name", "circuit"], hops=2,
    scope="Pit-stop duration is the pit-lane time stored in the graph (entry to exit, in seconds), not the "
          "stationary time; very long values include repairs or red-flag stoppages. Pit-stop data exist from 2011.",
    cypher=RACE_MATCH + """
MATCH (p:PitStop)-[:FOR_RACE]->(race)
MATCH (p)-[:BY_DRIVER]->(d:Driver)
RETURN race.name AS race, race.year AS season, d.forename + ' ' + d.surname AS driver,
       p.lap AS lap, p.stop AS stop_number, p.milliseconds / 1000.0 AS duration_seconds
ORDER BY p.milliseconds DESC
LIMIT 5
""",
    graph=RACE_MATCH + """
MATCH (p:PitStop)-[:FOR_RACE]->(race)
WITH race, p ORDER BY p.milliseconds DESC LIMIT 5
MATCH p1 = (p)-[:FOR_RACE]->(race)
MATCH p2 = (p)-[:BY_DRIVER]->(:Driver)
RETURN p1, p2
LIMIT 5
"""))

_add(Template(
    id="race_pitstop_summary", intent="pit_stops",
    description="Pit stops per driver in one race and the average number of stops per driver",
    required=["year", "race_or_circuit"], optional=["gp_name", "circuit"], hops=2,
    scope="Counts the pit stops stored for that race (data exist from 2011); drivers with no stop are not "
          "counted in the average.",
    cypher=RACE_MATCH + """
MATCH (p:PitStop)-[:FOR_RACE]->(race)
MATCH (p)-[:BY_DRIVER]->(d:Driver)
WITH race, d, count(p) AS stops, round(avg(p.milliseconds) / 1000.0, 3) AS avg_duration
WITH race, collect({driver: d.forename + ' ' + d.surname, stops: stops, avg_duration: avg_duration}) AS per_driver
RETURN race.name AS race, race.year AS season,
       size(per_driver) AS drivers_who_stopped,
       reduce(s = 0, x IN per_driver | s + x.stops) AS total_stops,
       round(toFloat(reduce(s = 0, x IN per_driver | s + x.stops)) / size(per_driver), 2) AS avg_stops_per_driver,
       [x IN per_driver WHERE x.stops = reduce(m = 0, y IN per_driver | CASE WHEN y.stops > m THEN y.stops ELSE m END) | x.driver] AS most_stops_drivers,
       reduce(m = 0, y IN per_driver | CASE WHEN y.stops > m THEN y.stops ELSE m END) AS most_stops
LIMIT 3
"""))

_add(Template(
    id="driver_pitstops", intent="pit_stops",
    description="A driver's pit stops over a season or range: races, stops, stops per race, fastest stop",
    required=["driver"], optional=["year_from", "year_to", "circuit", "gp_name"], hops=3,
    scope="Pit-lane times stored in the graph (from 2011). Stops longer than 60 s (red flags, repairs) are "
          "left out of the average duration only.",
    cypher=f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE {RACE_FILTER}
RETURN d.forename + ' ' + d.surname AS driver,
       count(DISTINCT race) AS races_with_stops,
       count(p) AS total_stops,
       round(toFloat(count(p)) / count(DISTINCT race), 2) AS avg_stops_per_race,
       round(avg(CASE WHEN p.milliseconds < 60000 THEN p.milliseconds END) / 1000.0, 3) AS avg_duration_seconds,
       min(p.milliseconds) / 1000.0 AS fastest_stop_seconds,
       min(race.year) AS first_season_in_filter, max(race.year) AS last_season_in_filter
"""))

_add(Template(
    id="season_team_pitstops", intent="pit_stops",
    description="Constructors ranked by average pit-stop time in a season (PitStop -> Race <- Result -> Constructor)",
    required=["year_from"], optional=["year_to", "constructor"], hops=4,
    scope="A stop belongs to the constructor the driver raced for in that race. Stops of 60 s or more "
          "(red flags, repairs) are excluded. Pit-lane time, not stationary time.",
    cypher="""
MATCH (d:Driver)<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d)
MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE race.year >= $year_from AND race.year <= coalesce($year_to, $year_from) AND p.milliseconds < 60000
  AND ($constructor_id IS NULL OR con.constructorId = $constructor_id)
RETURN con.constructor_name AS constructor, count(p) AS stops,
       round(avg(p.milliseconds) / 1000.0, 3) AS avg_pit_lane_seconds,
       min(p.milliseconds) / 1000.0 AS fastest_seconds
ORDER BY avg_pit_lane_seconds ASC
LIMIT 10
"""))

# ------------------------------------------------------------------ 7. Season and history
_add(Template(
    id="season_driver_standings", intent="season_history",
    description="Drivers' points leaders of a season, summed from race results",
    required=["year_from"], optional=["year_to"], hops=2,
    scope="Points are summed from race results only: sprint points are not in the graph, so totals can be lower "
          "than the official championship (sprints exist from 2021). Seasons with dropped-score rules "
          "(before 1991) may also differ from the official table.",
    cypher="""
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
RETURN d.forename + ' ' + d.surname AS driver, sum(res.points) AS points,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums
ORDER BY points DESC, wins DESC
LIMIT 5
"""))

_add(Template(
    id="season_constructor_standings", intent="season_history",
    description="Constructors' points leaders of a season, summed from race results",
    required=["year_from"], optional=["year_to"], hops=3,
    scope="Points summed from race results only (no sprint points, no championship penalties such as "
          "McLaren 2007), so they can differ from the official constructors' table.",
    cypher="""
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
RETURN con.constructor_name AS constructor, sum(res.points) AS points,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC
LIMIT 5
"""))

_add(Template(
    id="season_overview", intent="season_history",
    description="How many races, drivers and constructors took part in a season",
    required=["year_from"], optional=["year_to"], hops=2,
    scope="Drivers and constructors with at least one result entry (including entries that did not qualify).",
    cypher="""
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
RETURN s.year AS season, count(DISTINCT race) AS races, count(DISTINCT d) AS drivers,
       count(DISTINCT con) AS constructors
ORDER BY season
LIMIT 10
"""))

_add(Template(
    id="team_changes", intent="season_history",
    description="Drivers whose main constructor changed between two seasons",
    required=["year_from", "year_to"], optional=[], hops=3,
    scope="A driver's team in a season = the constructor he drove most races for (ties broken by constructor id), "
          "as in Milestone 2 query 5. Only drivers who raced in both seasons are compared.",
    cypher="""
MATCH (race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE race.year IN [$year_from, $year_to]
MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WITH d, race.year AS year, con, count(res) AS entries
ORDER BY entries DESC, con.constructorId ASC
WITH d, year, collect(con)[0] AS main_team
WITH d, collect({year: year, team: main_team.constructor_name}) AS seasons
WHERE size(seasons) = 2 AND seasons[0].team <> seasons[1].team
WITH d, [x IN seasons WHERE x.year = $year_from][0].team AS from_team, [x IN seasons WHERE x.year = $year_to][0].team AS to_team
RETURN d.forename + ' ' + d.surname AS driver, from_team, to_team
ORDER BY driver
LIMIT 25
"""))

# ------------------------------------------------------------------ 8. Driver profile (our extra intent)
_add(Template(
    id="driver_bio", intent="driver_profile",
    description="Who a driver is: nationality, date of birth, number, code, seasons and teams driven for",
    required=["driver"], optional=[], hops=3,
    scope="Biographical fields stored on the Driver node plus the constructors of his race entries.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WITH d, con, min(race.year) AS y1, max(race.year) AS y2, count(res) AS n
ORDER BY y1
WITH d, collect(CASE WHEN con IS NULL THEN null ELSE con.constructor_name + ' (' + toString(y1) + '-' + toString(y2) + ')' END) AS teams,
     min(y1) AS first_season, max(y2) AS last_season, sum(n) AS race_entries
RETURN d.forename + ' ' + d.surname AS driver, d.nationality AS nationality, d.dob AS date_of_birth,
       d.number AS permanent_number, d.code AS code,
       CASE WHEN d.dob IS NULL THEN null ELSE duration.between(date(d.dob), date()).years END AS age_today,
       toString(date()) AS age_computed_on, first_season, last_season, race_entries, teams
""",
    graph="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WITH d, con, min(res.resultId) AS first_id
MATCH p = (d)<-[:BY_DRIVER]-(r:Result {resultId: first_id})-[:FOR_CONSTRUCTOR]->(con)
RETURN p
LIMIT 15
"""))

_add(Template(
    id="driver_teammates", intent="driver_profile",
    description="A driver's team-mates (same constructor, same race), optionally in given seasons",
    required=["driver"], optional=["year_from", "year_to", "constructor"], hops=4,
    scope="Team-mate = another driver entered by the same constructor in the same race.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(m:Driver)
MATCH (r1)-[:FOR_CONSTRUCTOR]->(con:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE m <> d
  AND ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
  AND ($constructor_id IS NULL OR con.constructorId = $constructor_id)
RETURN m.forename + ' ' + m.surname AS teammate, con.constructor_name AS constructor,
       count(DISTINCT race) AS shared_races, min(race.year) AS first_season, max(race.year) AS last_season
ORDER BY first_season, shared_races DESC
LIMIT 15
""",
    graph="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(r1:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(r2:Result)-[:BY_DRIVER]->(m:Driver)
MATCH (r1)-[:FOR_CONSTRUCTOR]->(con:Constructor)<-[:FOR_CONSTRUCTOR]-(r2)
WHERE m <> d
  AND ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
  AND ($constructor_id IS NULL OR con.constructorId = $constructor_id)
WITH d, m, con, min(race.raceId) AS first_race
MATCH (d)<-[:BY_DRIVER]-(a:Result)-[:FOR_RACE]->(r:Race {raceId: first_race})<-[:FOR_RACE]-(b:Result)-[:BY_DRIVER]->(m)
MATCH p1 = (d)<-[:BY_DRIVER]-(a)-[:FOR_CONSTRUCTOR]->(con)
MATCH p2 = (m)<-[:BY_DRIVER]-(b)-[:FOR_CONSTRUCTOR]->(con)
RETURN p1, p2
LIMIT 8
"""))

# ------------------------------------------------------------------ Prediction support (section 4)
# Pre-race facts for the explanation: only races STRICTLY BEFORE the scored race date.
_add(Template(
    id="pre_race_driver_at_circuit", intent="podium_prediction",
    description="Driver's record at the circuit in races strictly before the scored race",
    required=["driver", "circuit", "before_date"], hops=3,
    scope="Only races held at this circuit strictly before the scored race date.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id})
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE race.date < date($before_date) AND NOT st.status IN $non_start
RETURN c.circuit_name AS circuit, count(res) AS previous_starts_here,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins_here,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums_here,
       min(res.position) AS best_finish_here
"""))

_add(Template(
    id="pre_race_constructor_form", intent="podium_prediction",
    description="Constructor's results in its last 10 races strictly before the scored race",
    required=["constructor", "before_date"], hops=2,
    scope="The constructor's last 10 races strictly before the scored race date (both cars).",
    cypher="""
MATCH (con:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)
WHERE race.date < date($before_date)
WITH con, race ORDER BY race.date DESC
WITH con, collect(DISTINCT race)[0..10] AS last_races
UNWIND last_races AS race
MATCH (con)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race)
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN con.constructor_name AS constructor, count(DISTINCT race) AS last_races_considered,
       count(res) AS car_entries,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified_finishes,
       sum(CASE WHEN st.status IN $mechanical THEN 1 ELSE 0 END) AS mechanical_retirements
"""))

_add(Template(
    id="pre_race_driver_season", intent="podium_prediction",
    description="Driver's results earlier in the same season, strictly before the scored race",
    required=["driver", "year", "before_date"], hops=2,
    scope="Races of the same season strictly before the scored race date; race points only (no sprints).",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race {year: $year})
WHERE race.date < date($before_date)
RETURN d.forename + ' ' + d.surname AS driver, count(res) AS earlier_races_this_season,
       sum(res.points) AS points_so_far, sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins_so_far,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums_so_far
"""))

_add(Template(
    id="actual_result", intent="podium_prediction",
    description="The actual finish of the driver in the scored race (shown after the prediction, never used by it)",
    required=["driver", "race_id"], hops=2,
    scope="Official classification of the scored race.",
    cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race {raceId: $race_id})
MATCH (res)-[:HAS_STATUS]->(st:Status)
MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
RETURN race.name AS race, race.year AS season, res.grid AS grid, res.positionOrder AS finish_position,
       res.positionText AS position_text, st.status AS status, con.constructor_name AS constructor
LIMIT 1
"""))


def params_for(template, slots):
    """Build the Cypher parameter map from the resolved entity slots (ids, years, names from the KG)."""
    p = dict(CONSTANTS)
    p.update({
        'driver_id': slots.get('driver', {}).get('id') if slots.get('driver') else None,
        'driver_b_id': slots.get('driver_b', {}).get('id') if slots.get('driver_b') else None,
        'constructor_id': slots.get('constructor', {}).get('id') if slots.get('constructor') else None,
        'circuit_id': slots.get('circuit', {}).get('id') if slots.get('circuit') else None,
        'gp_name': slots.get('gp_name'),
        'year_from': slots.get('year_from'),
        'year_to': slots.get('year_to'),
        'year': slots.get('year_from') if slots.get('year_from') == slots.get('year_to') else slots.get('year'),
        'before_date': slots.get('before_date'),
        'race_id': slots.get('race_id'),
    })
    return p


# ------------------------------------------------------------------ subgraph queries (graphical results)
# Every QA template gets a `graph` query with the same parameters. It returns a small sample of the
# paths the answer was computed from (at most ~10 paths), so the interface can draw the evidence.
_TEAM_CHANGES_HEAD = TEMPLATES['team_changes'].cypher.split('RETURN')[0]
GRAPH_QUERIES = {
    'driver_stats': f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {RACE_FILTER} AND NOT st.status IN $non_start
WITH d, res, race, c ORDER BY res.positionOrder ASC, race.date DESC LIMIT 8
MATCH p = (d)<-[:BY_DRIVER]-(res)-[:FOR_RACE]->(race)-[:AT_CIRCUIT]->(c)
RETURN p
""",
    'constructor_stats': f"""
MATCH (con:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE {RACE_FILTER}
WITH con, res, race, c ORDER BY res.positionOrder ASC, race.date DESC LIMIT 8
MATCH p = (con)<-[:FOR_CONSTRUCTOR]-(res)-[:FOR_RACE]->(race)-[:AT_CIRCUIT]->(c)
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver)
RETURN p, p2
""",
    'constructor_reliability': """
MATCH (con:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
  AND NOT st.status IN $non_start AND NOT (st.status = 'Finished' OR st.status STARTS WITH '+')
WITH con, res, race, st ORDER BY race.date DESC LIMIT 8
MATCH p = (con)<-[:FOR_CONSTRUCTOR]-(res)-[:HAS_STATUS]->(st)
MATCH p2 = (res)-[:FOR_RACE]->(race)
RETURN p, p2
""",
    'h2h_teammates': """
MATCH (a:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driver_b_id})
MATCH (ra)-[:FOR_CONSTRUCTOR]->(con:Constructor)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE ($constructor_id IS NULL OR con.constructorId = $constructor_id)
  AND ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
WITH a, b, ra, rb, race, con ORDER BY race.date DESC LIMIT 5
MATCH p = (a)<-[:BY_DRIVER]-(ra)-[:FOR_RACE]->(race)<-[:FOR_RACE]-(rb)-[:BY_DRIVER]->(b)
MATCH p2 = (ra)-[:FOR_CONSTRUCTOR]->(con)<-[:FOR_CONSTRUCTOR]-(rb)
RETURN p, p2
""",
    'h2h_all_races': """
MATCH (a:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driver_b_id})
WHERE ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
WITH a, b, ra, rb, race ORDER BY race.date DESC LIMIT 5
MATCH p = (a)<-[:BY_DRIVER]-(ra)-[:FOR_RACE]->(race)<-[:FOR_RACE]-(rb)-[:BY_DRIVER]->(b)
RETURN p
""",
    'circuit_winners': """
MATCH (c:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.position = 1
  AND ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
WITH c, d, count(res) AS wins ORDER BY wins DESC LIMIT 2
MATCH p = (c)<-[:AT_CIRCUIT]-(race:Race)<-[:FOR_RACE]-(res:Result {position: 1})-[:BY_DRIVER]->(d)
WHERE ($year_from IS NULL OR race.year >= $year_from) AND ($year_to IS NULL OR race.year <= $year_to)
RETURN p
LIMIT 12
""",
    'driver_qualifying': f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE {RACE_FILTER}
WITH d, q, race, c ORDER BY q.position ASC, race.date DESC LIMIT 8
MATCH p = (d)<-[:BY_DRIVER]-(q)-[:FOR_RACE]->(race)-[:AT_CIRCUIT]->(c)
RETURN p
""",
    'season_poles': """
MATCH (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)
WHERE q.position = 1 AND race.year >= $year_from AND race.year <= coalesce($year_to, $year_from)
WITH d, count(q) AS poles ORDER BY poles DESC LIMIT 2
MATCH p = (d)<-[:BY_DRIVER]-(q:Qualifying {position: 1})-[:FOR_RACE]->(race:Race)
WHERE race.year >= $year_from AND race.year <= coalesce($year_to, $year_from)
RETURN p
LIMIT 12
""",
    'race_pitstop_summary': RACE_MATCH + """
MATCH (p:PitStop)-[:FOR_RACE]->(race)
WITH race, p ORDER BY p.stop DESC, p.milliseconds LIMIT 8
MATCH p1 = (p)-[:FOR_RACE]->(race)
MATCH p2 = (p)-[:BY_DRIVER]->(:Driver)
RETURN p1, p2
""",
    'driver_pitstops': f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE {RACE_FILTER}
WITH d, p, race ORDER BY p.milliseconds ASC LIMIT 8
MATCH path = (d)<-[:BY_DRIVER]-(p)-[:FOR_RACE]->(race)
RETURN path
""",
    'season_team_pitstops': """
MATCH (d:Driver)<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d)
MATCH (res)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE race.year >= $year_from AND race.year <= coalesce($year_to, $year_from) AND p.milliseconds < 60000
  AND ($constructor_id IS NULL OR con.constructorId = $constructor_id)
WITH con, p, d, race, res ORDER BY p.milliseconds ASC
WITH con, collect([p, d, race, res])[0] AS best
WITH best[0] AS p, best[1] AS d, best[2] AS race, best[3] AS res, con LIMIT 6
MATCH path = (d)<-[:BY_DRIVER]-(p)-[:FOR_RACE]->(race)<-[:FOR_RACE]-(res)-[:FOR_CONSTRUCTOR]->(con)
RETURN path
""",
    'season_driver_standings': """
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
WITH d, sum(res.points) AS pts ORDER BY pts DESC LIMIT 2
MATCH p = (d)<-[:BY_DRIVER]-(res:Result {position: 1})-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
RETURN p
LIMIT 10
""",
    'season_constructor_standings': """
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
WITH con, sum(res.points) AS pts ORDER BY pts DESC LIMIT 2
MATCH p = (con)<-[:FOR_CONSTRUCTOR]-(res:Result {position: 1})-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
RETURN p
LIMIT 10
""",
    'season_overview': """
MATCH p = (c:Circuit)<-[:AT_CIRCUIT]-(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= coalesce($year_to, $year_from)
RETURN p
LIMIT 12
""",
    'team_changes': _TEAM_CHANGES_HEAD + """
WITH d, from_team, to_team ORDER BY d.surname LIMIT 6
MATCH (d)<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(race:Race)
MATCH (r)-[:FOR_CONSTRUCTOR]->(con:Constructor)
WHERE race.year IN [$year_from, $year_to] AND con.constructor_name IN [from_team, to_team]
WITH d, con, race.year AS year, min(r.resultId) AS rid
MATCH p = (d)<-[:BY_DRIVER]-(r2:Result {resultId: rid})-[:FOR_CONSTRUCTOR]->(con)
MATCH p2 = (r2)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(:Season)
RETURN p, p2
""",
}
for _tid, _q in GRAPH_QUERIES.items():
    if TEMPLATES[_tid].graph is None:
        TEMPLATES[_tid].graph = _q
