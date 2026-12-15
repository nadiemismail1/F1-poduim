"""
Milestone 2 - Formula 1 Knowledge Graph

Builds the F1 Knowledge Graph in Neo4j from the CSV files that sit in the same
folder as this script.

  - Neo4j credentials are read from config.txt (URI, USERNAME, PASSWORD), by key.
    If config.txt also has a DATABASE line, that database is used; otherwise the
    server's default database is used. No database name is hardcoded.
  - Parent (entity) nodes are created first, then the fact nodes that link to them.
  - Everything is written with MERGE on the unique identifier, so running the
    script again does not create duplicate nodes or relationships.
  - Missing values (\\N or an empty cell) are never stored: the property is omitted.
"""

import csv
import os
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 1000


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def read_config(path):
    """Read KEY=VALUE lines from config.txt into a dictionary (looked up by key)."""
    config = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    return config


# --------------------------------------------------------------------------
# Reading and converting CSV values
# --------------------------------------------------------------------------
def is_missing(value):
    return value is None or value.strip() == "" or value.strip() == "\\N"


def to_int(value):
    return int(float(value))


def to_float(value):
    return float(value)


def to_str(value):
    return value


def to_date(value):
    return date.fromisoformat(value.strip())


def read_csv(filename):
    """Return the rows of a CSV file as a list of dictionaries (all values as text)."""
    with open(os.path.join(BASE_DIR, filename), "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_props(row, columns):
    """
    Build the property map of one node.
    columns: list of (property_name, csv_column, converter).
    A missing value is skipped, so the property is not stored at all.
    """
    props = {}
    for prop_name, csv_column, convert in columns:
        value = row.get(csv_column)
        if is_missing(value):
            continue
        props[prop_name] = convert(value)
    return props


# --------------------------------------------------------------------------
# Schema: property name, CSV column, type
# --------------------------------------------------------------------------
DRIVER_COLS = [
    ("driverId", "driverId", to_int),
    ("driverRef", "driverRef", to_str),
    ("number", "number", to_int),
    ("code", "code", to_str),
    ("forename", "forename", to_str),
    ("surname", "surname", to_str),
    ("dob", "dob", to_date),
    ("nationality", "nationality", to_str),
]

CONSTRUCTOR_COLS = [
    ("constructorId", "constructorId", to_int),
    ("constructorRef", "constructorRef", to_str),
    ("constructor_name", "name", to_str),
    ("constructor_nationality", "nationality", to_str),
]

CIRCUIT_COLS = [
    ("circuitId", "circuitId", to_int),
    ("circuitRef", "circuitRef", to_str),
    ("circuit_name", "name", to_str),
    ("circuit_loc", "location", to_str),
    ("circuit_country", "country", to_str),
    ("lat", "lat", to_float),
    ("lng", "lng", to_float),
    ("alt", "alt", to_int),
]

SEASON_COLS = [
    ("year", "year", to_int),
]

STATUS_COLS = [
    ("statusId", "statusId", to_int),
    ("status", "status", to_str),
]

RACE_COLS = [
    ("raceId", "raceId", to_int),
    ("year", "year", to_int),
    ("round", "round", to_int),
    ("name", "name", to_str),
    ("date", "date", to_date),
    ("time", "time", to_str),
]

RESULT_COLS = [
    ("resultId", "resultId", to_int),
    ("number", "number", to_int),
    ("grid", "grid", to_int),
    ("position", "position", to_int),
    ("positionText", "positionText", to_str),
    ("positionOrder", "positionOrder", to_int),
    ("points", "points", to_float),
    ("laps", "laps", to_int),
    ("time", "time", to_str),
    ("milliseconds", "milliseconds", to_int),
    ("fastestLap", "fastestLap", to_int),
    ("rank", "rank", to_int),
    ("fastestLapTime", "fastestLapTime", to_str),
    ("fastestLapSpeed", "fastestLapSpeed", to_float),
]

QUALIFYING_COLS = [
    ("qualifyId", "qualifyId", to_int),
    ("number", "number", to_int),
    ("position", "position", to_int),
    ("q1", "q1", to_str),
    ("q2", "q2", to_str),
    ("q3", "q3", to_str),
]

PITSTOP_COLS = [
    ("stop", "stop", to_int),
    ("lap", "lap", to_int),
    ("time", "time", to_str),
    ("duration", "duration", to_str),
    ("milliseconds", "milliseconds", to_int),
]


# --------------------------------------------------------------------------
# Cypher
# --------------------------------------------------------------------------
CONSTRAINTS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


def entity_query(label, key):
    # SET n = row.props replaces the whole property map, so a re-run leaves
    # exactly the properties that are in the CSV (no leftovers, no duplicates).
    return (
        "UNWIND $rows AS row "
        "MERGE (n:" + label + " {" + key + ": row.props." + key + "}) "
        "SET n = row.props"
    )


RACE_QUERY = """
UNWIND $rows AS row
MERGE (r:Race {raceId: row.props.raceId})
SET r = row.props
WITH r, row
MATCH (c:Circuit {circuitId: row.circuitId})
MATCH (s:Season {year: row.props.year})
MERGE (r)-[:AT_CIRCUIT]->(c)
MERGE (r)-[:IN_SEASON]->(s)
"""

RESULT_QUERY = """
UNWIND $rows AS row
MERGE (res:Result {resultId: row.props.resultId})
SET res = row.props
WITH res, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MATCH (st:Status {statusId: row.statusId})
MERGE (res)-[:FOR_RACE]->(r)
MERGE (res)-[:BY_DRIVER]->(d)
MERGE (res)-[:FOR_CONSTRUCTOR]->(c)
MERGE (res)-[:HAS_STATUS]->(st)
"""

QUALIFYING_QUERY = """
UNWIND $rows AS row
MERGE (q:Qualifying {qualifyId: row.props.qualifyId})
SET q = row.props
WITH q, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MERGE (q)-[:FOR_RACE]->(r)
MERGE (q)-[:BY_DRIVER]->(d)
MERGE (q)-[:FOR_CONSTRUCTOR]->(c)
"""

PITSTOP_QUERY = """
UNWIND $rows AS row
MERGE (p:PitStop {eventId: row.props.eventId})
SET p = row.props
WITH p, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MERGE (p)-[:FOR_RACE]->(r)
MERGE (p)-[:BY_DRIVER]->(d)
"""


def run_in_batches(session, query, rows):
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        session.run(query, rows=batch).consume()


# --------------------------------------------------------------------------
# Loading steps
# --------------------------------------------------------------------------
def create_constraints(session):
    for label, key in CONSTRAINTS:
        session.run(
            "CREATE CONSTRAINT " + label.lower() + "_" + key.lower() + "_unique IF NOT EXISTS "
            "FOR (n:" + label + ") REQUIRE n." + key + " IS UNIQUE"
        ).consume()


def load_entities(session, filename, label, key, columns):
    rows = [{"props": build_props(row, columns)} for row in read_csv(filename)]
    run_in_batches(session, entity_query(label, key), rows)
    print(label + ": " + str(len(rows)) + " rows loaded")


def load_races(session):
    rows = []
    for row in read_csv("races.csv"):
        rows.append({
            "props": build_props(row, RACE_COLS),
            "circuitId": to_int(row["circuitId"]),
        })
    run_in_batches(session, RACE_QUERY, rows)
    print("Race: " + str(len(rows)) + " rows loaded")


def load_results(session):
    rows = []
    for row in read_csv("results.csv"):
        rows.append({
            "props": build_props(row, RESULT_COLS),
            "raceId": to_int(row["raceId"]),
            "driverId": to_int(row["driverId"]),
            "constructorId": to_int(row["constructorId"]),
            "statusId": to_int(row["statusId"]),
        })
    run_in_batches(session, RESULT_QUERY, rows)
    print("Result: " + str(len(rows)) + " rows loaded")


def load_qualifying(session):
    rows = []
    for row in read_csv("qualifying.csv"):
        rows.append({
            "props": build_props(row, QUALIFYING_COLS),
            "raceId": to_int(row["raceId"]),
            "driverId": to_int(row["driverId"]),
            "constructorId": to_int(row["constructorId"]),
        })
    run_in_batches(session, QUALIFYING_QUERY, rows)
    print("Qualifying: " + str(len(rows)) + " rows loaded")


def load_pit_stops(session):
    rows = []
    for row in read_csv("pit_stops.csv"):
        race_id = to_int(row["raceId"])
        driver_id = to_int(row["driverId"])
        props = build_props(row, PITSTOP_COLS)
        # eventId is the only identifier stored as a string: raceId:driverId:stop
        props["eventId"] = str(race_id) + ":" + str(driver_id) + ":" + str(to_int(row["stop"]))
        rows.append({"props": props, "raceId": race_id, "driverId": driver_id})
    run_in_batches(session, PITSTOP_QUERY, rows)
    print("PitStop: " + str(len(rows)) + " rows loaded")


def print_counts(session):
    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print("Total nodes: " + str(nodes))
    print("Total relationships: " + str(rels))


def main():
    config = read_config(os.path.join(BASE_DIR, "config.txt"))
    uri = config["URI"]
    username = config["USERNAME"]
    password = config["PASSWORD"]
    database = config.get("DATABASE") or None  # None = the server's default database

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        with driver.session(database=database) as session:
            create_constraints(session)

            # 1) Parent (entity) nodes first
            load_entities(session, "drivers.csv", "Driver", "driverId", DRIVER_COLS)
            load_entities(session, "constructors.csv", "Constructor", "constructorId", CONSTRUCTOR_COLS)
            load_entities(session, "circuits.csv", "Circuit", "circuitId", CIRCUIT_COLS)
            load_entities(session, "seasons.csv", "Season", "year", SEASON_COLS)
            load_entities(session, "status.csv", "Status", "statusId", STATUS_COLS)
            load_races(session)

            # 2) Fact nodes, linked to the parents that now exist
            load_results(session)
            load_qualifying(session)
            load_pit_stops(session)

            print_counts(session)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
