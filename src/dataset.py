"""Load the original UCI archive and emit label-free RDF/XML."""

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/mushroom.zip"
SOURCE = "https://archive.ics.uci.edu/static/public/73/mushroom.zip"
NS = "https://example.org/symbolic-learning/mushroom#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
OWL = "http://www.w3.org/2002/07/owl#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"


def load():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE, timeout=30) as response:
            payload = response.read()
        temporary = ARCHIVE.with_suffix(".download")
        temporary.write_bytes(payload)
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("UCI archive failed CRC validation")
        temporary.replace(ARCHIVE)
    with ZipFile(ARCHIVE) as archive:
        names = archive.read("agaricus-lepiota.names").decode("latin-1")
        rows = list(csv.reader(archive.read("agaricus-lepiota.data").decode("ascii").splitlines()))
    section = names.split("Attribute Information:", 1)[1].split("Missing Attribute Values:", 1)[0]
    fields = re.findall(r"(?m)^\s*\d+\.\s+([\w?-]+):\s*(.*(?:\n[ \t]+[a-z][^\n]*)*)", section)
    schema = {
        feature.rstrip("?"): {code: name for name, code in re.findall(r"([\w-]+)\s*=\s*([a-z?])", values)}
        for feature, values in fields
    }
    if len(rows) != 8124 or len(schema) != 22 or any(len(row) != 23 for row in rows):
        raise ValueError("Expected the classic UCI Mushroom dataset (8,124 rows, 22 predictors)")
    distribution = Counter(row[0] for row in rows)
    if distribution != {"p": 3916, "e": 4208}:
        raise ValueError(f"Unexpected class distribution: {distribution}")
    features = [tuple(row[1:]) for row in rows]
    labels = [row[0] for row in rows]
    columns = {}
    for (feature, categories), values in zip(schema.items(), zip(*features)):
        counts = Counter(values)
        if counts.keys() - categories.keys():
            raise ValueError(f"Unknown codes for {feature}: {counts.keys() - categories.keys()}")
        columns[feature] = {
            "categories": categories,
            "counts": counts,
            "missing": counts["?"],
        }
    groups = Counter(features)
    summary = {
        "source": SOURCE,
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "rows": len(rows),
        "feature_count": len(schema),
        "class_distribution": distribution,
        "features": columns,
        "constant_columns": [name for name, info in columns.items() if len(info["counts"]) == 1],
        "duplicate_groups": sum(count > 1 for count in groups.values()),
        "duplicate_rows_beyond_first": len(rows) - len(groups),
    }
    return features, labels, schema, summary


def mushroom_id(index):
    return f"mushroom_{index + 1:06d}"


def class_name(feature, category):
    return "".join(word.capitalize() for word in f"{feature}-{category}".split("-"))


def write_ontology(path, ids, features, schema):
    for prefix, uri in (("rdf", RDF), ("owl", OWL), ("rdfs", RDFS)):
        ET.register_namespace(prefix, uri)

    def element(parent, namespace, name, attribute, value):
        return ET.SubElement(parent, f"{{{namespace}}}{name}", {f"{{{RDF}}}{attribute}": value})

    root = ET.Element(f"{{{RDF}}}RDF")
    element(root, OWL, "Ontology", "about", NS.rstrip("#"))
    element(root, OWL, "Class", "about", NS + "Mushroom")
    feature_classes = []
    for feature, categories in schema.items():
        classes = {}
        for code, category in categories.items():
            if code == "?":
                continue
            iri = NS + class_name(feature, category)
            cls = element(root, OWL, "Class", "about", iri)
            element(cls, RDFS, "subClassOf", "resource", NS + "Mushroom")
            classes[code] = iri
        feature_classes.append(classes)

    for index in ids:
        individual = element(root, OWL, "NamedIndividual", "about", NS + mushroom_id(index))
        element(individual, RDF, "type", "resource", NS + "Mushroom")
        for classes, code in zip(feature_classes, features[index]):
            if code != "?":
                element(individual, RDF, "type", "resource", classes[code])

    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
