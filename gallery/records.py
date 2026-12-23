"""Читает компактный индекс галереи и отдельные локальные записи с деталями."""

import json


def index(path):
    return json.JSONDecoder().raw_decode(path.read_text().split("const DATA=", 1)[1])[0]


def detail(path, key):
    text = (path.parent / (path.stem + "_data") / (key + ".js")).read_text()
    return json.loads(text.removeprefix("showFormula(").removesuffix(");"))
