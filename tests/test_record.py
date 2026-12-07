"""Replay recording tests: one frame per move, data that matches the game, a page with it baked in."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from marl.record import load, record, write  # noqa: E402


def test_frames_follow_the_game():
    data = record(load(["heuristic", "Rand=random"]), n_games=4, seed=1)
    assert [p["name"] for p in data["players"]] == ["heuristic", "Rand"]
    assert len(data["games"]) == 4
    for g in data["games"]:
        first, last = g["frames"][0], g["frames"][-1]
        assert {e["type"] for e in first["events"]} == {"start", "reload"}
        actions = [e for f in g["frames"][1:] for e in f["events"] if e["type"] == "action"]
        assert len(actions) == len(g["frames"]) - 1  # one move per frame after the deal
        assert last["events"][-1]["type"] == "end" and last["table"]["turn"] is None
        winner = [s for s, p in g["places"].items() if p == 1]
        assert g["truncated"] or (len(winner) == 1 and last["table"]["hp"][winner[0]] > 0)
        t = first["table"]
        assert len(t["shells"]) == t["live"] + t["blank"] and sum(t["shells"]) == t["live"]


def test_write_json_and_html(tmp_path):
    data = record(load(["heuristic", "random"]), n_games=4)
    write(data, str(tmp_path / "r.json"))
    assert json.loads((tmp_path / "r.json").read_text())["games"][0]["seats"] == data["games"][0]["seats"]
    write(data, str(tmp_path / "r.html"))
    page = (tmp_path / "r.html").read_text()
    assert page.startswith("<!doctype html>") and "__REPLAY_DATA__" not in page
    baked = page.split('<script id="replay-data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(baked)["players"] == data["players"]


def test_names_must_be_unique():
    try:
        load(["heuristic", "heuristic"])
    except ValueError as e:
        assert "unique" in str(e)
    else:
        raise AssertionError("two players with one name should be refused")
