"""Unit tests for the optional Moon Pavilion Daughter (花兒) NPC."""

from pathlib import Path

from mochi.terrarium.daughter import (
    DaughterNpc,
    MOOD_LONGING_WIND,
    MOOD_MOON_CALM,
    MOOD_WARM_JOY,
    classify_poem_mood,
)
from mochi.terrarium.protocol import (
    DaughterInstallCommand,
    DaughterReciteCommand,
    parse_player_command,
)


def test_uninstalled_daughter_is_honest_and_offline(tmp_path: Path) -> None:
    npc = DaughterNpc(data_dir=tmp_path / "missing", granddaughter_dir=tmp_path / "missing_gd")
    assert not npc.is_installed()
    assert not npc.is_granddaughter_installed()
    res = npc.recite("~今夜的月")
    assert res["installed"] is False
    assert res["granddaughter_installed"] is False
    assert res["poem"] == ""
    snap = npc.snapshot()
    assert snap["installed"] is False


def test_protocol_parses_daughter_commands() -> None:
    c1 = parse_player_command({"command": "daughter_recite", "prompt": "~今夜的月", "player_seq": 7})
    assert isinstance(c1, DaughterReciteCommand)
    assert c1.prompt == "~今夜的月"
    assert c1.player_seq == 7

    c2 = parse_player_command({"command": "daughter_install", "player_seq": 8})
    assert isinstance(c2, DaughterInstallCommand)
    assert c2.player_seq == 8


def test_installed_daughter_samples_deterministically_on_cpu() -> None:
    npc1 = DaughterNpc()
    npc2 = DaughterNpc()
    assert npc1.is_granddaughter_installed()
    r1 = npc1.recite("~今夜的月", length=20, temperature=0.8, seed=123)
    r2 = npc2.recite("~今夜的月", length=20, temperature=0.8, seed=123)
    assert r1["poem"].startswith("今夜的月")
    assert r1["poem"] == r2["poem"]
    assert r1["reply_poem"] == r2["reply_poem"]
    assert len(r1["poem"]) > 6


def test_poem_mood_classifier_covers_all_three_moods() -> None:
    assert classify_poem_mood("春花笑暖香歌") == MOOD_WARM_JOY
    assert classify_poem_mood("今夜的月夢星靜荷燈") == MOOD_MOON_CALM
    assert classify_poem_mood("秋風寒雨霜雪離淚") == MOOD_LONGING_WIND


def test_mother_and_granddaughter_converse_when_both_present() -> None:
    base = DaughterNpc()
    if not base.is_installed():
        return
    # Point both slots at the local archive to verify duo turn-taking & prompt handoff
    duo = DaughterNpc(data_dir=base.data_dir, granddaughter_dir=base.data_dir)
    assert duo.is_installed() and duo.is_granddaughter_installed()
    res = duo.recite("~春風花笑", length=18, temperature=0.8, seed=7)
    assert res["speaker"] in ("花兒", "小花兒")
    assert res["reply_speaker"] in ("花兒", "小花兒")
    assert res["speaker"] != res["reply_speaker"]
    assert len(res["poem"]) > 4 and len(res["reply_poem"]) > 4
    assert res["mood"] in (MOOD_WARM_JOY, MOOD_MOON_CALM, MOOD_LONGING_WIND)
