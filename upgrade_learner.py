"""Learn which level-up card to pick from how long runs last.

Each pick is scored by how much longer the run lasted than other runs that got
that far. A Bayesian linear model turns those scores into a value for every
card, given what is already owned. Known evolutions and a rough card ranking
are only the starting belief; results from real runs override them.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from upgrade_policy import BASE_VALUE

HISTORY_PATH = Path(__file__).parent / "data" / "upgrade_history.jsonl"
STARTING_BUILD = {"Garlic": 1}  # Poe's own weapon.
RUN_SECONDS = 1800.0  # A full run. Time past it is no better.
HALF_LIFE_RUNS = 100  # Movement improves, so old results slowly lose weight.

PASSIVES = {
    "Spinach", "Armor", "Hollow Heart", "Pummarola", "Empty Tome", "Candelabrador", "Bracer",
    "Spellbinder", "Duplicator", "Wings", "Attractorb", "Clover", "Crown", "Stone Mask",
    "Skull O'Maniac", "Tiragisu", "Torrona's Box", "Silver Ring", "Gold Ring",
    "Metaglio Left", "Metaglio Right", "Parma Aegis", "Karoma's Mana",
}
# Items that evolve or unite when owned together.
EVOLUTIONS = {frozenset(pair) for pair in (
    ("Whip", "Hollow Heart"), ("Magic Wand", "Empty Tome"), ("Knife", "Bracer"),
    ("Axe", "Candelabrador"), ("Cross", "Clover"), ("King Bible", "Spellbinder"),
    ("Fire Wand", "Spinach"), ("Garlic", "Pummarola"), ("Santa Water", "Attractorb"),
    ("Runetracer", "Armor"), ("Lightning Ring", "Duplicator"), ("Pentagram", "Crown"),
    ("Gatti Amari", "Stone Mask"), ("Song of Mana", "Skull O'Maniac"),
    ("Shadow Pinion", "Wings"), ("Clock Lancet", "Silver Ring"), ("Clock Lancet", "Gold Ring"),
    ("Laurel", "Metaglio Left"), ("Laurel", "Metaglio Right"),
    ("Pako Battiliar", "Hollow Heart"), ("Ammo Appalate", "Bracer"), ("Garneton", "Spinach"),
    ("Unearthly Bolt", "Tiragisu"), ("Glass Fandango", "Wings"), ("Santa Javelin", "Clover"),
    ("Gaze of Gaea", "Parma Aegis"), ("Magi-Stone", "Karoma's Mana"),
    ("Khukuri", "Parma Aegis"), ("Peachone", "Ebony Wings"),
    ("Phiera Der Tuphello", "Eight The Sparrow"), ("Phiera Der Tuphello", "Tiragisu"),
    ("Eight The Sparrow", "Tiragisu"), ("Flames of Misspell", "Torrona's Box"),
    ("Victory Sword", "Torrona's Box"), ("The Splashers", "Spellbinder"),
    ("Twin Dragon", "Karoma's Mana"), ("Eagle Gun", "Spinach"), ("Sanguine Star", "Stone Mask"),
    ("Bullova", "Skull O'Maniac"), ("Emerald Rapture", "Crown"),
)}
# Weapons that evolve at their top level without any other item.
EVOLVES_ALONE = {"Bracelet", "Fleuret", "Super Missile", "Flamberge", "Saber Machine Gun",
                 "Town Sword", "Glaive"}


# The player's own advice for the first passive item, where it differs from the
# general ranking. Extra experience pays off most early. Results can outweigh it.
FIRST_PASSIVE_VALUE = {"Crown": 1.0}


def features(card: str | None, build: dict[str, int]) -> list[str]:
    """Describe one possible pick as the parts whose values are learned."""
    if card is None:
        return ["unread"]
    found = [f"card:{card}"]
    if card in build:
        found.append("upgrade")
    else:
        kind = "passive" if card in PASSIVES else "weapon"
        owned = sum((name in PASSIVES) == (card in PASSIVES) for name in build)
        found.append(f"new {kind}:{min(owned, 5)}")
        if kind == "passive" and owned == 0:
            found.append(f"first passive:{card}")
    partners = sorted(name for name in build if frozenset((card, name)) in EVOLUTIONS)
    level = build.get(card, 0)
    if card not in PASSIVES:
        # Weapons evolve only once fully leveled, so spreading levels thin
        # never gets there. Finishing one that can evolve matters most.
        found.append(f"weapon level:{min(level, 7)}")
        if level >= 3 and (partners or card in EVOLVES_ALONE):
            found.append("finishing")
    elif level:
        partners = []  # Any level of the passive is enough for the evolution.
    if not level and not partners and card not in EVOLVES_ALONE and owned >= 2:
        found.append("filler")  # It takes one of the last of six slots.
    if partners:
        found.append("evolves")
        found.extend("evolves:" + "+".join(sorted((card, name))) for name in partners)
    return found


def starting_value(feature: str) -> float:
    if feature.startswith("card:"):
        return .15 * (BASE_VALUE.get(feature[5:], 6.5) - 7.0)
    if feature.startswith("first passive:"):
        return FIRST_PASSIVE_VALUE.get(feature[14:], 0.0)
    if feature.startswith("weapon level:"):
        return .08 * int(feature[13:])
    return {"finishing": .5, "filler": -.6, "upgrade": .3, "evolves": .5,
            "unread": -.2}.get(feature, 0.0)


def _is_time(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


class UpgradeLearner:
    """Choose cards by learned value, and learn from finished runs."""

    PRIOR_SD = .3  # How far a card's real value may be from its starting one.
    # The random card offers already force variety, so little more is needed.
    # Full Thompson sampling (1.0) lost more runs than it learned from.
    EXPLORATION = .1

    def __init__(self, policy_dir: Path | None = None, seed: int | None = None) -> None:
        self.history_path = policy_dir / HISTORY_PATH.name if policy_dir else HISTORY_PATH
        self.random = np.random.default_rng(seed)
        self.runs: list[tuple[float, list[tuple[float, list[str]]]]] = []
        try:
            lines = self.history_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                self._add_run(json.loads(line))
            except (ValueError, TypeError, AttributeError):
                continue  # One damaged record must not lose the rest.
        self._fit()
        self.new_run()

    # The current run.

    def new_run(self) -> None:
        self.build = dict(STARTING_BUILD)
        self.choices: list[dict[str, object]] = []

    def choose(
        self, cards: list[str | None], raw: list[str] | None = None, *,
        seconds: float = 0.0, explore: bool = True,
    ) -> int:
        """Return the card to pick, and remember it as part of this run."""
        if not cards:
            return 0
        self._read_levels(cards, raw or [])
        # A slightly varied belief tries uncertain cards a little more often.
        belief = (self.mean + self.EXPLORATION * self.spread @ self.random.standard_normal(len(self.mean))
                  if explore else self.mean)
        self.last_values = [self._value(features(card, self.build), belief, explore)
                            for card in cards]
        index = int(np.argmax(self.last_values))
        card = cards[index]
        self.choices.append({"seconds": round(seconds, 1), "card": card,
                             "build": dict(self.build)})
        if card is not None:
            self.build[card] = self.build.get(card, 0) + 1
        return index

    def undo_choice(self) -> None:
        """Forget the last pick, because the click did not register."""
        if self.choices:
            self.build = dict(self.choices.pop()["build"])

    def _read_levels(self, cards: list[str | None], raw: list[str]) -> None:
        """Correct the build from the cards: chests also raise levels."""
        for card, text in zip(cards, raw):
            level = re.search(r"\blevel\s*:?\s*(\d)\b", text, re.IGNORECASE)
            if card is not None and level and int(level[1]) >= 2:
                self.build[card] = int(level[1]) - 1

    def _value(self, found: list[str], belief: np.ndarray, explore: bool) -> float:
        total = 0.0
        for feature in found:
            if feature in self.index:
                total += float(belief[self.index[feature]])
            else:  # Never tried, so only the starting belief applies.
                total += starting_value(feature)
                if explore:
                    total += self.EXPLORATION * self.PRIOR_SD * float(self.random.standard_normal())
        return total

    # Learning.

    def record_run(self, run: dict[str, object]) -> None:
        record = {**run, "choices": self.choices}
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        self._add_run(record)
        self._fit()

    def _add_run(self, run: dict) -> None:
        seconds = run.get("seconds")
        if not _is_time(seconds):
            return
        choices = run.get("choices")
        if choices is None:
            choices = self._choices_from_picks(run.get("picks") or [], seconds)
        # A run joined midway has a later game clock than its own timer.
        clock = run.get("game_seconds")
        joined_at = max(0.0, clock - seconds) if _is_time(clock) else 0.0
        self.runs.append((
            min(seconds + joined_at, RUN_SECONDS),
            [(choice["seconds"] + joined_at, features(choice["card"], choice["build"]))
             for choice in choices],
        ))

    @staticmethod
    def _choices_from_picks(picks: list[str], seconds: float) -> list[dict[str, object]]:
        """Rebuild choices for runs saved before each one was recorded."""
        build, choices = Counter(STARTING_BUILD), []
        for number, pick in enumerate(picks):
            card = None if pick.startswith("Unknown card slot ") else pick
            choices.append({"seconds": seconds * number / len(picks), "card": card,
                            "build": dict(build)})
            if card is not None:
                build[card] += 1
        return choices

    def _fit(self) -> None:
        """Refit all values from the recorded runs."""
        names = sorted({name for _, choices in self.runs for _, found in choices
                        for name in found})
        self.index = {name: position for position, name in enumerate(names)}
        ends = np.array([end for end, _ in self.runs])
        weights = .5 ** (np.arange(len(self.runs))[::-1] / HALF_LIFE_RUNS)
        precision = np.eye(len(names)) / self.PRIOR_SD ** 2
        prior = np.array([starting_value(name) for name in names])
        pull = np.zeros(len(names))
        for number, (end, choices) in enumerate(self.runs):
            for at, found in choices:
                # Compare only with runs still alive at this point. Otherwise
                # cards offered late would look good just for being late.
                peers = ends >= at
                if peers.sum() < 2:
                    continue
                share = weights[peers]
                usual = float(np.average(ends[peers], weights=share))
                spread = float(np.sqrt(np.average((ends[peers] - usual) ** 2, weights=share)))
                score = float(np.clip((end - usual) / max(spread, 30.0), -2.5, 2.5))
                # Picks in one run share its luck, so each counts for less.
                weight = float(weights[number]) / np.sqrt(len(choices))
                columns = [self.index[name] for name in found]
                precision[np.ix_(columns, columns)] += weight
                pull[columns] += weight * (score - prior[columns].sum())
        covariance = np.linalg.inv(precision)
        self.mean = prior + covariance @ pull
        self.spread = np.linalg.cholesky((covariance + covariance.T) / 2)
