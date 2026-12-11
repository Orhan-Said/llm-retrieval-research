"""Seeded name generation for the synthetic vault.

Everything is invented, so a model cannot answer vault questions from what it
memorised in training: places, vendors, project codenames and components are
pseudo-words built from syllables, and people are random first/last pairs.
"""

from __future__ import annotations

import random

FIRST = (
    "Ana Bo Carla Dmitri Elif Farid Greta Hugo Ines Jonas Keiko Leo Mira Nils Oksana Pablo "
    "Quinn Rania Soren Tala Uma Viktor Wren Xavi Yara Zoran Amara Bram Chidi Dalia Emre Freya "
    "Goran Hana Idris Jolene Kofi Lena Mateo Nadia Omar Petra Rafael Selma Tomas Ulla Vera "
    "Wojtek Ximena Yusuf Zelda Aiko Bastian Camille Darius Esme Fintan Gisela Hamid Ilse Jarek "
    "Katya Lorcan Malin Nuno Orla Pavel Rosalind Stellan Tamsin Urs Valeria Wim Yelena Zane "
    "Anouk Benedikt Chiara Dov Eero Fenna Gideon Halima Ivo Jacinta Kasper Liesel Marek Niamh "
    "Otis Paloma Rurik Sanna Teodor Una Vasil Willa Yannick Zofia Arjun Beatriz Cormac Dagny "
    "Emeka Florin Gwen Henrik Isolde Jiro Kalinda Ludo Maren Nico Odette Piotr Runa Sigrid "
    "Thiago Ursula Vito Wanda"
).split()

LAST = (
    "Ruiz Chen Okafor Lindqvist Marchetti Novak Hadad Brennan Sorensen Tanaka Vasquez Kowalski "
    "Adeyemi Bergstrom Castellano Dumont Eriksen Fontaine Galloway Hoffmann Ivanov Jankowski "
    "Karlsson Lombardi Moreau Nakamura Oyelaran Petrov Quintero Rasmussen Salazar Thorsen "
    "Ueda Valdez Wachowski Yilmaz Zamora Abbasi Bianchi Calloway Delacroix Esposito Fischer "
    "Grigoryan Halvorsen Ibarra Jorgensen Kaplan Laurent Mwangi Nystrom Ortega Pellegrini "
    "Rahimi Sandoval Tkachenko Underhill Varga Weller Yamada Ziegler Almeida Baptiste Cardoso "
    "Dragomir Echeverria Farrow Gunnarsson Hartmann Inoue Jovanovic Keane Lindholm Madaki "
    "Nordin Oduya Pereira Rinaldi Stoica Takeda Uzun Vesely Whitlock Yoon Zubiri Ashworth "
    "Bellamy Cisneros Dvorak Engel Fairbairn Gallardo Holmberg Iglesias Jablonski Kimura "
    "Lachance Mbeki Nordstrom Olawale Paredes Reinholt Silvestri Toivonen Urquhart Venter "
    "Wexler Yoshida Zielinski Arvidsson Brandao Cavanagh Dimitrov Eklund Faulkner Gashi "
    "Hendriksen Imamura Juarez Kovacs Lundgren Montoya Nazari Ostrowski Pacheco Roussel "
    "Szabo Tolliver Ulloa Vandermeer Wolcott Yeboah"
).split()

ONSETS = ("b br c d dr f g gr h k kl l m n p pr qu r s st t tr v z th sk vl".split())
VOWELS = ("a e i o u ae ei ou io ia".split())
CODAS = ("", "", "n", "r", "l", "s", "m", "th", "x", "rn", "lt", "nd")

COMPONENT_KINDS = (
    "gateway ledger router indexer scheduler broker cache relay mixer planner monitor "
    "resolver courier archive notifier"
).split()


class Namer:
    """Hands out names that are unique across the whole world."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.used: set[str] = set()
        self.ids = {"INC": 1000, "ADR": 100}

    def _word(self, syllables: int) -> str:
        parts = []
        for i in range(syllables):
            coda = self.rng.choice(CODAS) if i == syllables - 1 else ""
            parts.append(self.rng.choice(ONSETS) + self.rng.choice(VOWELS) + coda)
        return "".join(parts).capitalize()

    def word(self, low: int = 2, high: int = 3) -> str:
        for _ in range(10_000):
            w = self._word(self.rng.randint(low, high))
            if 5 <= len(w) <= 10 and w not in self.used:
                self.used.add(w)
                return w
        raise RuntimeError("name space exhausted")

    def person(self) -> str:
        for _ in range(10_000):
            name = f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}"
            if name not in self.used:
                self.used.add(name)
                return name
        raise RuntimeError("person name space exhausted")

    def component(self) -> str:
        for _ in range(10_000):
            name = f"{self._word(2).lower()}-{self.rng.choice(COMPONENT_KINDS)}"
            if name not in self.used:
                self.used.add(name)
                return name
        raise RuntimeError("component name space exhausted")

    def serial(self, prefix: str) -> str:
        self.ids[prefix] += self.rng.randint(1, 7)
        return f"{prefix}-{self.ids[prefix]:04d}"
