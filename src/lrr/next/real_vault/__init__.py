"""The question set on a real vault: the documentation of the Obsidian Tasks plugin.

The synthetic vaults use invented names, which may favour keyword search. This
follow-up reads a vault kept by people (pinned checkout under data/raw, never
committed), draws thirty question slots with a fixed seed, renders packets for
model sessions run outside this code, checks their replies without any model call,
and runs the retrieval methods of the main study on the questions that pass.
"""
