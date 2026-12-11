"""The neutral sentences that fill an aside note (family "same").

Only 11 of the 75 entries of `lrr.vault.filler` pass the stem rule of `settings.py`,
too few to fill an aside, so these 48 were written for this package. None holds a
digit, a weekday or month name, a nickname phrase of `lrr.vault.world.ALIASES`, an
answer string, or a word stem that a question shares beyond the allowed function
words; the proof checks all of this again on every built vault.
"""

from __future__ import annotations

NEUTRAL: tuple[str, ...] = (
    "The kettle on the third floor is broken again.",
    "Drizzle all morning, sunshine by lunch.",
    "Somebody left pastries in the kitchen.",
    "The printer jammed twice before noon.",
    "Found a quiet corner near the window.",
    "The plants by the stairs need watering.",
    "Coffee beans ran out halfway through the morning.",
    "Roadworks make parking tight.",
    "The lift is slow today.",
    "Someone brought homemade cookies.",
    "The heating is too warm in the afternoons.",
    "Bikes keep piling into the rack outside.",
    "The window blinds got stuck halfway.",
    "The canteen queue stretched to the door.",
    "The fridge gets cleared every week.",
    "Spotted a fox in the car park.",
    "Headphones on, door closed.",
    "The snack cupboard is nearly empty.",
    "A long walk around the block helped.",
    "The wifi dropped briefly.",
    "The new chairs feel comfortable.",
    "Clutter piles on the desk again.",
    "The corridor smells like fresh paint.",
    "Jotted down thoughts on paper today.",
    "The kitchen clock is fast.",
    "Ordered a new mouse; the old one squeaks.",
    "Cleared out the inbox before lunch.",
    "Tea today, for a change.",
    "The umbrella stand is full again.",
    "Someone keeps moving the stapler.",
    "The sunset from the balcony looked nice.",
    "The fruit bowl got refilled.",
    "Grey skies forecast again.",
    "Booked a desk by the window for tomorrow.",
    "Quiet morning, busy afternoon.",
    "The water cooler makes odd noises.",
    "Borrowed a novel from the swap shelf.",
    "The car park barrier is stuck.",
    "Birthday cake in the kitchen later.",
    "Left a parcel downstairs.",
    "The radiator clanks every morning.",
    "Swapped desks with somebody near the stairs.",
    "The coffee machine needs descaling.",
    "Lost a pen, found two others.",
    "Watered the desk cactus.",
    "The blinds on the south side stay down.",
    "Sticky notes everywhere this week.",
    "Phone battery died by lunchtime.",
)
