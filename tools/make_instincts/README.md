How `sim/instincts.npz` was made: `hunt.py` is the first version of the simulation, `matrix.py` holds simple
hand-written behaviours (walk, graze, flee, chase), and `clone.py` trains the small brains to copy them
(behaviour cloning). Generation 0 of every world starts from these instincts plus random noise.
Run: `python clone.py` (writes instincts.npz here).
