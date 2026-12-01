# Hunters vs Prey: 1,200 generations of co-evolution

Code and data behind the video **"Prehistoric Hunters vs Prey From the Future (1,200-Generation Evolution Simulation)"** on [@kieen_sandbox](https://www.youtube.com/@kieen_sandbox).

Six hunters and forty antelope live on a 100 × 100 field with grass and bushes. Every creature is controlled by a tiny neural network. After every hunt, the animals that survived longest and the hunters that ate most have more offspring (genetic algorithm with mutation). Nothing about strategy is programmed in: sprinting, fleeing, hiding, calling and hunting inside bushes all evolved on their own.

## The rules

| Rule | Value |
|---|---|
| Field | 100 × 100 units, 8 bushes (radius 6), 16 grass patches |
| Population per arena | 40 prey, 6 hunters, 500 steps per hunt |
| Sight | 20 units; an animal inside a bush is seen only within 3 units |
| Call | heard up to 30 units away; a prey calling at the hunter it watches halves that hunter's catch chance |
| Speed | walk 0.8 / step; sprint 1.35 (prey) and 1.5 (hunters), sprinting drains stamina |
| Catching | within 1.6 units, base chance 0.45; crowds confuse hunters, packs help them, pounce from a bush × 1.5 |
| Brains | prey: 25 inputs → 16 neurons → 4 outputs; hunters: 22 → 16 → 3, plus direct input→output links |
| Evolution | 640 prey and 96 hunters per world, shuffled into 16 arenas × 2 hunts each generation; tournament of 3, 4 elites, mutation rate 0.1, sigma 0.15 |
| Scale | 32 independent worlds × 1,200 generations = 1,228,800 hunts |

All parameters are in `P = dict(...)` at the top of `sim/hunt2.py`. Generation 0 starts from simple "instinct" brains (`sim/instincts.npz`), made by cloning a hand-written walk/graze/chase behaviour (`tools/make_instincts/`).

## Run it

```
pip install -r requirements.txt
cd sim
python hunt2.py --worlds 32 --gens 1200        # about 2 hours on 36 CPU cores; resumes after a crash
python make_matches.py --results results --worlds 0   # time-travel matches as replays
python call_stats.py --results results --gens 200,1199
```

`hunt2.py` writes `results/world_XXX/` with `history.json` (per-generation means), `probes.json` (behaviour probes every 25 generations), `time_travel.json` (13 × 13 tournament), saved brains every 25 generations and replays of selected generations.

## Where every number in the video comes from

```
python analysis/video_numbers.py                                   # 32-world numbers, from data/summary
python analysis/world0_replay_stats.py --replays data/world_000    # "in this world" numbers, from the replays
```

| In the video | Value | Source |
|---|---|---|
| Same-generation score, gen 0 / 200 / 300 / 400 / 1200 | 30.4 / 27.8 / 26.7 / 26.0 / 25.0 of 40 | `video_numbers.py` |
| Sprinters (gen 100) vs the original herd | 34.9 of 40 (87%) | `video_numbers.py` |
| Match 1: hunters 1199 vs herd 0 | 35.5 | `video_numbers.py` |
| Match 2: hunters 0 vs herd 1199 | 21.5 | `video_numbers.py` |
| Match 3: hunters 100 vs herd 1199 | 17.7 | `video_numbers.py` |
| Gen 100 lost to gen 0 against the final herd | 31 of 32 worlds | `video_numbers.py` |
| Gen 100 worst of 13 generations tested | 26 of 32 worlds | `video_numbers.py` |
| Long-range sprinting peaked above 80% / later fell below 20% | 21 / 17 worlds | `video_numbers.py` |
| Long-range sprinting vs result against the final herd | r = −0.35 | `video_numbers.py` |
| World 0, sprinting far from any animal, gen 25 → 1199 | 69% → 26% of sprint steps (85% → 27% of sprint starts) | `world0_replay_stats.py` |
| World 0, hunters inside bushes when nothing is within 20 units | 0% → 25% | `world0_replay_stats.py` |
| Calling in the open vs inside a bush | see `call_stats.py` | needs the saved brains |

The brains are saved every 25 generations, and the time-travel tournament uses every 100th generation (0, 100, …, 1100, 1199).

## Data

* `data/summary/` – `history.json`, `probes.json`, `time_travel.json` for all 32 worlds.
* Release **v1.0** – replays of world 0 (`replay_genXXXX.npz`) and the time-travel match replays. Unzip into `data/`.
* Replay format: `frames` (steps × 46 × 7). Rows 0–39 are prey `[x, y, alive, in_bush, calling, sprint, energy]`, rows 40–45 are hunters `[x, y, alive, in_bush, handling, sprint, energy]`; `events` is a JSON list of `[step, "catch"|"miss", hunter, prey, crowd, pack]`.

## References

* Van Valen, L. (1973). A new evolutionary law. *Evolutionary Theory* 1: 1–30.
* Wilson, A. M. et al. (2013). Locomotion dynamics of hunting in wild cheetahs. *Nature* 498: 185–189.
* Carroll, L. (1871). *Through the Looking-Glass, and What Alice Found There.*

## License

MIT – see `LICENSE`.
