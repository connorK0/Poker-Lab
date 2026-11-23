"""Next-action prediction in full no-limit hold'em, with a 30-minute CPU pilot budget.

At 100 bb, simulate whole heads-up hands with disjoint populations for training,
temperature calibration and testing. Train on Phase 1 archetype parameter draws.
Test on independent ten-player leagues from the same family and four-player leagues
of unseen policies (check/call, two pot-odds variants and uniform legal actions).
Every hand and all of its decisions belong to one league. A separate synthetic
six-player fit transfers to the 13 Pluribus professionals at the same table size.
The human benchmark uses only the pinned published Pluribus data, with no fitting or
calibration on it. The two table sizes support separate claims.

Predict fold, check/call or bet/raise using the public situation, board texture,
up to six earlier actions in the current hand and shrunk stats from completed hands.
Use the same rows for the existing boosted-tree learner, an MLP, a GRU and a GRU
with shuffled prefixes. The latter shuffles only real tokens within each row and
keeps their street tags. The MLP also trains on the first half of the training
leagues to estimate the effect of more distinct players. All architectures receive
the same feature values. Player IDs and group assignments are for evaluation only.

Training chooses a history budget uniformly from 0, 30, 100 and 300 hands, limited
to the available completed prefix. Use one draw per player and hand. Compare all
budgets on the same evaluation decisions after the first 300 hands. For each budget
freeze the profile to that many initial hands. Fit one temperature per model on
independent synthetic calibration leagues. Score mean log loss per opponent, then
average equally across opponents within a league and equally across leagues.
Use paired t intervals across independent synthetic evaluation leagues with fixed
training and calibration fits. Pluribus's players share hands and sessions, so its
per-player average is descriptive. Report pooled Brier score and top-label
calibration error, plus per-street and per-opponent loss. No outcome, unshown cards
or later action in the current hand is an input to the predictor.

Develop on seeds 98 and 99. The seed-2026 checkpoint is for prediction and transfer.
The follow-on exploit comparison requires a response model and paired simulations
to measure changes in bb/100. Logged action labels do not give the counterfactual
payoff of an action that was not taken.

Pre-registered seed-2026 design. Four hundred hands per player at 100 bb, 80 bot
equity rollouts per estimate, and 12 neural epochs. At two seats, the ten training,
two calibration and eight in-family test leagues each have ten players, two per
archetype. The eight off-family leagues have four players each. This yields 46,400
heads-up hands, including 20,000 training hands. At six seats, two 30-player training
leagues and one 30-player calibration league add 6,000 simulated hands. For the
synthetic tests score hands 301–400. For Pluribus score each professional's actions
after 300 hands in the dataset's numeric session order.

Development seeds 98 and 99 used fewer simulated leagues, 150 hands per player, four
neural epochs, history budgets 0, 10, 30 and 100, and no scored human data. At the largest
development history budget, the MLP beat the tree in both cohorts in both runs. The
MLP benefited from more training leagues on archetypes and from a longer prior history
in both cohorts. Ordered and shuffled GRUs had similar losses.

P1. At 100 history hands, the MLP's mean gain over the tree is positive in both
    heads-up cohorts.
P2. The MLP's mean loss falls by more than 0.04 nats/decision from 0 to 300 history
    hands in both heads-up cohorts.
P3. At 100 history hands, the ordered GRU's mean gain over the shuffled GRU has
    absolute value below 0.01 nats/decision in both heads-up cohorts.
P4. At 100 history hands, the full-data MLP improves over the half-data MLP by more
    than 0.005 nats/decision on in-family test opponents.
P5. At 100 history hands, the MLP's mean gain over the tree on the Pluribus human
    benchmark is below 0.02 nats/decision.

Advance the MLP to an exploit comparison only if both heads-up paired 95% intervals
at 100 hands are entirely above zero. Human transfer and GRU findings inform
separate follow-up hypotheses. Reproduce with
``python -m experiments.holdem_action_learning --seed 2026``.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import softmax

from experiments.common import REPO_ROOT, RESULTS_ROOT, derive_seeds, run_metadata, save_json
from experiments.datasets import PHH_DATASET_COMMIT, PHH_DATASET_URL, content_sha256, phh_dataset
from poker_lab.bots.league import LeagueConfig, run_league
from poker_lab.bots.population import make_population
from poker_lab.engine.basic_agents import CallingAgent
from poker_lab.evaluation.intervals import t_interval
from poker_lab.evaluation.metrics import brier, expected_calibration_error, per_row_log_loss
from poker_lab.profiling.features import profile_features
from poker_lab.profiling.profile_store import uniform_shrinker
from poker_lab.profiling.situations import SITUATION_FEATURES, decision_points
from poker_lab.profiling.stats import hand_counters
from poker_lab.schema import HandHistory, Street, redact_hole_cards
from poker_lab.strategy import PotOddsStrategy, StrategyAgent, UniformRandomStrategy

HISTORY = (0, 30, 100, 300)
PREFIX_LENGTH = 6
TOKEN_WIDTH = 7  # valid, same actor, action one-hot (3), street, log chip amount
N_BOARD_FEATURES = 4
N_SITUATION = len(SITUATION_FEATURES) + N_BOARD_FEATURES
MODELS = ("tree", "mlp", "gru", "shuffled_gru")
STREETS = tuple(s.value for s in Street)
CACHE = REPO_ROOT / "experiments" / "cache" / "holdem_action_learning"
OUT = RESULTS_ROOT / "phase3" / "holdem_action_learning"
LEAGUE_PLAN = (
    ("train", 10, 2, 2),
    ("calibration", 2, 2, 2),
    ("archetypes", 8, 2, 2),
    ("off_family", 8, 2, 0),
    ("train6", 2, 6, 6),
    ("calibration6", 1, 6, 6),
)


def board_texture(cards: tuple[str, ...]) -> tuple[float, ...]:
    ranks = sorted("23456789TJQKA".index(c[0]) + 2 for c in cards)
    suits = [c[1] for c in cards]
    return (
        max(ranks, default=0) / 14,
        float(len(ranks) - len(set(ranks))),
        float(max((suits.count(s) for s in set(suits)), default=0)),
        (max(ranks) - min(ranks)) / 12 if ranks else 0.0,
    )


def action_examples(hand: HandHistory):
    """(actor label, context, prefix, target), with the prefix strictly before the target."""
    board = hand.board_cards()
    textures = {s: board_texture(board[: s.board_size]) for s in Street}
    previous: list[tuple[str, int, int, float]] = []
    actions = (a for a in hand.actions if a.action_type.is_decision)
    for (pid, features, label), action in zip(decision_points(hand), actions, strict=True):
        prefix = np.zeros((PREFIX_LENGTH, TOKEN_WIDTH), dtype=np.float32)
        for i, (actor, kind, street, amount) in enumerate(previous[-PREFIX_LENGTH:]):
            prefix[i] = (1, actor == pid, kind == 0, kind == 1, kind == 2, street / 3, amount)
        yield pid, (*features, *textures[action.street]), prefix, label
        chips = action.total_bet if action.action_type.is_aggressive else action.amount
        previous.append((pid, label, action.street.index, math.log1p(chips / hand.table.big_blind)))


def extract(hand: HandHistory, pop_index: dict[str, int], seq: int) -> list[tuple]:
    return [
        (pop_index[pid], seq, *context, *prefix.ravel(), label)
        for pid, context, prefix, label in action_examples(hand)
    ]


@dataclass(frozen=True)
class ControlSpec:
    player_id: str
    policy: str
    seed: int

    def make_agent(self, *, equity_samples: int = 150):
        if self.policy == "calling":
            return CallingAgent()
        if self.policy == "uniform":
            return StrategyAgent(UniformRandomStrategy())
        cutoff = 0.65 if self.policy == "pot_odds_loose" else 0.80
        return StrategyAgent(
            PotOddsStrategy(seed=self.seed, equity_samples=equity_samples, raise_equity=cutoff)
        )


@dataclass(frozen=True)
class Job:
    split: str
    index: int
    seats: int
    per_archetype: int
    hands_per_player: int
    seed: int


def simulate(job: Job):
    pop_seed, hand_seed = derive_seeds(job.seed, 2)
    prefix = f"{job.split}-{job.index}-"
    rng = np.random.default_rng(pop_seed)
    if job.split == "off_family":
        players = [
            ControlSpec(prefix + policy, policy, int(rng.integers(2**31)))
            for policy in ("calling", "pot_odds_loose", "pot_odds_tight", "uniform")
        ]
    else:
        players = make_population(job.per_archetype, rng, id_prefix=prefix)
    config = LeagueConfig(
        hands_per_player=job.hands_per_player,
        block_hands=50,
        table_size=job.seats,
        equity_samples=80,
    )
    result = run_league(players, config, seed=hand_seed, workers=1, extractor=extract)
    return job, result


@dataclass
class Pool:
    rows: np.ndarray
    counters: list[np.ndarray]
    players: list[str]
    groups: np.ndarray
    hands: int


def pool_from_leagues(leagues: list[tuple]) -> Pool:
    rows, counters, players, groups = [], [], [], []
    hands = 0
    for job, league in leagues:
        extra = league.extra.copy()
        extra[:, 0] += len(players)
        rows.append(extra)
        counters.extend(league.counters)
        groups.extend([job.index] * len(league.player_ids))
        players.extend(league.player_ids)
        hands += league.hands_simulated
    return Pool(np.concatenate(rows), counters, players, np.asarray(groups), hands)


def generate(seed: int, workers: int, quick: bool, *, plan: tuple = LEAGUE_PLAN):
    layout = [
        (split, i, seats, per)
        for split, n, seats, per in plan
        for i in range(min(n, 2) if quick else n)
    ]
    jobs = [
        Job(*item, 150 if quick else 400, sub_seed)
        for item, sub_seed in zip(layout, derive_seeds(seed, len(layout)), strict=True)
    ]
    by_split = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, league in pool.map(simulate, jobs):
            by_split[job.split].append((job, league))
            print(
                f"Generated {job.split} league {job.index + 1} ({league.hands_simulated} hands)",
                flush=True,
            )
    train_leagues = by_split["train"]
    by_split["train_half"] = train_leagues[: len(train_leagues) // 2]
    return {name: pool_from_leagues(leagues) for name, leagues in by_split.items()}


def _fingerprint_files(root: Path, files: list[Path]) -> str:
    return content_sha256((path, path.relative_to(root).as_posix()) for path in files)


def read_sessions(payload):
    """Parse a small group of pinned Pluribus folders in one worker."""
    root, folders = payload
    from experiments.phase3_priors import session_key
    from poker_lab.importers import import_phh

    imported = import_phh(folders, root=root, allow_rake=False)
    if imported.rejected:
        raise ValueError(f"Pluribus import rejected {len(imported.rejected)} hands")
    rows = []
    for raw in imported.hands:
        hand = redact_hole_cards(raw)
        record = [
            (pid, context, prefix.ravel(), label)
            for pid, context, prefix, label in action_examples(hand)
        ]
        rows.append((session_key(hand.metadata["import.file"]), hand_counters(hand), record))
    return rows


def load_humans(workers: int):
    root = phh_dataset()
    base = root / "pluribus"
    files = sorted(base.rglob("*.phh"))
    if len(files) != 10_000:
        raise ValueError(f"Expected 10,000 Pluribus PHH files, found {len(files)} in {base}")
    digest = _fingerprint_files(root, files)
    # Version this representation independently of the upstream data hash.
    cached = CACHE / f"pluribus-public-prefix-v1-{digest[:16]}.npz"
    if cached.is_file():
        with np.load(cached, allow_pickle=False) as data:
            ids = data["players"].tolist()
            counts = list(np.split(data["counters"], data["offsets"]))
            human = Pool(data["rows"], counts, ids, np.zeros(len(ids), dtype=int), len(files))
    else:
        folders = sorted(p for p in base.iterdir() if p.is_dir())
        groups = [folders[i : i + 8] for i in range(0, len(folders), 8)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(read_sessions, [(root, g) for g in groups]))
        records = sorted((r for batch in batches for r in batch), key=lambda r: r[0])
        if len(records) != len(files):
            raise ValueError("Pluribus import count does not match the file count")
        people = sorted({pid for _, seats, _ in records for pid, _ in seats} - {"Pluribus"})
        index = {pid: i for i, pid in enumerate(people)}
        counts_by_player = {pid: [] for pid in people}
        rows = []
        for _, counters, actions in records:
            position = {}
            for pid, counters_row in counters:
                if pid != "Pluribus":
                    position[pid] = len(counts_by_player[pid])
                    counts_by_player[pid].append(counters_row)
            rows.extend(
                (index[pid], position[pid], *context, *prefix, label)
                for pid, context, prefix, label in actions
                if pid != "Pluribus"
            )
        counts = [np.asarray(counts_by_player[pid], dtype=np.int16) for pid in people]
        human = Pool(
            np.asarray(rows, dtype=np.float32),
            counts,
            people,
            np.zeros(len(people), dtype=int),
            len(files),
        )
        cached.parent.mkdir(parents=True, exist_ok=True)
        temp = cached.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            players=people,
            counters=np.concatenate(counts),
            offsets=np.cumsum([len(c) for c in counts])[:-1],
            rows=human.rows,
        )
        temp.replace(cached)
    source = {
        "url": PHH_DATASET_URL,
        "commit": PHH_DATASET_COMMIT,
        "sha256": digest,
        "hands": len(files),
        "human_players": len(human.players),
    }
    return human, source


@dataclass
class Examples:
    context: np.ndarray
    prefix: np.ndarray
    y: np.ndarray
    player: np.ndarray
    street: np.ndarray
    group: np.ndarray


def examples(
    pool: Pool,
    histories: tuple[int, ...],
    seed: int,
    n: int | None = None,
    limit: int | None = None,
) -> Examples:
    rows = pool.rows
    if n is not None:
        use = rows[:, 1] >= histories[-1]
        if limit is not None:
            use &= rows[:, 1] < histories[-1] + limit
        rows = rows[use]
    p, hand = rows[:, :2].astype(int).T
    totals = np.asarray([[counts[:h].sum(axis=0) for h in histories] for counts in pool.counters])
    features = profile_features(uniform_shrinker(), totals)
    if n is None:
        rng = np.random.default_rng(seed)
        # Index by player and hand so every decision in that hand sees the same history.
        draws = rng.random((len(pool.players), max(map(len, pool.counters))))
        eligible = np.searchsorted(histories, hand, side="right")
        budget = (draws[p, hand] * eligible).astype(int)
    else:
        budget = histories.index(n)
    context = np.column_stack((rows[:, 2 : 2 + N_SITUATION], features[p, budget]))
    prefix = rows[:, 2 + N_SITUATION : -1].reshape(-1, PREFIX_LENGTH, TOKEN_WIDTH)
    return Examples(
        context.astype(np.float32),
        prefix,
        rows[:, -1].astype(int),
        p,
        rows[:, 2].astype(int),
        pool.groups[p],
    )


def shuffle_prefix(prefix: np.ndarray, seed: int) -> np.ndarray:
    order = np.random.default_rng(seed).random(prefix.shape[:2])
    # Inactive tokens sort after real ones. Their contents are identical zeros.
    order += 2 * (prefix[:, :, 0] == 0)
    return np.take_along_axis(prefix, np.argsort(order, axis=1)[:, :, None], axis=1)


def fit_and_predict(
    train,
    calibration,
    evaluate,
    model,
    seed,
    epochs,
    *,
    device="cpu",
    architecture="compact",
    batch_size=512,
    record_resources=False,
):
    from poker_lab.profiling.action_model import ActionPredictor
    from poker_lab.profiling.neural_actions import NeuralActionPredictor, fit_temperature

    resources = {}
    if device.startswith("cuda"):
        import torch

        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    if model == "tree":

        def tabular(d):
            return np.column_stack((d.context, d.prefix.reshape(len(d.y), -1)))

        fit = ActionPredictor(random_state=seed).fit(tabular(train), train.y)

        def logits(d):
            return np.log(np.maximum(fit.predict_proba(tabular(d)), 1e-12))
    else:

        def prefix(d):
            if model == "shuffled_gru":
                return shuffle_prefix(d.prefix, seed)
            return d.prefix

        fit = NeuralActionPredictor(
            recurrent=model.endswith("gru"),
            seed=seed,
            epochs=epochs,
            device=device,
            architecture=architecture,
            batch_size=batch_size,
        )
        fit.fit(train.context, prefix(train), train.y)
        if record_resources:
            resources["parameters"] = sum(p.numel() for p in fit.net.parameters())

        def logits(d):
            return fit.logits(d.context, prefix(d))

    trained = time.perf_counter()
    temperature = fit_temperature(logits(calibration), calibration.y)
    scores = {key: softmax(logits(d) / temperature, axis=1) for key, d in evaluate.items()}
    if device.startswith("cuda"):
        resources["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    return (
        scores,
        temperature,
        {
            **resources,
            "train": trained - started,
            "calibrate_and_predict": time.perf_counter() - trained,
        },
    )


def _group_means(value: np.ndarray, data: Examples) -> tuple[np.ndarray, dict]:
    by_player = {int(p): float(value[data.player == p].mean()) for p in np.unique(data.player)}
    players_by_group = defaultdict(list)
    for p, g in zip(data.player, data.group, strict=True):
        players_by_group[int(g)].append(int(p))
    group_values = [
        np.mean([by_player[p] for p in set(players_by_group[g])]) for g in sorted(players_by_group)
    ]
    return np.asarray(group_values), by_player


def summarize(data: Examples, probabilities: dict[str, np.ndarray], players: list[str]) -> dict:
    losses = {model: per_row_log_loss(data.y, p) for model, p in probabilities.items()}
    rows = {}
    for model, p in probabilities.items():
        by_group, by_player = _group_means(losses[model], data)
        diff, _ = _group_means(losses["tree"] - losses[model], data)
        rows[model] = {
            "loss": t_interval(by_group).as_dict(),
            "gain_vs_tree": t_interval(diff).as_dict(),
            "brier": brier(data.y, p),
            "ece": expected_calibration_error(data.y, p),
            "by_player": {players[i]: value for i, value in by_player.items()},
            "by_street": {
                street: {
                    "decisions": int(mask.sum()),
                    "loss": float(losses[model][mask].mean()) if mask.any() else None,
                }
                for i, street in enumerate(STREETS)
                if (mask := data.street == i).any()
            },
        }
    if "mlp_half" in losses:
        gain, _ = _group_means(losses["mlp_half"] - losses["mlp"], data)
        rows["mlp"]["gain_vs_half"] = t_interval(gain).as_dict()
    if "gru" in losses and "shuffled_gru" in losses:
        order, _ = _group_means(losses["shuffled_gru"] - losses["gru"], data)
        rows["gru"]["gain_vs_shuffled"] = t_interval(order).as_dict()
    return {"decisions": len(data.y), "players": len(np.unique(data.player)), "models": rows}


def benchmark(pools, human, seed, quick):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(3)
    histories = (0, 10, 30, 100) if quick else HISTORY
    epochs = 4 if quick else 12
    train = {k: examples(pools[k], histories, seed) for k in ("train", "train_half", "train6")}
    cal = {k: examples(pools[k], histories, seed) for k in ("calibration", "calibration6")}
    test_pools = {name: pools[name] for name in ("archetypes", "off_family")}
    if human is not None:
        test_pools["pluribus"] = human
    evaluate = {
        (name, n): examples(pool, histories, seed, n, limit=100 if name != "pluribus" else None)
        for name, pool in test_pools.items()
        for n in histories
    }
    all_probs = defaultdict(dict)
    temperatures = {}
    model_seconds = {}
    with threadpool_limits(limits=3):
        for size, t, c in ((2, "train", "calibration"), (6, "train6", "calibration6")):
            target = {k: d for k, d in evaluate.items() if (k[0] == "pluribus") == (size == 6)}
            if not target:
                continue
            for model in (*MODELS, *(("mlp_half",) if size == 2 else ())):
                print(f"Fitting {size}-player {model}", flush=True)
                sample = train["train_half"] if model == "mlp_half" else train[t]
                scores, temp, seconds = fit_and_predict(sample, cal[c], target, model, seed, epochs)
                temperatures[f"{size}_{model}"] = temp
                model_seconds[f"{size}_{model}"] = seconds
                for key, p in scores.items():
                    all_probs[key][model] = p
    return (
        {
            name: {
                str(n): summarize(evaluate[name, n], all_probs[name, n], pool.players)
                for n in histories
            }
            for name, pool in test_pools.items()
        },
        temperatures,
        model_seconds,
    )


def registered_outcomes(scores: dict) -> tuple[dict[str, bool], bool]:
    cohorts = ("archetypes", "off_family")
    at_100 = [scores[cohort]["100"]["models"] for cohort in cohorts]
    gains = [rows["mlp"]["gain_vs_tree"] for rows in at_100]
    history_gains = [
        scores[cohort]["0"]["models"]["mlp"]["loss"]["estimate"]
        - scores[cohort]["300"]["models"]["mlp"]["loss"]["estimate"]
        for cohort in cohorts
    ]
    predictions = {
        "P1": all(gain["estimate"] > 0 for gain in gains),
        "P2": all(gain > 0.04 for gain in history_gains),
        "P3": all(abs(row["gru"]["gain_vs_shuffled"]["estimate"]) < 0.01 for row in at_100),
        "P4": at_100[0]["mlp"]["gain_vs_half"]["estimate"] > 0.005,
        "P5": scores["pluribus"]["100"]["models"]["mlp"]["gain_vs_tree"]["estimate"] < 0.02,
    }
    return predictions, all(gain["lower"] > 0 for gain in gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3, 4))
    parser.add_argument("--quick", action="store_true", help="reduced synthetic development only")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.quick and args.seed not in (98, 99):
        parser.error("quick mode is for development seeds 98 and 99")
    if args.quick and args.out.resolve() == OUT.resolve():
        parser.error("set a separate --out for a development run")
    if not args.quick and args.seed != 2026:
        parser.error("the registered run uses seed 2026")
    if not args.quick and (args.out / "action_learning.json").exists():
        parser.error("the registered result already exists at this destination")

    started = time.perf_counter()
    meta = run_metadata(
        args.seed,
        {
            "quick": args.quick,
            "workers": args.workers,
            "device": "cpu",
            "stack_bb": 100,
            "history": (0, 10, 30, 100) if args.quick else HISTORY,
            "epochs": 4 if args.quick else 12,
            "equity_samples": 80,
            "prefix_length": PREFIX_LENGTH,
        },
    )
    if not args.quick and meta["git"]["dirty"] is not False:
        parser.error("the registered run requires a clean Git checkout")
    pools = generate(args.seed, args.workers, args.quick)
    simulated = time.perf_counter()
    human, source = (None, None) if args.quick else load_humans(args.workers)
    imported = time.perf_counter()
    scores, temperatures, model_seconds = benchmark(pools, human, args.seed, args.quick)
    fit_done = time.perf_counter()
    result = {
        "meta": meta,
        "pluribus": source,
        "data": {
            key: {"hands": p.hands, "players": len(p.players), "decisions": len(p.rows)}
            for key, p in pools.items()
        },
        "scores": scores,
        "temperatures": temperatures,
        "model_seconds": model_seconds,
        "seconds": {
            "simulation": simulated - started,
            "public_import": imported - simulated,
            "fit_calibrate_and_score": fit_done - imported,
        },
    }
    if not args.quick:
        result["predictions"], result["advance_mlp"] = registered_outcomes(scores)
    path = save_json(result, args.out / "action_learning.json")
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
