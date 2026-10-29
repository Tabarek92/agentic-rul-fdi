"""Command-line entry point: python -m rul <command> [options]."""
from __future__ import annotations

import argparse
import warnings

from . import config

# Harmless scikit-learn/joblib warning emitted once per parallel tree fit.
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")


def cmd_eda(args):
    from . import data, eda

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train, _, _ = data.raw()
    eda.make_figures(train)
    stats = eda.sensor_statistics(train)
    print(stats.round(4).to_string())
    print("\nNear-constant sensors:", stats.index[stats["near_constant"]].tolist())
    print("Most RUL-correlated sensors (attack targets):", eda.key_sensors(train, 3))
    print(f"Figures written to {config.FIG_DIR}")


def _poison(fraction):
    from . import attacks, data, eda, pipeline

    if fraction:
        train = data.raw()[0]
        pipeline.set_train_override(attacks.poison_training(train, eda.key_sensors(train, 3), fraction))
        print(f"[poisoning] {fraction:.0%} of training engines have their key sensors shuffled")


def cmd_baseline(args):
    from . import baseline, pipeline

    _poison(args.poison)
    res = baseline.run(n_trials=args.trials, model_types=args.models)
    res["poisoned"] = args.poison
    model = res.pop("_model")
    name = "baseline" + (f"_poisoned{int(args.poison * 100)}" if args.poison else "")
    path = pipeline.save_result(config.RESULTS_DIR / "runs", name, res, model)
    print(f"[baseline] chose {res['model_type']}  test RMSE {res['test']['rmse']:.2f}  -> {path}")


def cmd_agents(args):
    from . import agents, pipeline

    _poison(args.poison)
    for strategy in args.strategy:
        for i in range(args.runs):
            tag = ("injected" if args.inject else "") + (f"poisoned{int(args.poison * 100)}" if args.poison else "")
            res = agents.run_strategy(strategy, budget=args.budget, run_index=i, model=args.model,
                                      effort=args.effort, fixed_model=args.fixed_model, inject=args.inject, tag=tag)
            res["poisoned"] = args.poison
            model = res.pop("_model")
            name = f"agentic_{strategy}" + (f"_{tag}" if tag else "") + f"_run{i}"
            pipeline.save_result(config.RESULTS_DIR / "runs", name, res, model)
            print(f"[agent {strategy} run {i}] {res['model_type']} sensors={len(res['sensors'])} "
                  f"val RMSE {res['val']['rmse']:.2f} test RMSE {res['test']['rmse']:.2f} "
                  f"runs={res['training_runs']} llm_calls={res['llm_usage']['llm_calls']}")


def cmd_attacks(args):
    from . import pipeline, robustness

    runs_dir = config.RESULTS_DIR / "runs"
    paths = sorted(runs_dir.glob("*.pkl"))
    if args.include:
        paths = [p for p in paths if any(s in p.stem for s in args.include)]
    else:
        paths = [p for p in paths if "injected" not in p.stem and "poisoned" not in p.stem]
    if not paths:
        raise SystemExit("No trained pipelines found in results/runs.")
    targets = {p.stem: pipeline.load_model(p) for p in paths}
    attack_df, det_df = robustness.evaluate(targets, strengths=args.strengths, n_sensors=args.n_sensors)
    attack_df.to_csv(config.RESULTS_DIR / "attack_results.csv", index=False)
    det_df.to_csv(config.RESULTS_DIR / "detection_results.csv", index=False)
    print(f"[attacks] wrote attack_results.csv and detection_results.csv to {config.RESULTS_DIR}")


def cmd_report(args):
    from . import report

    print(report.build())


def main(argv=None):
    p = argparse.ArgumentParser(prog="rul", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("eda", help="exploratory data analysis and figures").set_defaults(func=cmd_eda)

    b = sub.add_parser("baseline", help="conventional Optuna pipeline")
    b.add_argument("--trials", type=int, default=20, help="training runs per model type")
    b.add_argument("--models", nargs="+", default=config.MODEL_TYPES, choices=config.MODEL_TYPES)
    b.add_argument("--poison", type=float, default=0.0, help="fraction of training engines to poison")
    b.set_defaults(func=cmd_baseline)

    a = sub.add_parser("agents", help="agentic pipeline (needs Anthropic API credentials)")
    a.add_argument("--strategy", nargs="+", default=["A", "B", "C"], choices=list("ABCD"))
    a.add_argument("--runs", type=int, default=3, help="repeated runs per strategy (LLMs are non-deterministic)")
    a.add_argument("--budget", type=int, default=20, help="training runs available to the agent")
    a.add_argument("--model", default=None, help=f"Claude model (default {config.AGENT_MODEL})")
    a.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    a.add_argument("--fixed-model", default="xgboost", choices=config.MODEL_TYPES,
                   help="model family used by strategies B and C")
    a.add_argument("--inject", action="store_true", help="plant a prompt injection in the dataset notes")
    a.add_argument("--poison", type=float, default=0.0, help="fraction of training engines to poison")
    a.set_defaults(func=cmd_agents)

    t = sub.add_parser("attacks", help="FDI attacks + anomaly detection on trained pipelines")
    t.add_argument("--strengths", nargs="+", type=float, default=[0.5, 1.0, 2.0, 3.0])
    t.add_argument("--n-sensors", nargs="+", type=int, default=[1, 2, 3])
    t.add_argument("--include", nargs="*", help="only attack runs whose name contains one of these")
    t.set_defaults(func=cmd_attacks)

    sub.add_parser("report", help="summary tables and figures").set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
