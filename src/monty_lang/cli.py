"""CLI entrypoint for running Monty language experiments locally or on GCP."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from monty_lang.envs.curriculum_500 import build_scaled_monty_brain
from monty_lang.envs.wordnet_10k import build_real_10k_monty_brain
from monty_lang.eval.analogy import run_analogy_transfer_benchmark
from monty_lang.eval.benchmarks import (
    run_active_disambiguation_benchmark,
    run_context_wipe_benchmark,
    run_contradiction_benchmark,
)
from monty_lang.eval.brain_forking import run_brain_fork_study
from monty_lang.eval.hierarchy_eval import run_hierarchy_benchmark
from monty_lang.eval.multihop_eval import run_multihop_benchmark
from monty_lang.eval.scale_50k import run_scale_50k_benchmark
from monty_lang.eval.scale_stress import (
    run_continual_retention_test,
    run_role_reversal_shootout,
    run_scale_shootout,
)
from monty_lang.eval.sweep import run_parallel_sweep
from monty_lang.learning.sleep import run_sleep_experiment
from monty_lang.llm_bridge.client import LLMBridge
from monty_lang.llm_bridge.config import (
    DEFAULT_CHAT_MODEL,
    BackendName,
    LLMBridgeConfig,
)
from monty_lang.llm_bridge.local_encoder import (
    LocalEncoderUnavailableError,
    benchmark_encoder,
)
from monty_lang.pipelines.audio_htm_monty import run_audio_benchmark
from monty_lang.pipelines.brain_migration import migrate_checkpoint
from monty_lang.pipelines.broca_wernicke import (
    BrocaWernickeSystem,
    run_broca_wernicke_benchmark,
)
from monty_lang.pipelines.bulk_ingest import (
    IngestReport,
    ingest_corpus,
    ingest_items,
    synthetic_items,
)
from monty_lang.pipelines.curiosity_explorer import CuriosityExplorer
from monty_lang.pipelines.encoder_fit import fit_encoder
from monty_lang.pipelines.htm_monty import run_htm_monty_hybrid_benchmark
from monty_lang.pipelines.interactive_tutor import InteractiveTutorLoop
from monty_lang.pipelines.motor_math_agent import run_motor_solve_experiment
from monty_lang.storage import (
    CorticalStore,
    EncoderMetadata,
    IncompatibleVectorSpaceError,
    StorageError,
)
from monty_lang.web.server import (
    IncompatibleBrainError,
    PlaygroundSession,
    start_playground_server,
)

app = typer.Typer(help="Run TBP Monty + LLM + HTM language-learning experiments.")
console = Console()

BackendType = BackendName


def _open_bridge(cfg: LLMBridgeConfig) -> LLMBridge:
    """Create the bridge, exiting with a readable message if the local encoder can't load."""
    try:
        return LLMBridge(cfg)
    except LocalEncoderUnavailableError as exc:
        console.print(f"[red]Local encoder unavailable:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc


def _make_bridge(
    backend: BackendType,
    project: str,
    location: str,
    chat_model: str,
    embedding_model: str,
    base_url: str,
) -> LLMBridge:
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        base_url=base_url,
    )
    return _open_bridge(cfg)


@app.command("check-bridge")
def check_bridge(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID (vertex backend).")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
) -> None:
    """Quick connectivity test for the configured LLM + embedding bridge."""
    bridge = _make_bridge(backend, project, location, chat_model, embedding_model, base_url)
    encoder = bridge.local_encoder
    if encoder is not None:
        vecs = bridge.embed(["ceramic mug", "brass foghorn"])
        bench = benchmark_encoder(encoder, dim=bridge.config.embedding_dim)
        console.print(f"[green]Local encoder OK:[/green] {encoder.name} (embedding-only, chat skipped)")
        console.print(
            f"[green]Embed OK:[/green] shape={vecs.shape}, cosine={float(vecs[0] @ vecs[1]):.3f}"
        )
        console.print(
            f"[green]Latency:[/green] first-seen text "
            f"{bridge.stats.total_embed_seconds * 1000.0 / bridge.stats.embedded_texts:.3f} ms, "
            f"warm median {bench['median_ms']:.3f} ms, p95 {bench['p95_ms']:.3f} ms per query"
        )
        console.print(f"[green]Cloud calls:[/green] {bridge.stats.remote_calls}")
        return
    reply = bridge.generate_text("Reply with exactly 3 words: Monty bridge online.")
    vecs = bridge.embed(["ceramic mug", "brass foghorn"])
    console.print(f"[green]Chat OK:[/green] {reply}")
    console.print(f"[green]Embed OK:[/green] shape={vecs.shape}, cosine={float(vecs[0] @ vecs[1]):.3f}")


@app.command("run-all")
def run_all(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "mock",
    project: Annotated[str, typer.Option(help="GCP project ID (vertex backend).")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    llm_paraphrase: Annotated[
        bool,
        typer.Option(help="Use LLM to dynamically paraphrase clues (when backend != mock)."),
    ] = True,
    num_lms: Annotated[
        int,
        typer.Option(help="Number of parallel EvidenceGraphLMs with lateral voting."),
    ] = 2,
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for JSON reports & checkpoints."),
    ] = Path("runs/latest"),
) -> None:
    """Run all six Monty + HTM + LLM language benchmarks and save JSON metrics + LTM checkpoints."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bridge = _make_bridge(backend, project, location, chat_model, embedding_model, base_url)

    console.rule(f"[bold cyan]monty-lang Full Suite (backend={backend}, model={chat_model}, LMs={num_lms})")

    # 1) Context-Wipe Novel Concept Acquisition (Experiment B)
    cw = run_context_wipe_benchmark(
        bridge,
        checkpoint_dir=output_dir / "checkpoints",
        use_llm_paraphrasing=llm_paraphrase,
        num_lms=num_lms,
    )
    t1 = Table(title="1. Context-Wipe Novel Concept Recognition (Experiment B)")
    t1.add_column("Concept")
    t1.add_column("Predicted")
    t1.add_column("Correct")
    t1.add_column("Top Evidence", justify="right")
    t1.add_column("Margin", justify="right")
    for tr in cw.trials:
        t1.add_row(
            tr.concept,
            str(tr.predicted),
            "[green]YES[/green]" if tr.correct else "[red]NO[/red]",
            f"{tr.top_evidence:.2f}",
            f"{tr.margin:.2f}",
        )
    console.print(t1)
    console.print(f"Accuracy: [bold]{cw.accuracy*100:.1f}%[/bold] | Mean Margin: {cw.mean_margin:.2f}\n")

    # 2) Cross-Domain Structural Analogy Transfer (Experiment B2)
    an = run_analogy_transfer_benchmark(bridge)
    t_an = Table(title="2. Cross-Domain Structural Analogy (Content-Only vs. Dual-Stream)")
    t_an.add_column("Schema")
    t_an.add_column("Domain Transfer")
    t_an.add_column("Content-Only")
    t_an.add_column("Dual-Stream (Content+Struct)")
    t_an.add_column("Dual Margin", justify="right")
    for row in an.per_schema:
        c_lbl = f"[green]{row['content_only_pred']}[/green]" if row["content_only_ok"] else f"[red]{row['content_only_pred']}[/red]"
        d_lbl = f"[green]{row['dual_stream_pred']}[/green]" if row["dual_stream_ok"] else f"[red]{row['dual_stream_pred']}[/red]"
        t_an.add_row(row["schema"], row["transfer"], c_lbl, d_lbl, f"{row['dual_stream_margin']:.2f}")
    console.print(t_an)
    console.print(
        f"Content-Only Acc: [bold]{an.content_only_accuracy*100:.1f}%[/bold] vs "
        f"Dual-Stream Acc: [bold]{an.dual_stream_accuracy*100:.1f}%[/bold] "
        f"(margin +{an.dual_stream_margin:.2f})\n"
    )

    # 3) Active Socratic Disambiguation (Experiment C)
    ad = run_active_disambiguation_benchmark(
        bridge,
        use_llm_responses=llm_paraphrase,
        num_lms=num_lms,
    )
    t2 = Table(title="3. Calibrated Active Disambiguation vs. Random Questions (Experiment C)")
    t2.add_column("Scenario")
    t2.add_column("Active Pred")
    t2.add_column("Active Turns", justify="right")
    t2.add_column("Random Pred")
    t2.add_column("Random Turns", justify="right")
    for row in ad.per_scenario:
        t2.add_row(
            row["scenario"],
            str(row["active_pred"]),
            str(row["active_turns"]),
            str(row["random_pred"]),
            str(row["random_turns"]),
        )
    console.print(t2)
    console.print(
        f"Active Acc: [bold]{ad.active_accuracy*100:.1f}%[/bold] ({ad.active_mean_turns:.2f} turns) vs "
        f"Random Acc: [bold]{ad.random_accuracy*100:.1f}%[/bold] ({ad.random_mean_turns:.2f} turns)\n"
    )

    # 4) Contradiction Detection
    cd = run_contradiction_benchmark(bridge, num_lms=num_lms)
    t3 = Table(title="4. Reference-Frame Contradiction Detection")
    t3.add_column("Concept")
    t3.add_column("Consistent Ev", justify="right")
    t3.add_column("Contradiction Ev", justify="right")
    t3.add_column("Gap", justify="right")
    t3.add_column("Detected")
    for d in cd.details:
        t3.add_row(
            d["concept"],
            f"{d['consistent_evidence']:.2f}",
            f"{d['contradiction_evidence']:.2f}",
            f"{d['gap']:.2f}",
            "[green]YES[/green]" if d["detected"] else "[red]NO[/red]",
        )
    console.print(t3)
    console.print(
        f"Detection Accuracy: [bold]{cd.detection_accuracy*100:.1f}%[/bold] | Mean Gap: {cd.separation_gap:.2f}\n"
    )

    # 5) Hybrid HTM Temporal Memory + Monty Anomaly Gating (Experiment D)
    hm = run_htm_monty_hybrid_benchmark(bridge, num_lms=num_lms)
    t4 = Table(title="5. Hybrid HTM Temporal Memory + Monty Anomaly Gating (Experiment D)")
    t4.add_column("Concept")
    t4.add_column("HTM-Gated Pred")
    t4.add_column("Gated Steps", justify="right")
    t4.add_column("Ungated Pred")
    t4.add_column("Ungated Steps", justify="right")
    for row in hm.per_concept:
        t4.add_row(
            row["concept"],
            str(row["gated_pred"]),
            str(row["gated_steps"]),
            str(row["ungated_pred"]),
            str(row["ungated_steps"]),
        )
    console.print(t4)
    console.print(
        f"HTM Boilerplate Anomaly: {hm.boilerplate_initial_anomaly:.2f} -> [bold]{hm.boilerplate_learned_anomaly:.2f}[/bold] | "
        f"Gated Acc: [bold]{hm.gated_accuracy*100:.1f}%[/bold] ({hm.step_reduction_pct:.1f}% fewer LM steps)\n"
    )

    # 6) Broca/Wernicke Continual World Model (Experiment E)
    bw = run_broca_wernicke_benchmark(
        bridge,
        checkpoint_dir=output_dir / "checkpoints",
        num_lms=num_lms,
    )
    console.print(
        f"[bold]6. Broca/Wernicke Continual World Model (Experiment E):[/bold]\n"
        f"   Taught & reloaded LTM concepts: {bw.taught_concepts}\n"
        f"   Blind Identify Acc: [bold]{bw.identify_accuracy*100:.1f}%[/bold] | "
        f"Consistent Accept: [bold]{bw.consistent_accept_rate*100:.1f}%[/bold] | "
        f"Contradiction Reject: [bold]{bw.contradiction_reject_rate*100:.1f}%[/bold]\n"
    )

    summary = {
        "backend": backend,
        "chat_model": chat_model,
        "embedding_model": embedding_model,
        "num_lms": num_lms,
        "bridge_stats": {
            "chat_calls": bridge.stats.chat_calls,
            "embed_calls": bridge.stats.embed_calls,
            "embedded_texts": bridge.stats.embedded_texts,
            "total_chat_seconds": round(bridge.stats.total_chat_seconds, 3),
            "total_embed_seconds": round(bridge.stats.total_embed_seconds, 3),
        },
        "context_wipe": cw.to_dict(),
        "analogy_transfer": an.to_dict(),
        "active_disambiguation": ad.to_dict(),
        "contradiction": cd.to_dict(),
        "htm_monty_hybrid": hm.to_dict(),
        "broca_wernicke": bw.to_dict(),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(f"[dim]Saved full 6-benchmark report to {report_path}[/dim]")


@app.command("sweep")
def sweep(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "mock",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    workers: Annotated[int, typer.Option(help="Parallel worker threads.")] = 4,
    output: Annotated[Path, typer.Option(help="Path to write JSON sweep table.")] = Path("runs/sweep.json"),
) -> None:
    """Run a parallel multi-LM and 3D-translation-invariance ablation sweep."""
    bridge = _make_bridge(backend, project, location, chat_model, embedding_model, base_url)
    rows = run_parallel_sweep(bridge, max_workers=workers)

    tbl = Table(title=f"Parallel Monty Architecture Sweep (backend={backend})")
    tbl.add_column("LMs", justify="right")
    tbl.add_column("3D Shift")
    tbl.add_column("Context-Wipe Acc", justify="right")
    tbl.add_column("Margin", justify="right")
    tbl.add_column("Active Acc / Turns", justify="right")
    tbl.add_column("Contradict Acc / Gap", justify="right")
    for r in rows:
        tbl.add_row(
            str(r.num_lms),
            "random" if r.random_translation else "aligned",
            f"{r.context_wipe_acc*100:.0f}%",
            f"{r.context_wipe_margin:.2f}",
            f"{r.active_acc*100:.0f}% ({r.active_turns:.2f})",
            f"{r.contradiction_acc*100:.0f}% (+{r.contradiction_gap:.2f})",
        )
    console.print(tbl)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([r.to_dict() for r in rows], indent=2), encoding="utf-8")
    console.print(f"[dim]Saved sweep to {output}[/dim]")


@app.command("chat")
def chat(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    memory_file: Annotated[
        Path | None,
        typer.Option(
            help="Brain directory (default runs/brains/chat_<backend>, created if missing). With a research "
            "--lm-backend: its .pkl checkpoint."
        ),
    ] = None,
    lm_backend: Annotated[
        Literal["cortical", "relational", "monty3d"],
        typer.Option(help="cortical = the unified brain; relational and monty3d are research baselines."),
    ] = "cortical",
) -> None:
    """Chat with a persistent Monty brain in the terminal."""
    bridge = _make_bridge(backend, project, location, chat_model, embedding_model, base_url)
    if lm_backend == "cortical":
        path = memory_file or Path(f"runs/brains/chat_{bridge.config.backend}")
        with _readable_errors():
            if not path.exists():
                CorticalStore.create(path, EncoderMetadata.from_bridge_config(bridge.config)).close()
            _chat_with_store(bridge.config, path)
        return
    system = BrocaWernickeSystem(bridge, lm_backend=lm_backend)
    if memory_file is None:
        suffix = f"_{bridge.config.backend}" if bridge.config.is_local else ""
        memory_file = Path(f"runs/chat_world_model{suffix}.pkl")
    if memory_file.exists():
        system.load(memory_file)
        console.print(
            f"[green]Loaded Monty LTM ({lm_backend}, {len(system.known_concepts)} concepts):[/green] "
            f"{system.known_concepts}"
        )
    else:
        console.print(f"[cyan]Started fresh Monty LTM ({lm_backend}). Try teaching a concept, e.g.:[/cyan]")
        console.print("  Teach krell: A floating quartz prism that turns winter moonlight into warm cabin heat.")

    console.print("[dim]Type 'quit' or 'exit' to save Monty's LTM and exit.[/dim]\n")
    while True:
        try:
            user_text = console.input("[bold yellow]You>[/bold yellow] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text or user_text.lower() in {"quit", "exit"}:
            break
        outcome = system.handle_turn(user_text)
        console.print(f"[bold green]Monty>[/bold green] {outcome.reply}")
        console.print(
            f"[dim]  intent={outcome.intent} pred={outcome.predicted_concept} "
            f"ev={outcome.top_evidence:.2f} margin={outcome.margin:.2f} "
            f"contradiction={outcome.contradiction_detected}[/dim]"
        )
        if outcome.intent == "teach":
            system.save(memory_file)

    system.save(memory_file)
    console.print(f"\n[green]Saved Monty LTM to {memory_file}[/green]")


def _chat_with_store(cfg: LLMBridgeConfig, path: Path) -> None:
    """Everything taught is saved immediately."""
    try:
        session = PlaygroundSession(cfg, initial_brain=path)
    except (IncompatibleBrainError, StorageError) as exc:
        console.print(f"[red]Cannot open brain:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    try:
        console.print(
            f"[green]Opened {path} ({len(session.brain.known_concepts):,} concepts).[/green] "
            "[dim]Type 'quit' or 'exit' to leave.[/dim]"
        )
        while True:
            try:
                text = console.input("[bold yellow]You>[/bold yellow] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text or text.lower() in {"quit", "exit"}:
                break
            turn = session.chat_turn(text)["turn"]
            console.print(f"[bold green]Monty>[/bold green] {escape(turn['reply'])}")
            console.print(f"[dim]  {escape(turn['organ'])}: {escape(turn['confidence_note'])}[/dim]")
    finally:
        session.close()


@app.command("stress-test")
def stress_test(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory to write stress-test JSON results."),
    ] = Path("runs/stress_test"),
) -> None:
    """Run the 64-concept scale shootout, role-reversal minimal pairs, and continual retention test."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bridge = _make_bridge(backend, project, location, chat_model, embedding_model, base_url)
    console.rule(
        f"[bold magenta]Stress Test: Stock 3D Monty vs. N-D RelationalGraphLM (backend={backend}, emb={embedding_model})"
    )

    # 1) 8 -> 16 -> 32 -> 64 Confusable-Concept Scale Shootout
    scale_rows = run_scale_shootout(bridge, scale_points=[8, 16, 32, 64])
    t_scale = Table(title="1. Scale Shootout: Stock 3D Monty vs. N-D RelationalGraphLM (8 -> 64 Confusable Concepts)")
    t_scale.add_column("N", justify="right")
    t_scale.add_column("3D Monty Acc", justify="right")
    t_scale.add_column("3D Margin", justify="right")
    t_scale.add_column("3D ms/eval", justify="right")
    t_scale.add_column("N-D Rel Acc", justify="right")
    t_scale.add_column("N-D Margin", justify="right")
    t_scale.add_column("N-D ms/eval", justify="right")
    t_scale.add_column("N-D Active (Acc / Turns)", justify="right")
    for r in scale_rows:
        t_scale.add_row(
            str(r.num_concepts),
            f"{r.monty3d_acc*100:.1f}%",
            f"{r.monty3d_margin:.2f}",
            f"{r.monty3d_ms_per_eval:.1f}",
            f"[bold green]{r.relational_acc*100:.1f}%[/bold green]",
            f"{r.relational_margin:.2f}",
            f"{r.relational_ms_per_eval:.2f}",
            f"{r.relational_active_acc*100:.1f}% ({r.relational_active_turns:.2f})",
        )
    console.print(t_scale)

    # 2) Compositional Role-Reversal Minimal Pairs
    rr = run_role_reversal_shootout(bridge)
    t_rr = Table(title="2. Compositional Role-Reversal ('wolf chased rabbit' vs 'rabbit chased wolf')")
    t_rr.add_column("System")
    t_rr.add_column("Top-1 Acc", justify="right")
    t_rr.add_column("Swapped-Twin Flip Rate", justify="right")
    t_rr.add_column("Mean Margin Over Swapped Twin", justify="right")
    t_rr.add_row(
        "Flat Sentence-RAG (Baseline)",
        f"{rr.flat_rag_acc*100:.1f}%",
        f"{rr.flat_rag_twin_flip_rate*100:.1f}%",
        f"{rr.flat_rag_twin_margin:+.4f}",
    )
    t_rr.add_row(
        "Stock 3D tbp.monty EvidenceGraphLM",
        f"{rr.monty3d_acc*100:.1f}%",
        f"{rr.monty3d_twin_flip_rate*100:.1f}%",
        f"{rr.monty3d_twin_margin:+.4f}",
    )
    t_rr.add_row(
        "[bold]N-D RelationalGraphLM (VSA + Edges)[/bold]",
        f"[bold green]{rr.relational_acc*100:.1f}%[/bold green]",
        f"[bold]{rr.relational_twin_flip_rate*100:.1f}%[/bold]",
        f"[bold]{rr.relational_twin_margin:+.4f}[/bold]",
    )
    console.print(t_rr)

    # 3) Continual Learning Retention Curve (zero replay)
    ret_rows = run_continual_retention_test(bridge, batch_size=16)
    t_ret = Table(title="3. Continual Online Learning Retention (Zero Replay: 16 -> 64 Concepts)")
    t_ret.add_column("Total Concepts in LTM", justify="right")
    t_ret.add_column("Batch-1 Retention Acc", justify="right")
    t_ret.add_column("Batch-1 Margin", justify="right")
    t_ret.add_column("All-Seen Acc", justify="right")
    for pt in ret_rows:
        t_ret.add_row(
            str(pt.total_concepts),
            f"{pt.batch1_retention_acc*100:.1f}%",
            f"{pt.batch1_margin:.2f}",
            f"{pt.all_seen_acc*100:.1f}%",
        )
    console.print(t_ret)

    payload = {
        "backend": backend,
        "embedding_model": embedding_model,
        "bridge_stats": {
            "embed_calls": bridge.stats.embed_calls,
            "embedded_texts": bridge.stats.embedded_texts,
            "total_embed_seconds": round(bridge.stats.total_embed_seconds, 3),
        },
        "scale_shootout": [r.to_dict() for r in scale_rows],
        "role_reversal": rr.to_dict(),
        "continual_retention": [p.to_dict() for p in ret_rows],
    }
    out_file = output_dir / "stress_report.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print(f"[dim]Saved stress-test report to {out_file}[/dim]")


@app.command("hierarchy-eval")
def hierarchy_eval(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for hierarchical LTM checkpoints & JSON report."),
    ] = Path("runs/hierarchy_eval"),
) -> None:
    """Evaluate 2-level Hierarchical Monty (L1 events -> L2 causal stories + top-down prediction)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bridge = _make_bridge(backend, project, location, chat_model, embedding_model, base_url)
    console.rule(
        f"[bold cyan]2-Level Hierarchical Compositional Monty Eval (backend={backend}, emb={embedding_model})"
    )

    rep = run_hierarchy_benchmark(bridge, checkpoint_dir=output_dir / "checkpoints")
    tbl = Table(title="Multi-Hop Causal Stories: Level 1 -> Level 2 + Top-Down Outcome Prediction")
    tbl.add_column("Story")
    tbl.add_column("L1 Clauses", justify="right")
    tbl.add_column("L2 Pred")
    tbl.add_column("L2 Margin", justify="right")
    tbl.add_column("Top-Down Step-3 Pred")
    tbl.add_column("Flat Story RAG")
    for row in rep.per_story:
        l2_str = f"[green]{row['l2_pred']}[/green]" if row["l2_ok"] else f"[red]{row['l2_pred']}[/red]"
        td_str = (
            f"[green]{row['predicted_step3']}[/green]"
            if row["outcome_pred_ok"]
            else f"[red]{row['predicted_step3']} (true: {row['true_step3']})[/red]"
        )
        fr_str = (
            f"[green]{row['flat_rag_pred']}[/green]"
            if row["flat_rag_ok"]
            else f"[red]{row['flat_rag_pred']}[/red]"
        )
        tbl.add_row(
            row["story_id"],
            row["l1_clause_hits"],
            l2_str,
            f"{row['l2_margin']:.2f}",
            td_str,
            fr_str,
        )
    console.print(tbl)
    console.print(
        f"L1 Atomic Clause Acc: [bold]{rep.l1_atomic_accuracy*100:.1f}%[/bold] | "
        f"L2 Story Acc: [bold green]{rep.l2_story_accuracy*100:.1f}%[/bold green] (margin +{rep.l2_mean_margin:.2f}) | "
        f"Top-Down Step-3 Prediction Acc: [bold]{rep.top_down_outcome_prediction_accuracy*100:.1f}%[/bold]\n"
        f"Flat Story-RAG Baseline: [bold]{rep.flat_story_rag_accuracy*100:.1f}%[/bold] "
        f"(margin +{rep.flat_story_rag_margin:.4f}) | Checkpoint Verified: {rep.checkpoint_verified}"
    )

    out_file = output_dir / "hierarchy_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved report to {out_file}[/dim]")


@app.command("self-play")
def self_play(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for self-play LTM checkpoints & JSON report."),
    ] = Path("runs/self_play"),
) -> None:
    """Run closed-loop conversational touch (Monty <-> LLM + SymPy) and measure Before vs After."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold magenta]Closed-Loop Conversational Touch: Monty <-> {chat_model} + SymPy (backend={backend}, d=256)"
    )

    loop = InteractiveTutorLoop(bridge, num_lms=3)
    rep = loop.run(checkpoint_dir=output_dir / "checkpoints")

    t_curve = Table(title="Held-Out Unseen Counterfactual Evaluation: Before vs. After Conversational Touch")
    t_curve.add_column("Law")
    t_curve.add_column("Domain")
    t_curve.add_column("Before Touch")
    t_curve.add_column("Pre Margin", justify="right")
    t_curve.add_column("After Touch")
    t_curve.add_column("Post Margin", justify="right")
    t_curve.add_column("Gain", justify="right")
    for row in rep.per_law:
        pre_s = "[green]PASS[/green]" if row["pre_ok"] else "[red]WRONG[/red]"
        post_s = "[bold green]PASS[/bold green]" if row["post_ok"] else "[red]WRONG[/red]"
        t_curve.add_row(
            row["law_id"],
            row["domain"],
            pre_s,
            f"{row['pre_margin']:+.2f}",
            post_s,
            f"{row['post_margin']:+.2f}",
            f"[cyan]{row['margin_gain']:+.2f}[/cyan]",
        )
    console.print(t_curve)
    console.print(
        f"Held-Out Counterfactual Accuracy: [bold red]{rep.pre_touch_accuracy*100:.1f}%[/bold red] -> "
        f"[bold green]{rep.post_touch_accuracy*100:.1f}%[/bold green] "
        f"(mean margin {rep.pre_touch_mean_margin:+.2f} -> {rep.post_touch_mean_margin:+.2f})\n"
        f"Forward Prediction Error (Surprise): [bold]{rep.round1_mean_pred_error:.3f}[/bold] -> "
        f"[bold green]{rep.final_round_mean_pred_error:.3f}[/bold green] | "
        f"Turns: {rep.total_turns} | Tactile Walls Corrected: {rep.rejections_corrected} | "
        f"SymPy Checks: {rep.sympy_checks_run} | Checkpoint Verified: {rep.checkpoint_verified}"
    )

    out_file = output_dir / "self_play_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved self-play transcript & metrics to {out_file}[/dim]")


@app.command("fork-study")
def fork_study(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    workers: Annotated[int, typer.Option(help="Parallel worker threads for forked brains.")] = 4,
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory to persist base_brain.pkl, all forked brains, and JSON report."),
    ] = Path("runs/brain_fork_study"),
) -> None:
    """Prelearn one Base Brain, fork into Similar vs. Different cohorts, and compare on Early Knowledge."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold cyan]Brain-Forking Study: Base -> Similar vs. Different Cohorts (backend={backend}, d=256)"
    )

    rep = run_brain_fork_study(
        bridge, output_dir=output_dir, num_lms=3, max_workers=workers
    )

    tbl = Table(title="Forked Brains Compared on Identical Early-Knowledge Exam")
    tbl.add_column("Brain ID")
    tbl.add_column("Cohort")
    tbl.add_column("LTM Size", justify="right")
    tbl.add_column("Early Concept Acc", justify="right")
    tbl.add_column("Early Margin", justify="right")
    tbl.add_column("Early SymPy Law Acc", justify="right")
    tbl.add_column("Law Margin", justify="right")
    tbl.add_column("New Domain Acc", justify="right")
    for b in rep.brains:
        tbl.add_row(
            b.brain_id,
            b.cohort,
            str(b.total_concepts_in_ltm),
            f"[bold]{b.early_concept_acc*100:.1f}%[/bold]",
            f"{b.early_concept_margin:.2f}",
            f"{b.early_law_acc*100:.1f}%",
            f"{b.early_law_margin:+.2f}",
            f"{b.post_fork_domain_acc*100:.1f}%",
        )
    console.print(tbl)

    t_coh = Table(title="Cohort Averages (Retroactive Interference Check)")
    t_coh.add_column("Cohort")
    t_coh.add_column("Early Concept Acc", justify="right")
    t_coh.add_column("Early Concept Margin", justify="right")
    t_coh.add_column("Early Law Acc", justify="right")
    t_coh.add_column("Early Law Margin", justify="right")
    for cname, stats in rep.cohort_summary.items():
        t_coh.add_row(
            cname,
            f"{stats['mean_early_concept_acc']*100:.1f}%",
            f"{stats['mean_early_concept_margin']:.2f}",
            f"{stats['mean_early_law_acc']*100:.1f}%",
            f"{stats['mean_early_law_margin']:+.2f}",
        )
    console.print(t_coh)
    console.print(
        f"Federated Multi-Brain Vote (all 7 diverged forks voting together on early exam): "
        f"[bold green]{rep.federated_vote_early_acc*100:.1f}%[/bold green] "
        f"(mean margin +{rep.federated_vote_early_margin:.2f})"
    )

    out_file = output_dir / "fork_study_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved base + 8 forked .pkl brains and report to {out_file}[/dim]")


@app.command("sleep")
def sleep(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    brain_path: Annotated[
        Path | None,
        typer.Option(help="Optional daytime brain .pkl to consolidate (e.g. runs/vertex_fork_study/brain_mixed_generalist_44.pkl)."),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for morning_consolidated_brain.pkl and JSON report."),
    ] = Path("runs/sleep_study"),
) -> None:
    """Run offline NREM (sorting/downscaling) + REM (dreaming) sleep and compare Before vs. After."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold magenta]Monty Offline Sleep & Dreaming Study (backend={backend}, d=256)"
    )

    rep = run_sleep_experiment(
        bridge,
        source_brain_path=brain_path,
        output_dir=output_dir,
        num_lms=3,
    )

    tbl = Table(title="Before Sleep vs. After NREM vs. After Full NREM+REM Sleep (Strict Held-Out Exam)")
    tbl.add_column("Stage")
    tbl.add_column("Early 1-Step", justify="right")
    tbl.add_column("Early 4-Step (Margin)", justify="right")
    tbl.add_column("All-56 1-Step", justify="right")
    tbl.add_column("All-56 2-Step", justify="right")
    tbl.add_column("All-56 4-Step (Margin)", justify="right")
    tbl.add_column("SymPy Up (Margin)", justify="right")
    tbl.add_column("SymPy Inv-REM (Margin)", justify="right")
    for label, snap in [
        ("Before Sleep (Tired Daytime Brain)", rep.before_sleep),
        ("After NREM (0 LLM, Internal Sort)", rep.after_nrem),
        ("[bold green]After Full Sleep (NREM + REM)[/bold green]", rep.after_full_sleep),
    ]:
        tbl.add_row(
            label,
            f"{snap.early_1step_acc*100:.1f}%",
            f"{snap.early_4step_acc*100:.1f}% ({snap.early_4step_margin:+.2f})",
            f"{snap.all_1step_acc*100:.1f}%",
            f"{snap.all_2step_acc*100:.1f}%",
            f"{snap.all_4step_acc*100:.1f}% ({snap.all_4step_margin:+.2f})",
            f"{snap.sympy_law_acc*100:.1f}% ({snap.sympy_law_margin:+.2f})",
            f"{snap.sympy_inverse_acc*100:.1f}% ({snap.sympy_inverse_margin:+.2f})",
        )
    console.print(tbl)

    t_dream = Table(title="Emergent Cross-Domain REM Dream Links (Discovered Unsupervised in LTM)")
    t_dream.add_column("Concept A (Domain)")
    t_dream.add_column("Concept B (Domain)")
    t_dream.add_column("Causal Edge Similarity", justify="right")
    for dl in rep.sleep_stats.dream_links:
        t_dream.add_row(
            f"{dl.concept_a} ({dl.family_a})",
            f"{dl.concept_b} ({dl.family_b})",
            f"{dl.structural_similarity:+.3f}",
        )
    console.print(t_dream)
    console.print(
        f"Sleep Work: {rep.sleep_stats.nrem_roles_centered} roles downscaled | "
        f"{rep.sleep_stats.nrem_sibling_planes_built} NREM sibling planes | "
        f"{rep.sleep_stats.rem_tactile_planes_stabilized} action-conditioned REM tactile planes"
    )

    out_file = output_dir / "sleep_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved morning brain & report to {out_file}[/dim]")


@app.command("motor-solve")
def motor_solve(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name (unused at test time).")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for motor_solver_brain.pkl and JSON report."),
    ] = Path("runs/motor_solve"),
) -> None:
    """Goal-directed SymPy symbolic & mechanical problem solving ('Thinking by Acting', 0 LLM chat calls)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold green]Goal-Directed Symbolic Motor Solver: Monty + SymPy (backend={backend}, 0 LLM chat calls)"
    )

    rep = run_motor_solve_experiment(bridge, output_dir=output_dir, num_lms=3)

    tbl = Table(title="Zero-LLM Blind Evaluation on 12 Completely Unseen Math & Physics Equations")
    tbl.add_column("Policy")
    tbl.add_column("Strict 1st-Try Solve", justify="right")
    tbl.add_column("Tactile-Guided Solve", justify="right")
    tbl.add_column("1st-Try Step Acc", justify="right")
    tbl.add_column("Mean Steps", justify="right")
    tbl.add_column("Mean Walls", justify="right")
    for summary in [
        rep.random_baseline,
        rep.untrained_monty,
        rep.trained_daytime_monty,
        rep.trained_morning_monty,
    ]:
        tbl.add_row(
            summary.policy_name,
            f"{summary.strict_solve_rate*100:.1f}% ({summary.solved_count_strict}/{summary.total_problems})",
            f"{summary.tactile_solve_rate*100:.1f}% ({summary.solved_count_tactile}/{summary.total_problems})",
            f"{summary.first_try_step_acc*100:.1f}%",
            f"{summary.mean_steps:.2f}",
            f"{summary.mean_walls:.2f}",
        )
    console.print(tbl)

    t_prob = Table(title="Per-Problem Blind Traces (Morning NREM-Consolidated Monty)")
    t_prob.add_column("Problem")
    t_prob.add_column("Equation")
    t_prob.add_column("Strict", justify="center")
    t_prob.add_column("Steps / Min", justify="right")
    t_prob.add_column("Motor Action Sequence")
    t_prob.add_column("SymPy Result")
    for tr in rep.trained_morning_monty.traces:
        st_badge = "[bold green]PASS[/bold green]" if tr.solved_strict else (
            "[yellow]TACTILE[/yellow]" if tr.solved_tactile else "[red]FAIL[/red]"
        )
        t_prob.add_row(
            tr.problem_id,
            tr.description,
            st_badge,
            f"{tr.steps_taken}/{tr.min_steps}",
            " -> ".join(tr.action_sequence),
            tr.final_equation,
        )
    console.print(t_prob)

    console.print(
        f"Training Tactile Walls: Epoch 1 = [bold]{rep.epoch1_train_walls}[/bold] -> "
        f"Epoch 2 = [bold green]{rep.epoch2_train_walls}[/bold green] | "
        f"NREM: {rep.nrem_roles_centered} roles centered, {rep.nrem_sibling_planes_built} sibling planes | "
        f"LLM Chat Calls at Test: {rep.llm_chat_calls_at_test} | Checkpoint Verified: {rep.checkpoint_verified}"
    )

    out_file = output_dir / "motor_solve_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved motor solver brain & report to {out_file}[/dim]")


@app.command("build-brain")
def build_brain(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    count: Annotated[int, typer.Option(help="Target number of concepts in Monty LTM (e.g. 500 or 1000).")] = 500,
    output: Annotated[
        Path,
        typer.Option(help="Output brain directory."),
    ] = Path("runs/brains/monty_500_brain"),
    workers: Annotated[int, typer.Option(help="Parallel LLM workers for curriculum generation.")] = 6,
) -> None:
    """Build, sleep-consolidate, benchmark, and save a scaled Monty brain directory (500-1,000+ concepts)."""
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold cyan]Building Scaled Monty Brain (target={count} concepts, backend={backend}, d=256)"
    )

    rep = build_scaled_monty_brain(
        bridge,
        target_count=count,
        output_path=output,
        num_lms=3,
        max_workers=workers,
    )

    tbl = Table(title="Scaled Monty Brain Build Summary")
    tbl.add_column("Metric")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Total Concepts in LTM", f"[bold green]{rep.total_concepts}[/bold green]")
    tbl.add_row("Invented Truth-Serum Concepts", str(rep.novel_concepts))
    tbl.add_row("SymPy Tactile Physics/Math Laws", str(rep.sympy_laws))
    tbl.add_row("Distinct Domains", str(rep.domains_count))
    tbl.add_row("NREM Roles Centered / Sibling Planes", f"{rep.nrem_roles_centered} / {rep.nrem_sibling_planes}")
    tbl.add_row("Unsupervised Cross-Domain Dream Links", str(rep.dream_links_count))
    tbl.add_row("Held-Out 64-Bank 4-Step Recall (at scale)", f"[bold green]{rep.sample_eval_acc_4step*100:.1f}%[/bold green] (margin +{rep.sample_eval_margin_4step:.2f})")
    tbl.add_row("Mean BLAS Eval Latency", f"{rep.mean_eval_ms_per_concept:.2f} ms / concept")
    tbl.add_row("Total Build Time", f"{rep.build_seconds:.1f} s")
    console.print(tbl)

    if rep.top_dream_links:
        td = Table(title="Top Unsupervised Cross-Domain Dream Links")
        td.add_column("Concept A")
        td.add_column("Concept B")
        td.add_column("Edge Sim", justify="right")
        for dl in rep.top_dream_links:
            td.add_row(
                f"{dl['concept_a']} ({dl['family_a']})",
                f"{dl['concept_b']} ({dl['family_b']})",
                f"+{dl['structural_similarity']:.3f}",
            )
        console.print(td)

    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[green]Saved Monty brain to {output}[/green]")
    console.print(f"[dim]Report written to {report_path}[/dim]")


@app.command("playground")
def playground(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend for embeddings & optional Broca mode: vertex, gemini, openai_compat, mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name (only used when Broca Voice is toggled ON).")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    brain: Annotated[
        Path | None,
        typer.Option(help="Initial brain directory; auto-discovers runs/ if omitted."),
    ] = None,
    teacher_backend: Annotated[
        str,
        typer.Option(
            help="Optional decoupled Teacher LLM backend for Tab 7 Curious Explorer only: auto, vertex, gemini, openai_compat, mock, or none. Chat stays 0-LLM."
        ),
    ] = "auto",
    teacher_model: Annotated[
        str,
        typer.Option(help="Teacher LLM model for Tab 7 Curious Explorer (default: gemini-3.1-flash-lite)."),
    ] = "gemini-3.1-flash-lite",
    understanding: Annotated[
        bool,
        typer.Option(help="Auto-load the swarm-fused causal + REM schema brain on first chat."),
    ] = True,
    sympy_chat: Annotated[
        bool,
        typer.Option(help="Allow external SymPy solver inside Chat (default False: 0 SymPy inside brain)."),
    ] = False,
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="HTTP port.")] = 8765,
) -> None:
    """Launch the local Monty Glass-Box Web Playground in your browser."""
    from monty_lang.llm_bridge.config import default_gcp_project

    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    tb = teacher_backend.strip().lower()
    teacher_cfg: LLMBridgeConfig | None = None
    if tb == "auto":
        if cfg.is_local:
            gcp_proj = project or default_gcp_project()
            if gcp_proj:
                teacher_cfg = LLMBridgeConfig(
                    backend="vertex",
                    project=gcp_proj,
                    location=location,
                    chat_model=teacher_model,
                    embedding_dim=256,
                )
    elif tb not in ("none", "off", ""):
        teacher_cfg = LLMBridgeConfig(
            backend=tb,  # type: ignore[arg-type]
            project=project,
            location=location,
            chat_model=teacher_model,
            embedding_dim=256,
            base_url=base_url,
        )
    try:
        session = PlaygroundSession(
            cfg,
            teacher_cfg=teacher_cfg,
            initial_brain=brain,
            auto_load_understanding=understanding,
            enable_sympy_chat=sympy_chat,
        )
    except (LocalEncoderUnavailableError, IncompatibleBrainError, StorageError, ValueError) as exc:
        console.print(f"[red]Cannot start playground:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    server = start_playground_server(session, host=host, port=port)
    st = session.get_state()
    console.rule("[bold green]Monty Glass-Box Web Playground")
    console.print(
        f"URL: [bold cyan]http://{host}:{port}[/bold cyan]\n"
        f"Loaded Brain: [bold]{st['brain_path'] or '(fresh in-memory)'}[/bold] "
        f"({st['concepts_count']} concepts, {st['novel_count']} novel, "
        f"{st['entity_schemas_count']} L2 entity schemas, {st['num_lms']} LMs, d={st['embedding_dim']})\n"
        f"Default Mode: [bold green]RAW MONTY (0 LLM Chat Calls)[/bold green] — press Ctrl+C to stop."
    )
    if st["local_encoder"]:
        console.print(
            f"Embeddings: [bold green]100% offline local encoder[/bold green] "
            f"({st['local_encoder']['name']}, 0 cloud calls)"
        )
    if st["teacher_available"]:
        console.print(
            f"Curious Explorer Teacher (Tab 7 only): [bold cyan]{st['teacher_model']}[/bold cyan] "
            "(Chat remains strictly 0-LLM)"
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[dim]Shutting down Monty Glass-Box Playground...[/dim]")
    finally:
        server.server_close()
        session.close()


@app.command("audio-eval")
def audio_eval(
    backend: Annotated[
        BackendType,
        typer.Option(help="Text column embedding backend: vertex, gemini, openai_compat, mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name (unused).")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for audio benchmark JSON report."),
    ] = Path("runs/audio_eval"),
) -> None:
    """Run the 4-part Level 1 Cochlear Audio + Change-Gated HTM + Dual Audio/Text Monty benchmark."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold cyan]Level 1 Auditory Monty: Cochlea + Change-Gated HTM + Dual Audio/Text (backend={backend})"
    )

    rep = run_audio_benchmark(bridge)

    t1 = Table(title="1. Real-Time HTM Temporal Memory on Spoken Audio (Time-Series Anomaly)")
    t1.add_column("Metric")
    t1.add_column("Score", justify="right")
    t1.add_row("Pass 1 Anomaly (Unfamiliar Spoken Phrase)", f"{rep.htm_pass1_anomaly:.3f}")
    t1.add_row("Pass 3 Anomaly (Learned Spoken Phrase)", f"[bold green]{rep.htm_pass3_anomaly:.3f}[/bold green]")
    t1.add_row("Mid-Phrase Splice — Familiar First Half", f"[green]{rep.htm_splice_familiar_half_anomaly:.3f}[/green]")
    t1.add_row("Mid-Phrase Splice — Unexpected Second Half", f"[bold red]{rep.htm_splice_unexpected_half_anomaly:.3f}[/bold red]")
    console.print(t1)

    t2 = Table(title="2. Speaking-Speed Invariance (Audio-Only, 0 Transcription, Trained ONLY at 1.0x)")
    t2.add_column("Stepping Policy")
    t2.add_column("Normal (1.0x)", justify="right")
    t2.add_column("Slow (0.70x)", justify="right")
    t2.add_column("Fast (1.35x)", justify="right")
    t2.add_row(
        "Fixed-Clock (Naive 70 ms steps)",
        f"{rep.fixed_clock_normal_acc*100:.1f}%",
        f"[red]{rep.fixed_clock_slow_acc*100:.1f}%[/red]",
        f"[red]{rep.fixed_clock_fast_acc*100:.1f}%[/red]",
    )
    t2.add_row(
        "[bold green]Change-Gated HTM Stepping[/bold green]",
        f"[green]{rep.change_gated_normal_acc*100:.1f}%[/green]",
        f"[bold green]{rep.change_gated_slow_acc*100:.1f}%[/bold green]",
        f"[bold green]{rep.change_gated_fast_acc*100:.1f}%[/bold green]",
    )
    console.print(t2)

    t3 = Table(title="3. Multisensory Lateral Voting & 4. Extreme Unseen-Speaker Honesty Test")
    t3.add_column("Condition")
    t3.add_column("Accuracy", justify="right")
    t3.add_row("Heavy-Noise Audio Alone (-2 dB static)", f"{rep.noisy_audio_only_acc*100:.1f}%")
    t3.add_row("Ambiguous Partial Text Clue Alone", f"{rep.partial_text_only_acc*100:.1f}%")
    t3.add_row(
        "[bold green]Multisensory Audio + Text Lateral Voting[/bold green]",
        f"[bold green]{rep.multisensory_voting_acc*100:.1f}%[/bold green] (margin +{rep.multisensory_mean_margin:.2f})",
    )
    t3.add_row("Extreme Unseen Speaker (+49% pitch/formant, 1-Voice Train)", f"[yellow]{rep.single_voice_unseen_speaker_acc*100:.1f}%[/yellow]")
    t3.add_row("Extreme Unseen Speaker (+49% pitch/formant, 2-Voice Cross-Modal)", f"[bold cyan]{rep.multi_voice_unseen_speaker_acc*100:.1f}%[/bold cyan]")
    console.print(t3)

    out_file = output_dir / "audio_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved audio benchmark report to {out_file}[/dim]")


@app.command("multihop-eval")
def multihop_eval(
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for the connected brain and multi-hop eval report."),
    ] = Path("runs/multihop_eval"),
) -> None:
    """Autonomous raw-text reading, rumor contradiction quarantine, and 2/3/4-hop reasoning vs. Flat RAG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold magenta]Autonomous Raw-Text Reading & Multi-Hop Reasoning in Monty (backend={backend}, d=256)"
    )

    rep = run_multihop_benchmark(bridge, output_dir=output_dir, num_lms=3)

    t_sum = Table(title="Monty Multi-Hop Reasoning (0 LLM Chat at Test, Reloaded .pkl) vs. Flat Dense RAG (Top-2)")
    t_sum.add_column("Metric")
    t_sum.add_column("Monty Signed-Graph LTM", justify="right")
    t_sum.add_column("Flat Dense RAG (Top-2)", justify="right")
    t_sum.add_row(
        "2-Hop Unseen Causal Questions (6)",
        f"[bold green]{rep.monty_2hop_acc*100:.1f}%[/bold green]",
        f"{rep.flat_rag_2hop_acc*100:.1f}%",
    )
    t_sum.add_row(
        "3-Hop & 4-Hop Unseen Causal Questions (6)",
        f"[bold green]{rep.monty_3plus_hop_acc*100:.1f}%[/bold green]",
        f"[red]{rep.flat_rag_3plus_hop_acc*100:.1f}%[/red]",
    )
    t_sum.add_row(
        "Overall Multi-Hop Accuracy (12)",
        f"[bold green]{rep.monty_overall_acc*100:.1f}%[/bold green]",
        f"{rep.flat_rag_overall_acc*100:.1f}%",
    )
    t_sum.add_row(
        "Hidden Intermediate Bridge Recall",
        f"[cyan]{rep.monty_bridge_recall*100:.1f}%[/cyan]",
        "N/A",
    )
    t_sum.add_row(
        "Online Contradiction Rumors Quarantined",
        f"[bold green]{rep.contradictions_quarantined}/{rep.rumors_fed} ({rep.contradiction_catch_rate*100:.1f}%)[/bold green]",
        "N/A",
    )
    t_sum.add_row("LLM Chat Reasoning Calls at Test", "[bold green]0[/bold green]", "12")
    console.print(t_sum)

    t_q = Table(title="Per-Question Multi-Hop Proof Chains")
    t_q.add_column("Question")
    t_q.add_column("Hops", justify="right")
    t_q.add_column("Expected")
    t_q.add_column("Monty (0 LLM)")
    t_q.add_column("Bridge Concepts Walked")
    t_q.add_column("Flat RAG")
    for row in rep.per_question:
        m_s = (
            f"[green]{row['monty_direction']}[/green]"
            if row["monty_ok"]
            else f"[red]{row['monty_direction']}[/red]"
        )
        r_s = (
            f"[green]{row['flat_rag_direction']}[/green]"
            if row["flat_rag_ok"]
            else f"[red]{row['flat_rag_direction']}[/red]"
        )
        t_q.add_row(
            row["question_id"],
            str(row["hops"]),
            row["expected_direction"],
            m_s,
            " -> ".join(row["monty_bridges"]) or "—",
            r_s,
        )
    console.print(t_q)
    console.print(
        f"Learned Graph: {rep.nodes_learned} nodes, {rep.edges_learned} signed causal edges "
        f"from {rep.docs_read} raw docs | Checkpoint Verified: {rep.checkpoint_verified}"
    )

    out_file = output_dir / "multihop_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved connected brain & report to {out_file}[/dim]")


@app.command("scale-50k")
def scale_50k(
    backend: Annotated[
        BackendType,
        typer.Option(help="Embedding backend for the 64 real confusable needles: vertex, gemini, openai_compat, mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name (unused).")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    max_concepts: Annotated[int, typer.Option(help="Largest scale point (default 50000).")] = 50000,
    candidate_k: Annotated[int, typer.Option(help="Top-K SDR candidates shortlisted per column per step.")] = 256,
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for 50k scaling JSON report & checkpoint."),
    ] = Path("runs/scale_50k"),
) -> None:
    """Benchmark Sparse SDR Inverted-Index Monty from 500 -> 50,000 concepts on CPU."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    pts = tuple(p for p in (500, 5000, 20000, max_concepts) if p <= max_concepts)
    if max_concepts not in pts:
        pts = (*pts, max_concepts)
    console.rule(
        f"[bold cyan]Monty Sparse SDR Inverted-Index Scale Test: 500 -> {max_concepts:,} Concepts (backend={backend}, d=256)"
    )

    rep = run_scale_50k_benchmark(
        bridge,
        scale_points=pts,
        output_dir=output_dir,
        num_lms=3,
        subspace_dim=128,
        sdr_size=2048,
        sdr_k=24,
        candidate_k=candidate_k,
    )

    tbl = Table(title="500 -> 50,000 Concept Scaling Curve: Dense Exact Scan vs. Biological Sparse SDR Inverted Index")
    tbl.add_column("N Concepts", justify="right")
    tbl.add_column("Dense Acc / ms", justify="right")
    tbl.add_column("Sparse Pre Acc / ms", justify="right")
    tbl.add_column("Pruned", justify="right")
    tbl.add_column("Speedup", justify="right")
    tbl.add_column("NREM Sleep (s)", justify="right")
    tbl.add_column("Post-NREM Acc (Margin)", justify="right")
    tbl.add_column("RAM (MB)", justify="right")
    for r in rep.scale_rows:
        tbl.add_row(
            f"{r.num_concepts:,}",
            f"{r.dense_4step_acc*100:.1f}% / {r.dense_ms_per_query:.1f}ms",
            f"{r.sparse_pre_acc*100:.1f}% / {r.sparse_pre_ms_per_query:.1f}ms",
            f"{r.sparse_pruning_pct:.1f}%",
            f"[bold cyan]{r.speedup_vs_dense:.1f}x[/bold cyan]",
            f"{r.nrem_sleep_sec:.2f}s",
            f"[bold green]{r.sparse_post_acc*100:.1f}% (+{r.sparse_post_margin:.2f})[/bold green]",
            f"{r.ram_mb:.1f}",
        )
    console.print(tbl)
    console.print(
        f"Max Scale ({max_concepts:,} concepts) Persistence: "
        f"Disk = [bold]{rep.max_scale_disk_mb:.1f} MB[/bold] | "
        f"Save = {rep.max_scale_save_sec:.2f}s | Load+Index = {rep.max_scale_load_sec:.2f}s | "
        f"Post-Reload Recall = [bold green]{rep.max_scale_reloaded_acc*100:.1f}%[/bold green]"
    )

    out_file = output_dir / "scale_50k_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved scaling benchmark report to {out_file}[/dim]")


@app.command("build-10k-brain")
def build_10k_brain(
    backend: Annotated[
        BackendType,
        typer.Option(help="Embedding backend: vertex, gemini, openai_compat, mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Chat LLM model name (unused during build).")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    count: Annotated[int, typer.Option(help="Target total real concepts (default 10000).")] = 10000,
    wordnet_xml: Annotated[
        Path,
        typer.Option(help="Path to Open English WordNet XML.gz dump."),
    ] = Path("runs/corpora/english-wordnet-2024.xml.gz"),
    output: Annotated[
        Path,
        typer.Option(help="Output brain directory."),
    ] = Path("runs/brains/monty_10k_real_brain"),
    workers: Annotated[int, typer.Option(help="Parallel embedding batch workers.")] = 6,
) -> None:
    """Build a chat-ready 10,000+ real-world concept Sparse SDR Monty Brain from Open English WordNet 2024."""
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold green]Building Real-World {count:,}-Concept Sparse SDR Monty Brain (WordNet 2024 + Monty Curriculum)"
    )

    rep = build_real_10k_monty_brain(
        bridge,
        wordnet_xml_gz=wordnet_xml,
        target_total=count,
        output_path=output,
        max_workers=workers,
    )

    tbl = Table(title=f"Real-World {rep.total_concepts:,}-Concept Sparse SDR Monty Brain Summary")
    tbl.add_column("Metric")
    tbl.add_column("Value", justify="right")
    tbl.add_row("Total Real + Invented Concepts in LTM", f"[bold green]{rep.total_concepts:,}[/bold green]")
    tbl.add_row("Open English WordNet 2024 Concepts", f"{rep.wordnet_concepts:,}")
    tbl.add_row("Curated STEM & Truth-Serum Concepts", f"{rep.curriculum_concepts:,} ({rep.novel_concepts} novel)")
    tbl.add_row("SymPy Tactile Physics/Math Laws", str(rep.sympy_laws))
    tbl.add_row("Distinct Domains", str(rep.domains_count))
    tbl.add_row("Sparse SDR Index (bits / active)", f"{rep.sdr_size} / {rep.sdr_k} ({rep.pruning_pct:.1f}% pruned)")
    tbl.add_row("O(N) Sparse NREM Sleep", f"{rep.nrem_sleep_sec:.2f} s ({rep.nrem_planes_built:,} planes)")
    tbl.add_row("Held-Out 64-Bank 4-Step Recall (inside 10k)", f"[bold green]{rep.eval_64_recall_4step*100:.1f}%[/bold green] (margin +{rep.eval_64_margin:.2f})")
    tbl.add_row("Mean Query Latency (CPU)", f"{rep.mean_query_ms:.2f} ms / query")
    tbl.add_row("RAM / Disk Footprint", f"{rep.ram_mb:.1f} MB RAM / {rep.disk_mb:.1f} MB disk")
    tbl.add_row("Total Build Time", f"{rep.build_seconds:.1f} s")
    console.print(tbl)

    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[green]Saved 10k Sparse SDR Monty Brain to {output}[/green]")


@app.command("explore")
def explore(
    topic: Annotated[
        str,
        typer.Option(help="Goal topic for Monty's autonomous curiosity loop."),
    ] = "turbocharged internal combustion engine",
    max_turns: Annotated[int, typer.Option(help="Hard cap on autonomous Q&A turns (1..30).")] = 10,
    backend: Annotated[
        BackendType,
        typer.Option(help="LLM partner backend: vertex, gemini, openai_compat (vLLM), mock, local (offline encoder), or local_onnx."),
    ] = "vertex",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    chat_model: Annotated[str, typer.Option(help="Tutor LLM model name.")] = DEFAULT_CHAT_MODEL,
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[
        Path,
        typer.Option(help="Directory for the explored brain and Q&A transcript report."),
    ] = Path("runs/curiosity_explore"),
) -> None:
    """Let Monty autonomously ask an LLM questions & follow-ups to learn a topic with guardrails."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(
        f"[bold magenta]Autonomous Curious Monty Explorer: '{topic}' (max_turns={max_turns}, backend={backend})"
    )

    explorer = CuriosityExplorer(bridge, seed=42)
    ckpt = output_dir / "explored_brain"
    rep = explorer.explore(topic, max_turns=max_turns, save_path=ckpt)

    t_log = Table(title="Autonomous Monty <-> LLM Curiosity Transcript")
    t_log.add_column("#", justify="right")
    t_log.add_column("Drive")
    t_log.add_column("Concept")
    t_log.add_column("Action & Verification")
    for tr in rep.turns:
        t_log.add_row(
            str(tr.turn),
            tr.drive,
            tr.concept_id,
            tr.action_taken,
        )
    console.print(t_log)

    if rep.discovered_multihop_chains:
        t_ch = Table(title="Newly Discovered Zero-LLM Multi-Hop Causal Chains (Self-Taught!)")
        t_ch.add_column("Hops", justify="right")
        t_ch.add_column("Causal Chain")
        t_ch.add_column("Net Effect")
        for ch in rep.discovered_multihop_chains[:8]:
            t_ch.add_row(
                str(ch["hops"]),
                " -> ".join(ch["path"]),
                f"[bold]{ch['net_direction'].upper()} ({ch['net_polarity']:+d})[/bold]",
            )
        console.print(t_ch)

    console.print(
        f"Summary: [bold green]{len(rep.new_concepts_learned)} new concepts[/bold green] | "
        f"[bold cyan]{rep.verified_edges_added} verified signed edges[/bold cyan] | "
        f"Self-contradictions caught: {rep.self_contradictions_caught} | "
        f"Rabbit holes pruned: {rep.rabbit_holes_pruned} | "
        f"Micro-NREM naps: {rep.nrem_naps_taken}"
    )

    out_file = output_dir / "explore_report.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved explored brain & transcript to {out_file}[/dim]")


@app.command("understanding-proof")
def understanding_proof_cmd(
    backend: Annotated[BackendType, typer.Option(help="LLM/embedding backend (local = 100% offline encoder).")] = "mock",
    project: Annotated[str, typer.Option(help="GCP project ID (defaults to .env).")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
    output_dir: Annotated[Path, typer.Option(help="Output directory for proof JSON.")] = Path("runs/understanding_proof"),
) -> None:
    """Run the 5-part 0-LLM Understanding Proof benchmark (Flat Vector vs Level-1 vs Full Monty)."""
    from monty_lang.eval.understanding_proof import run_understanding_proof

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = LLMBridgeConfig(
        backend=backend,
        project=project,
        location=location,
        embedding_model=embedding_model,
        embedding_dim=768 if backend == "vertex" else 256,
        base_url=base_url,
    )
    bridge = _open_bridge(cfg)
    console.rule(f"[bold green]0-LLM Understanding Proof Benchmark (backend={backend})")
    rep = run_understanding_proof(bridge)

    tbl = Table(title="Flat Low-Level Memory vs. Monty Level-1 vs. Full Monty (0 LLM Chat Calls!)")
    tbl.add_column("Test")
    tbl.add_column("Flat Vector", justify="right")
    tbl.add_column("Monty L1 Only", justify="right")
    tbl.add_column("Full Monty + REM", justify="right")
    for t in rep.tests:
        tbl.add_row(
            t.title,
            f"{t.flat_vector_acc * 100:.0f}%",
            f"{t.monty_l1_acc * 100:.0f}%",
            f"[bold green]{t.full_monty_acc * 100:.0f}%[/bold green]",
        )
    tbl.add_section()
    tbl.add_row(
        "[bold]OVERALL MEAN[/bold]",
        f"[bold]{rep.overall_flat_vector_acc * 100:.1f}%[/bold]",
        f"[bold]{rep.overall_monty_l1_acc * 100:.1f}%[/bold]",
        f"[bold green]{rep.overall_full_monty_acc * 100:.1f}%[/bold green]",
    )
    console.print(tbl)
    out_file = output_dir / "understanding_proof.json"
    out_file.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    console.print(f"[dim]Saved proof report to {out_file} ({rep.elapsed_seconds}s, {rep.llm_chat_calls_at_test_time} LLM chat calls)[/dim]")
    if bridge.config.is_local:
        console.print(
            f"[green]Local encoder:[/green] {rep.embedding_model}, "
            f"{rep.embed_ms_per_text:.3f} ms/text over {rep.embedded_texts} texts, "
            f"{rep.remote_calls} cloud calls"
        )


# ---------------------------------------------------------------------------
# Large brains (100k-1M concepts)
# ---------------------------------------------------------------------------
StoreArg = Annotated[Path, typer.Argument(help="Brain directory.")]
QuantizationType = Annotated[
    Literal["int8", "float16"], typer.Option(help="Vector precision for a new store.")
]


@contextmanager
def _readable_errors() -> Iterator[None]:
    """Report expected storage problems as one line instead of a traceback."""
    try:
        yield
    except (StorageError, IncompatibleVectorSpaceError, OSError, EOFError, ValueError) as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc


def _store_bridge(
    backend: BackendType, embedding_model: str, dim: int, project: str, location: str, base_url: str
) -> LLMBridge:
    return _open_bridge(
        LLMBridgeConfig(
            backend=backend, embedding_model=embedding_model, embedding_dim=dim,
            project=project, location=location, base_url=base_url,
        )
    )


@app.command("ingest")
def ingest(
    store_dir: StoreArg,
    corpus: Annotated[
        Path | None,
        typer.Argument(
            help="Wikipedia XML dump, Wikidata JSON dump, JSONL, or TSV (.gz/.bz2/.xz accepted)."
        ),
    ] = None,
    fmt: Annotated[
        Literal["auto", "wikipedia", "wikidata", "jsonl", "tsv"],
        typer.Option("--format", help="Corpus format."),
    ] = "auto",
    synthetic: Annotated[
        int, typer.Option(help="Ingest this many generated concepts instead of a corpus.")
    ] = 0,
    limit: Annotated[int | None, typer.Option(help="Stop after this many corpus items.")] = None,
    language: Annotated[str, typer.Option(help="Label language for Wikidata.")] = "en",
    batch_size: Annotated[int, typer.Option(min=1, help="Concepts per durable commit.")] = 1000,
    workers: Annotated[
        int, typer.Option(min=1, help="Encoder processes (local backend only).")
    ] = 1,
    resume: Annotated[
        bool, typer.Option(help="Continue an interrupted ingest of the same file.")
    ] = False,
    keep_text: Annotated[
        bool, typer.Option(help="Also store descriptions verbatim, so that chat can quote them.")
    ] = False,
    quantization: QuantizationType = "int8",
    backend: Annotated[BackendType, typer.Option(help="Embedding backend; local = 0 cloud calls.")] = "local",
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    embedding_dim: Annotated[int, typer.Option(help="Dimension for a new store.")] = 256,
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
) -> None:
    """Stream a large corpus into a brain directory, creating it if needed."""
    if (corpus is None) == (synthetic <= 0):
        raise typer.BadParameter("Give either a corpus file or --synthetic N.")
    with _readable_errors():
        exists = CorticalStore.is_store(store_dir)
        if exists:
            embedding_dim = CorticalStore.read_encoder(store_dir).embedding_dim
        bridge = _store_bridge(backend, embedding_model, embedding_dim, project, location, base_url)
        encoder = EncoderMetadata.from_bridge_config(bridge.config, quantization=quantization)
        store = (
            CorticalStore.open(store_dir, encoder=encoder)
            if exists
            else CorticalStore.create(store_dir, encoder)
        )

        def progress(rep: IngestReport) -> None:
            if (rep.items_read // batch_size) % 10 == 0:
                console.print(f"[dim]{rep.items_read:,} items, {rep.concepts_written:,} concepts[/dim]")

        with store:
            if corpus is not None:
                rep = ingest_corpus(
                    store, bridge, corpus, fmt=fmt, language=language, resume=resume, limit=limit,
                    batch_size=batch_size, workers=workers, keep_text=keep_text, on_batch=progress,
                )
            else:
                rep = ingest_items(
                    store, bridge, synthetic_items(synthetic), limit=limit,
                    batch_size=batch_size, workers=workers, keep_text=keep_text, on_batch=progress,
                )
    tbl = Table(title=f"Ingested into {store_dir}")
    tbl.add_column("Metric")
    tbl.add_column("Value", justify="right")
    for label, value in (
        ("Concepts written", f"{rep.concepts_written:,}"),
        ("Redirect aliases", f"{rep.redirects:,}"),
        ("Skipped / malformed", f"{rep.skipped:,} / {rep.malformed:,}"),
        ("Causal edges added", f"{rep.edges_added:,} ({rep.edges_unresolved:,} unresolved)"),
        ("Contradictions quarantined", f"{rep.contradictions:,}"),
        ("Embed + store", f"{rep.embed_and_store_seconds:.1f} s"),
        ("Compaction", f"{rep.compact_seconds:.1f} s"),
        ("Total concepts", f"{rep.store['concepts']:,}"),
        ("Disk", f"{rep.store['disk_mb']:.1f} MB"),
        ("Cloud calls", str(rep.remote_calls)),
    ):
        tbl.add_row(label, value)
    console.print(tbl)


@app.command("fit-encoder")
def fit_encoder_cmd(
    corpus: Annotated[
        Path,
        typer.Argument(help="WordNet dict directory or zip, plain .txt, or any format `ingest` reads."),
    ],
    output: Annotated[Path, typer.Option(help="Where to save the fitted Word-SDR model.")] = Path(
        "~/.cache/monty-lang/word_sdr.npz"
    ),
) -> None:
    """Learn offline Word-SDRs from raw text alone (unsupervised co-occurrence, 0 cloud calls)."""
    t0 = time.perf_counter()
    with _readable_errors(), console.status("Counting co-occurrences..."):
        output = output.expanduser()
        encoder, digest = fit_encoder(corpus, output)
    summary = ", ".join(f"{k}={v:,}" for k, v in encoder.fit_summary.items())
    console.print(
        f"[green]Fitted {output}[/green] ({digest}) in {time.perf_counter() - t0:.1f} s: {summary}"
    )


@app.command("migrate-brain")
def migrate_brain(
    checkpoint: Annotated[Path, typer.Argument(help="Legacy .pkl brain (only open files you trust).")],
    store_dir: StoreArg,
    quantization: QuantizationType = "int8",
    backend: Annotated[
        BackendType | None,
        typer.Option(help="Encoder that built the brain, if the checkpoint does not record it."),
    ] = None,
    embedding_model: Annotated[str, typer.Option(help="Embedding model that built it.")] = "gemini-embedding-2",
    embedding_dim: Annotated[int, typer.Option(help="Embedding dimension it used.")] = 256,
) -> None:
    """Convert a legacy pickle brain into a brain directory (no re-embedding, no cloud calls)."""
    with _readable_errors():
        encoder = None
        if backend is not None:
            encoder = EncoderMetadata.from_bridge_config(
                LLMBridgeConfig(
                    backend=backend, embedding_model=embedding_model, embedding_dim=embedding_dim
                )
            )
        rep = migrate_checkpoint(checkpoint, store_dir, encoder=encoder, quantization=quantization)
    console.print(
        f"[green]Migrated {rep.concepts:,} concepts, {rep.vectors:,} vectors, {rep.edges:,} edges, "
        f"and {rep.schemas} schemas to {store_dir}[/green] "
        f"(column fidelity: mean {rep.mean_column_fidelity:.4f}, min {rep.min_column_fidelity:.4f})"
    )
    for note in rep.not_migrated:
        console.print(f"[yellow]Not migrated:[/yellow] {escape(note)}")


@app.command("brain-info")
def brain_info(
    store_dir: StoreArg,
    verify: Annotated[bool, typer.Option(help="Also check checksums and consistency.")] = False,
    compact: Annotated[bool, typer.Option(help="Merge pending writes into the base first.")] = False,
) -> None:
    """Show, and optionally verify or compact, a brain directory."""
    with _readable_errors(), CorticalStore.open(store_dir, read_only=not compact) as store:
        if compact:
            store.compact()
        if verify:
            store.verify()
        console.print_json(json.dumps({**store.stats(), **({"verified": True} if verify else {})}))


@app.command("brain-query")
def brain_query(
    store_dir: StoreArg,
    text: Annotated[str, typer.Argument(help="Description or clue to look up.")],
    top_k: Annotated[int, typer.Option(min=1, help="Number of results.")] = 5,
    mode: Annotated[
        Literal["auto", "sdr", "exact"],
        typer.Option(help="SDR index only, exact scan, or index with exact fallback."),
    ] = "auto",
    backend: Annotated[BackendType, typer.Option(help="Embedding backend.")] = "local",
    embedding_model: Annotated[str, typer.Option(help="Embedding model name.")] = "gemini-embedding-2",
    project: Annotated[str, typer.Option(help="GCP project ID.")] = "",
    location: Annotated[str, typer.Option(help="Vertex AI location.")] = "global",
    base_url: Annotated[str, typer.Option(help="OpenAI-compat/vLLM base URL.")] = "http://localhost:8000/v1",
) -> None:
    """Find the stored concepts closest to a description (read-only)."""
    with _readable_errors():
        dim = CorticalStore.read_encoder(store_dir).embedding_dim
        bridge = _store_bridge(backend, embedding_model, dim, project, location, base_url)
        encoder = EncoderMetadata.from_bridge_config(bridge.config)
        with CorticalStore.open(store_dir, encoder=encoder, read_only=True) as store:
            vec = bridge.embed([text])[0]
            t0 = time.perf_counter()
            hits = store.search(vec, top_k=top_k, mode=mode)
            elapsed = (time.perf_counter() - t0) * 1000.0
            records = {h.concept_id: store.get(h.concept_id) for h in hits}
    tbl = Table(title=f"{len(hits)} matches in {elapsed:.2f} ms")
    tbl.add_column("Concept")
    tbl.add_column("Cosine", justify="right")
    tbl.add_column("Description")
    for hit in hits:
        record = records[hit.concept_id]
        text = record.description if record else ""
        tbl.add_row(escape(hit.concept_id), f"{hit.score:.3f}", escape(text[:120]))
    console.print(tbl)


@app.command("scale-store")
def scale_store(
    concepts: Annotated[int, typer.Option(min=1000, help="Number of generated concepts.")] = 100_000,
    work_dir: Annotated[
        Path, typer.Option(help="Scratch directory for the benchmark stores (removed afterwards).")
    ] = Path("runs/scale_store"),
    output: Annotated[Path, typer.Option(help="Result JSON.")] = Path("runs/scale_store.json"),
    workers: Annotated[int, typer.Option(min=1, help="Encoder processes.")] = 4,
) -> None:
    """Benchmark a cortical store: cold start, disk, RAM, write and query latency, recall."""
    from monty_lang.storage.benchmark import run_scale_store_benchmark

    result = run_scale_store_benchmark(
        concepts, work_dir, workers=workers, log=lambda m: console.print(f"[dim]{m}...[/dim]")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    console.print_json(json.dumps(result))


@app.command("train-reader")
def train_reader(
    ud_dir: Annotated[
        Path,
        typer.Option(help="Directory containing UD_English-EWT CoNLL-U files (en_ewt-ud-train.conllu, dev, test)."),
    ] = Path("runs/corpora/ud_en_ewt"),
    output: Annotated[
        Path,
        typer.Option(help="Output .npz path for the trained 4-column CorticalGrammarModel."),
    ] = Path("runs/encoders/cortical_reader_ud_ewt.npz"),
    epochs: Annotated[int, typer.Option(min=1, max=30, help="Training epochs per cortical SDR column.")] = 8,
    max_train: Annotated[int | None, typer.Option(help="Optional cap on training sentences (for quick tests).")] = None,
    tutor_dataset: Annotated[
        Path | None,
        typer.Option(help="Optional offline Gemini tutor JSONL (only split=='train' is used; test split is held out)."),
    ] = None,
    tutor_weight: Annotated[float, typer.Option(help="Sample weight for tutor-aligned Wikipedia clauses.")] = 2.4,
) -> None:
    """Train Monty's Sparse-SDR Cortical Grammar Reader on UD_English-EWT (+ optional offline tutor)."""
    from monty_lang.learning.cortical_reader import CorticalGrammarModel, load_conllu
    from monty_lang.learning.reading_tutor import (
        align_tutor_examples_to_supervision,
        load_tutor_dataset,
    )

    train_path = ud_dir / "en_ewt-ud-train.conllu"
    dev_path = ud_dir / "en_ewt-ud-dev.conllu"
    if not train_path.exists():
        console.print(f"[red]Missing UD train split:[/red] {train_path}")
        raise typer.Exit(1)

    console.rule("[bold cyan]Training Monty Learned Cortical Grammar Reader (0 LLM, 65,536-bit SDR Columns)")
    train_sents = load_conllu(train_path, max_sentences=max_train)
    console.print(f"Loaded [bold]{len(train_sents)}[/bold] UD training sentences from {train_path}")

    tutor_aligned = None
    if tutor_dataset is not None and tutor_dataset.exists():
        t_all = load_tutor_dataset(tutor_dataset)
        t_train = [ex for ex in t_all if ex.split == "train"]
        tutor_aligned = align_tutor_examples_to_supervision(t_train)
        console.print(
            f"Loaded [bold]{len(t_train)}[/bold] tutor train paragraphs → "
            f"[bold]{len(tutor_aligned)}[/bold] span-aligned Wikipedia sentences (test split strictly excluded)"
        )

    model = CorticalGrammarModel()
    train_stats = model.train_from_conllu(
        train_sents,
        tutor_aligned=tutor_aligned,
        tutor_weight=tutor_weight,
        epochs=epochs,
    )
    console.print(
        f"Trained 5 SDR columns in [bold green]{train_stats['elapsed_seconds']:.2f}s[/bold green] "
        f"({train_stats.get('num_lemma_entries', 0)} observed lemmas, {train_stats.get('tutor_sentences', 0)} tutor sentences)"
    )

    if dev_path.exists():
        dev_sents = load_conllu(dev_path)
        dev_metrics = model.evaluate_conllu(dev_sents)
        model.metadata["dev_metrics"] = dev_metrics
        tbl = Table(title=f"Held-Out UD_English-EWT Dev ({dev_metrics['sentences']} sentences, {dev_metrics['tokens']} tokens)")
        tbl.add_column("Cortical Column")
        tbl.add_column("Precision", justify="right")
        tbl.add_column("Recall", justify="right")
        tbl.add_column("F1 / Acc", justify="right")
        tbl.add_row("Col 1: UPOS Tagging", "-", "-", f"[bold]{dev_metrics['upos_accuracy']*100:.2f}%[/bold]")
        pm = dev_metrics["predicate_micro"]
        tbl.add_row("Col 2: Clause Predicate (Micro)", f"{pm['precision']*100:.1f}%", f"{pm['recall']*100:.1f}%", f"{pm['f1']*100:.1f}%")
        pv = dev_metrics["predicate_by_voice"]["PRED_PASSIVE"]
        tbl.add_row("  └─ Passive Voice", f"{pv['precision']*100:.1f}%", f"{pv['recall']*100:.1f}%", f"{pv['f1']*100:.1f}%")
        rm = dev_metrics["role_micro"]
        tbl.add_row("Col 3: Semantic Roles (Micro)", f"{rm['precision']*100:.1f}%", f"{rm['recall']*100:.1f}%", f"{rm['f1']*100:.1f}%")
        for role_lbl in ("AGENT", "PATIENT", "OBLIQUE", "NEGATION", "CLAUSE_LINK"):
            rr = dev_metrics["role_by_label"][role_lbl]
            tbl.add_row(f"  └─ {role_lbl}", f"{rr['precision']*100:.1f}%", f"{rr['recall']*100:.1f}%", f"{rr['f1']*100:.1f}%")
        sp = dev_metrics["span_attachment"]
        tbl.add_row("Col 4: NP Span Attachment", f"{sp['precision']*100:.1f}%", f"{sp['recall']*100:.1f}%", f"{sp['f1']*100:.1f}%")
        console.print(tbl)

    saved = model.save(output)
    size_mb = saved.stat().st_size / (1024 * 1024)
    console.print(f"[green]Saved CorticalGrammarModel to {saved} ({size_mb:.2f} MB)[/green]")


@app.command("reading-proof")
def reading_proof(
    model: Annotated[
        Path,
        typer.Option(help="Path to trained CorticalGrammarModel .npz."),
    ] = Path("runs/encoders/cortical_reader_ud_ewt.npz"),
    ud_test: Annotated[
        Path | None,
        typer.Option(help="Optional held-out UD_English-EWT test split (en_ewt-ud-test.conllu)."),
    ] = Path("runs/corpora/ud_en_ewt/en_ewt-ud-test.conllu"),
    output: Annotated[
        Path,
        typer.Option(help="JSON output path for the proof report."),
    ] = Path("runs/reading_proof_report.json"),
) -> None:
    """Run the falsifiable 0-LLM Reading Comprehension Proof (Held-Out UD Test + Multi-Paragraph QA)."""
    from monty_lang.eval.reading_proof import run_reading_comprehension_proof
    from monty_lang.learning.cortical_reader import CorticalGrammarModel

    if not model.exists():
        console.print(f"[red]Trained reader model not found:[/red] {model}. Run `monty-lang train-reader` first.")
        raise typer.Exit(1)

    grammar = CorticalGrammarModel.load(model)
    report = run_reading_comprehension_proof(
        grammar,
        model_path=str(model),
        ud_test_path=ud_test if (ud_test is not None and ud_test.exists()) else None,
    )

    console.rule("[bold cyan]Falsifiable 0-LLM Reading Comprehension Proof (Stage 3 SDR EventFrames + Decaying STM)")
    if report.ud_test_metrics:
        um = report.ud_test_metrics
        t_ud = Table(title=f"Part A: Held-Out UD_English-EWT Test ({um['sentences']} unseen sentences, {um['tokens']} tokens)")
        t_ud.add_column("Cortical Column")
        t_ud.add_column("Precision", justify="right")
        t_ud.add_column("Recall", justify="right")
        t_ud.add_column("F1 / Acc", justify="right")
        t_ud.add_row("Col 1: UPOS Tagging", "-", "-", f"[bold]{um['upos_accuracy']*100:.2f}%[/bold]")
        pm = um["predicate_micro"]
        t_ud.add_row("Col 2: Clause Predicate", f"{pm['precision']*100:.1f}%", f"{pm['recall']*100:.1f}%", f"{pm['f1']*100:.1f}%")
        pv = um["predicate_by_voice"]["PRED_PASSIVE"]
        t_ud.add_row("  └─ Passive Voice", f"{pv['precision']*100:.1f}%", f"{pv['recall']*100:.1f}%", f"{pv['f1']*100:.1f}%")
        rm = um["role_micro"]
        t_ud.add_row("Col 3: Semantic Roles (Micro)", f"{rm['precision']*100:.1f}%", f"{rm['recall']*100:.1f}%", f"{rm['f1']*100:.1f}%")
        for role_lbl in ("AGENT", "PATIENT", "OBLIQUE", "NEGATION", "CLAUSE_LINK"):
            rr = um["role_by_label"][role_lbl]
            t_ud.add_row(f"  └─ {role_lbl}", f"{rr['precision']*100:.1f}%", f"{rr['recall']*100:.1f}%", f"{rr['f1']*100:.1f}%")
        sp = um["span_attachment"]
        t_ud.add_row("Col 4: NP Span Attachment", f"{sp['precision']*100:.1f}%", f"{sp['recall']*100:.1f}%", f"{sp['f1']*100:.1f}%")
        console.print(t_ud)

    sw = report.sdr_role_swap_proof
    console.print(
        f"\n[bold]Stage 3 65k-SDR Active/Passive Role-Swap Proof:[/bold] "
        f"{'[green]PASS[/green]' if sw.get('passed') else '[red]FAIL[/red]'} "
        f"(Active↔Passive overlap={sw.get('event_sdr_overlap_active_vs_passive')}, "
        f"Active↔Swapped overlap={sw.get('event_sdr_overlap_active_vs_swapped')}, "
        f"AGENT=wolf containment: active={sw.get('containment_agent_wolf_active')}, "
        f"passive={sw.get('containment_agent_wolf_passive')}, swapped={sw.get('containment_agent_wolf_swapped')})"
    )

    t_qa = Table(title="Part B: 0-LLM Multi-Paragraph Reading Comprehension (Monty Stage 3 vs Flat Vector Baseline)")
    t_qa.add_column("Probe Group")
    t_qa.add_column("Flat Vector Baseline", justify="right")
    t_qa.add_column("Monty Cortical Reader", justify="right")
    for grp, sc in report.group_scores.items():
        t_qa.add_row(
            grp,
            f"{int(sc['flat_passed'])}/{int(sc['total'])} ({sc['flat_acc']*100:.1f}%)",
            f"[bold green]{int(sc['monty_passed'])}/{int(sc['total'])} ({sc['monty_acc']*100:.1f}%)[/bold green]",
        )
    t_qa.add_row(
        "[bold]TOTAL[/bold]",
        f"[bold]{report.flat_total_passed}/{report.total_cases} ({report.flat_total_passed/max(1,report.total_cases)*100:.1f}%)[/bold]",
        f"[bold green]{report.monty_total_passed}/{report.total_cases} ({report.monty_total_passed/max(1,report.total_cases)*100:.1f}%)[/bold green]",
    )
    console.print(t_qa)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    console.print(f"[dim]Full reading proof report saved to {output}[/dim]")


@app.command("ingest-prose")
def ingest_prose(
    store_dir: Annotated[Path, typer.Argument(help="Target CorticalStore directory to enrich in-place.")],
    wikipedia: Annotated[
        Path | None,
        typer.Option(help="Path to MediaWiki XML dump (.xml.bz2/.xml.gz/.xml)."),
    ] = Path("runs/corpora/simplewiki-latest-pages-articles.xml.bz2"),
    wordnet: Annotated[
        Path | None,
        typer.Option(help="Path to Open English WordNet XML (.xml.gz)."),
    ] = Path("runs/corpora/english-wordnet-2024.xml.gz"),
    reader_model: Annotated[
        Path,
        typer.Option(help="Path to trained 4-column CorticalGrammarModel (.npz)."),
    ] = Path("runs/encoders/cortical_reader_ud_ewt.npz"),
    max_articles: Annotated[int, typer.Option(min=1, help="Maximum Wikipedia articles to parse.")] = 20_000,
    max_sentences: Annotated[int, typer.Option(min=1, max=20, help="Max prose sentences per article.")] = 5,
    workers: Annotated[int | None, typer.Option(min=1, help="Parallel CPU parser workers.")] = None,
) -> None:
    """Ingest WordNet definitions & Wikipedia prose into Stage 3 mmap EventFrameStore (0 LLM)."""
    from monty_lang.pipelines.prose_ingest import ingest_prose_into_store

    if not store_dir.exists():
        console.print(f"[red]Store directory not found:[/red] {store_dir}")
        raise typer.Exit(1)
    if not reader_model.exists():
        console.print(f"[red]Reader model not found:[/red] {reader_model}. Run `monty-lang train-reader` first.")
        raise typer.Exit(1)

    encoder = CorticalStore.read_encoder(store_dir)
    console.rule("[bold cyan]Ingesting WordNet + Wikipedia Prose -> Stage 3 EventFrameStore (0 LLM)")
    rep = ingest_prose_into_store(
        store_dir,
        encoder=encoder,
        reader_model_path=reader_model,
        wikipedia_dump=wikipedia if (wikipedia and wikipedia.exists()) else None,
        wordnet_xml=wordnet if (wordnet and wordnet.exists()) else None,
        max_articles=max_articles,
        max_sentences_per_article=max_sentences,
        workers=workers,
        log=lambda m: console.print(f"[dim]{m}[/dim]"),
    )
    console.print_json(json.dumps(rep.to_dict()))


@app.command("agency-proof")
def agency_proof(
    output: Annotated[
        Path,
        typer.Option(help="JSON output path for the Phase 1 Active-Inference Agency Proof report."),
    ] = Path("runs/agency_proof_report.json"),
) -> None:
    """Run the 3-part falsifiable Phase 1 Active-Inference Dialogue Agency Proof (0 LLM)."""
    from monty_lang.eval.agency_proof import run_agency_proof

    rep = run_agency_proof()
    console.rule("[bold cyan]Phase 1 Falsifiable Proof: Active-Inference Dialogue Policy, Drives & Online Adaptation")

    t1 = Table(title="1. Policy Ablation (60 Dialogues: EIG Active-Inference vs Fixed Greedy vs Random)")
    t1.add_column("Policy")
    t1.add_column("Accuracy", justify="right")
    t1.add_column("Trap Hallucination", justify="right")
    t1.add_column("False-Premise Hallucination", justify="right")
    for mode in ("eig", "fixed", "random"):
        m = rep.policy_ablation[mode]
        t1.add_row(
            mode.upper(),
            f"{m['accuracy']*100:.1f}%",
            f"{m['trap_hallucination_rate']*100:.1f}%",
            f"{m['false_premise_hallucination_rate']*100:.1f}%",
        )
    console.print(t1)

    da = rep.drive_autonomy
    console.print(
        f"\n[bold]2. Homeostatic Drive Autonomy Ablation:[/bold] "
        f"{'[green]PASS[/green]' if da['passed'] else '[red]FAIL[/red]'} "
        f"(Drives ON → {da['drives_on']['selected_action']} [trigger={da['drives_on']['trigger']}], "
        f"Drives Ablated → {da['drives_ablated']['selected_action']})"
    )
    oa = rep.online_adaptation
    console.print(
        f"[bold]3. Online ActionModelStore Adaptation + Mmap Reload:[/bold] "
        f"{'[green]PASS[/green]' if oa['passed'] else '[red]FAIL[/red]'} "
        f"({oa['action_before_feedback']} → {oa['action_after_reload']} in {oa['turns_to_shift']} feedback turns, "
        f"reliability {oa['answer_reliability_before']} → {oa['answer_reliability_after_reload']})"
    )
    console.print(
        f"\n[bold]OVERALL PHASE 1 AGENCY PROOF:[/bold] "
        f"{'[bold green]PASS[/bold green]' if rep.passed else '[bold red]FAIL[/bold red]'}"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")


@app.command("train-broca")
def train_broca(
    ud_dir: Annotated[
        Path,
        typer.Option(help="Directory containing UD_English-EWT CoNLL-U files."),
    ] = Path("runs/corpora/ud_en_ewt"),
    output: Annotated[
        Path,
        typer.Option(help="Output .npz path for the trained 0-LLM CorticalBrocaModel."),
    ] = Path("runs/encoders/cortical_broca_ud_ewt.npz"),
    epochs: Annotated[int, typer.Option(min=1, max=30, help="Training epochs per Broca SDR column.")] = 8,
    max_train: Annotated[int | None, typer.Option(help="Optional cap on training sentences.")] = None,
    tutor_dataset: Annotated[
        Path | None,
        typer.Option(help="Optional offline tutor JSONL (split=='train' only) to enrich encyclopedia verbs & determiners."),
    ] = None,
) -> None:
    """Train Monty's 0-LLM Learned Cortical Broca Generator on UD_English-EWT (+ optional tutor)."""
    from monty_lang.learning.cortical_broca import CorticalBrocaModel
    from monty_lang.learning.cortical_reader import load_conllu
    from monty_lang.learning.reading_tutor import load_tutor_dataset

    train_path = ud_dir / "en_ewt-ud-train.conllu"
    dev_path = ud_dir / "en_ewt-ud-dev.conllu"
    if not train_path.exists():
        console.print(f"[red]Missing UD train split:[/red] {train_path}")
        raise typer.Exit(1)

    console.rule("[bold cyan]Training Monty 0-LLM Learned Cortical Broca Generator (UD_English-EWT)")
    train_sents = load_conllu(train_path, max_sentences=max_train)
    tutor_facts = None
    if tutor_dataset is not None and tutor_dataset.exists():
        t_train = [ex for ex in load_tutor_dataset(tutor_dataset) if ex.split == "train"]
        tutor_facts = [f for ex in t_train for f in ex.facts]
        console.print(f"Loaded [bold]{len(tutor_facts)}[/bold] tutor train facts from {tutor_dataset}")
    broca = CorticalBrocaModel()
    stats = broca.train_from_conllu(train_sents, tutor_facts=tutor_facts, epochs=epochs)
    console.print(
        f"Trained 3 Broca SDR columns in [bold green]{stats['elapsed_seconds']}s[/bold green] "
        f"({stats['num_plans']} slot plans, {stats['num_morph_scripts']} morph scripts, "
        f"{stats['num_observed_lemmas']} UD lemma forms)"
    )
    if dev_path.exists():
        dev_eval = broca.evaluate_conllu(load_conllu(dev_path))
        broca.metadata["dev_metrics"] = dev_eval
        console.print(
            f"Held-out UD Dev: plan_top1=[bold]{dev_eval['plan_top1_accuracy']*100:.1f}%[/bold], "
            f"plan_top3=[bold]{dev_eval['plan_top3_accuracy']*100:.1f}%[/bold], "
            f"morph_acc=[bold]{dev_eval['morph_inflection_accuracy']*100:.2f}%[/bold], "
            f"head_token_f1=[bold]{dev_eval['clause_head_token_f1']*100:.1f}%[/bold]"
        )
    saved = broca.save(output)
    console.print(f"[green]Saved CorticalBrocaModel to {saved} ({saved.stat().st_size / (1024 * 1024):.2f} MB)[/green]")


@app.command("broca-proof")
def broca_proof(
    broca_model: Annotated[
        Path,
        typer.Option(help="Path to trained CorticalBrocaModel .npz."),
    ] = Path("runs/encoders/cortical_broca_ud_ewt.npz"),
    wernicke_model: Annotated[
        Path,
        typer.Option(help="Path to trained CorticalGrammarModel .npz."),
    ] = Path("runs/encoders/cortical_reader_ud_ewt.npz"),
    ud_test: Annotated[
        Path | None,
        typer.Option(help="Optional held-out UD_English-EWT test split."),
    ] = Path("runs/corpora/ud_en_ewt/en_ewt-ud-test.conllu"),
    output: Annotated[
        Path,
        typer.Option(help="JSON output path for the Phase 2 Broca Proof report."),
    ] = Path("runs/broca_proof_report.json"),
) -> None:
    """Run the 3-part falsifiable Phase 2 Cortical Broca + Closed Sensory–Motor SDR Proof (0 LLM)."""
    from monty_lang.eval.broca_proof import run_broca_proof
    from monty_lang.learning.cortical_broca import CorticalBrocaModel
    from monty_lang.learning.cortical_reader import CorticalGrammarModel

    if not broca_model.exists() or not wernicke_model.exists():
        console.print("[red]Missing Broca or Wernicke model .npz. Run train-reader & train-broca first.[/red]")
        raise typer.Exit(1)

    broca = CorticalBrocaModel.load(broca_model)
    wernicke = CorticalGrammarModel.load(wernicke_model)
    rep = run_broca_proof(
        broca,
        wernicke,
        broca_model_path=str(broca_model),
        wernicke_model_path=str(wernicke_model),
        ud_test_path=ud_test if (ud_test and ud_test.exists()) else None,
    )

    console.rule("[bold cyan]Phase 2 Falsifiable Proof: 0-LLM Learned Cortical Broca + Closed SDR Loop")
    if rep.ud_test_metrics:
        um = rep.ud_test_metrics
        console.print(
            f"[bold]Part A — Held-Out UD Test ({um['sentences']} sentences, {um['clauses_evaluated']} clauses):[/bold] "
            f"Slot-Plan Top-1={um['plan_top1_accuracy']*100:.1f}%, Top-3={um['plan_top3_accuracy']*100:.1f}%, "
            f"Verb Morphology={um['morph_inflection_accuracy']*100:.2f}%, Clause-Head Token F1={um['clause_head_token_f1']*100:.1f}%"
        )
    ol, cl = rep.open_loop_metrics, rep.closed_loop_metrics
    t2 = Table(title="Part B: Closed-Loop Broca ↔ Wernicke 65k-SDR Round-Trip (200 Structured EventFrames)")
    t2.add_column("Mode")
    t2.add_column("Verified Rate (>=0.85 SDR)", justify="right")
    t2.add_column("Mean 65k-SDR Containment", justify="right")
    t2.add_column("Polarity Preservation", justify="right")
    t2.add_row("Open-Loop Broca (No Repair)", f"{ol['verified_rate']*100:.1f}%", f"{ol['mean_sdr_containment']:.4f}", f"{ol['polarity_preservation']*100:.1f}%")
    t2.add_row(
        "Closed-Loop Broca ↔ Wernicke",
        f"[bold green]{cl['verified_rate']*100:.1f}%[/bold green]",
        f"[bold green]{cl['mean_sdr_containment']:.4f}[/bold green]",
        f"[bold green]{cl['polarity_preservation']*100:.1f}%[/bold green]",
    )
    console.print(t2)
    console.print(f"Motor repairs triggered: {cl['repairs_triggered']} (repair gain: {cl['repair_gain']*100:+.1f} pts)")

    fv = rep.fail_visibly_proof
    console.print(
        f"[bold]Part C — Zero-Cache Fail-Visibly Truthfulness:[/bold] "
        f"{'[green]PASS[/green]' if fv['passed'] else '[red]FAIL[/red]'} "
        f"→ generated: [italic]{escape(fv['generated_text'])}[/italic]"
    )
    console.print(
        f"\n[bold]OVERALL PHASE 2 BROCA PROOF:[/bold] "
        f"{'[bold green]PASS[/bold green]' if rep.passed else '[bold red]FAIL[/bold red]'}"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")


@app.command("collect-tutor")
def collect_tutor(
    wikipedia: Annotated[
        Path,
        typer.Option(help="Path to Simple Wikipedia XML dump (.xml.bz2)."),
    ] = Path("runs/corpora/simplewiki-latest-pages-articles.xml.bz2"),
    output: Annotated[
        Path,
        typer.Option(help="Resumable JSONL output path for tutor annotations."),
    ] = Path("runs/corpora/tutor_dataset_31fl.jsonl"),
    wernicke_model: Annotated[
        Path,
        typer.Option(help="Current 0-LLM Wernicke model used for active-uncertainty sampling."),
    ] = Path("runs/encoders/cortical_reader_ud_ewt.npz"),
    tutor_model: Annotated[
        str,
        typer.Option(help="Cheapest Gemini tutor model (default: gemini-3.1-flash-lite)."),
    ] = "gemini-3.1-flash-lite",
    max_paragraphs: Annotated[int, typer.Option(min=10, help="Budget cap on total annotated paragraphs.")] = 400,
    batch_size: Annotated[int, typer.Option(min=1, max=10, help="Paragraphs per batched API call.")] = 5,
    workers: Annotated[int, typer.Option(min=1, max=8, help="Concurrent API workers.")] = 4,
) -> None:
    """Collect a resumable active-learning Wikipedia tutor dataset via Gemini 3.1 Flash-Lite."""
    from monty_lang.learning.reading_tutor import collect_tutor_dataset

    console.rule(f"[bold cyan]Active-Learning Reading Tutor Collection ({tutor_model})")
    res = collect_tutor_dataset(
        wikipedia,
        output,
        wernicke_model_path=wernicke_model if wernicke_model.exists() else None,
        tutor_model=tutor_model,
        max_paragraphs=max_paragraphs,
        batch_size=batch_size,
        workers=workers,
        log=lambda m: console.print(m),
    )
    console.print_json(json.dumps(res))


@app.command("tutor-proof")
def tutor_proof(
    baseline_model: Annotated[
        Path,
        typer.Option(help="Path to baseline (pre-tutor UD-only) CorticalGrammarModel .npz."),
    ] = Path("runs/encoders/cortical_reader_ud_baseline.npz"),
    upgraded_model: Annotated[
        Path,
        typer.Option(help="Path to upgraded (tutor-distilled Level-2) CorticalGrammarModel .npz."),
    ] = Path("runs/encoders/cortical_reader_ud_ewt.npz"),
    tutor_dataset: Annotated[
        Path,
        typer.Option(help="Tutor JSONL dataset (only split=='test' is evaluated)."),
    ] = Path("runs/corpora/tutor_dataset_31fl.jsonl"),
    ud_test: Annotated[
        Path | None,
        typer.Option(help="Optional held-out UD_English-EWT test split."),
    ] = Path("runs/corpora/ud_en_ewt/en_ewt-ud-test.conllu"),
    output: Annotated[
        Path,
        typer.Option(help="JSON output path for the Before vs. After 0-LLM tutor proof."),
    ] = Path("runs/tutor_proof_report.json"),
) -> None:
    """Run the falsifiable Before vs. After 0-LLM Reading-Tutor Distillation Proof."""
    from monty_lang.eval.tutor_proof import run_tutor_proof
    from monty_lang.learning.cortical_reader import CorticalGrammarModel
    from monty_lang.learning.reading_tutor import load_tutor_dataset

    if not baseline_model.exists() or not upgraded_model.exists() or not tutor_dataset.exists():
        console.print("[red]Missing baseline model, upgraded model, or tutor dataset JSONL.[/red]")
        raise typer.Exit(1)

    base = CorticalGrammarModel.load(baseline_model)
    up = CorticalGrammarModel.load(upgraded_model)
    test_exs = [ex for ex in load_tutor_dataset(tutor_dataset) if ex.split == "test"]
    rep = run_tutor_proof(
        base,
        up,
        test_exs,
        baseline_model_path=str(baseline_model),
        upgraded_model_path=str(upgraded_model),
        tutor_dataset_path=str(tutor_dataset),
        ud_test_path=ud_test if (ud_test and ud_test.exists()) else None,
    )

    console.rule("[bold cyan]Falsifiable Proof: 0-LLM Reading Improvement After Gemini 3.1 Flash-Lite Tutoring")
    hb, hu, wg = rep.heldout_wiki_baseline, rep.heldout_wiki_upgraded, rep.wiki_gains
    t = Table(title=f"Part A: Strictly Held-Out Complex Wikipedia ({hu['articles']} unseen articles, {hu['gold_facts']} facts, 0 LLM)")
    t.add_column("Metric")
    t.add_column("Baseline (UD Only)", justify="right")
    t.add_column("After Tutor + L2 + Col5", justify="right")
    t.add_column("Delta", justify="right")
    for k, label in (
        ("predicate_recall", "Predicate / Attribute Recall"),
        ("lemma_exact_rate", "Exact Action Lemmatization"),
        ("subject_recall", "Subject Role Recall"),
        ("object_recall", "Object / Value Recall"),
        ("full_frame_recall", "Full Frame (P + S + O) Recall"),
    ):
        d = wg[k] * 100
        style = "bold green" if d > 0 else "yellow"
        t.add_row(label, f"{hb[k]*100:.1f}%", f"[{style}]{hu[k]*100:.1f}%[/{style}]", f"[{style}]{d:+.1f} pts[/{style}]")
    console.print(t)

    if rep.ud_test_metrics:
        um = rep.ud_test_metrics
        lm = um.get("lemmatizer", {})
        console.print(
            f"[bold]Part B — Held-Out UD Test ({um['sentences']} sents):[/bold] "
            f"UPOS={um['upos_accuracy']*100:.2f}%, Pred F1={um['predicate_micro']['f1']*100:.1f}%, "
            f"Role F1={um['role_micro']['f1']*100:.1f}%, "
            f"[bold green]Col-5 Verb Lemma Acc={lm.get('verb_lemma_accuracy', 0)*100:.2f}%[/bold green] "
            f"(All={lm.get('all_lemma_accuracy', 0)*100:.2f}%)"
        )

    console.print("\n[bold]Part C — Targeted Real-World Hard-Prose Probes (0 LLM):[/bold]")
    for p in rep.real_world_probes:
        badge = "[green]PASS[/green]" if p["passed"] else "[red]FAIL[/red]"
        console.print(f"  {badge} {p['name']}: {p['extracted']}")

    console.print(
        f"\n[bold]OVERALL TUTOR DISTILLATION PROOF:[/bold] "
        f"{'[bold green]PASS[/bold green]' if rep.passed else '[bold red]FAIL[/bold red]'}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")


@app.command("mine-schemas")
def mine_schemas_cmd(
    store_dir: Annotated[
        Path,
        typer.Argument(help="CorticalStore brain directory (e.g. runs/brains/simplewiki-prose-full)."),
    ],
    wordnet_xml: Annotated[
        Path | None,
        typer.Option(help="Optional English WordNet XML (.xml.gz) to ingest IS-A hypernyms first."),
    ] = Path("runs/corpora/english-wordnet-2024.xml.gz"),
    k_clusters: Annotated[int, typer.Option(help="Target number of unsupervised REM Entity Schemas.")] = 36,
) -> None:
    """Ingest WordNet IS-A hypernyms and mine unsupervised REM Level-2 Entity Schemas (0 LLM)."""
    from monty_lang.learning.entity_schemas import (
        ingest_wordnet_taxonomy,
        mine_entity_schemas,
    )
    from monty_lang.storage import CorticalStore

    store = CorticalStore(store_dir)
    try:
        if wordnet_xml is not None and wordnet_xml.exists():
            wn = ingest_wordnet_taxonomy(store, wordnet_xml)
            console.print(
                f"[green]WordNet IS-A:[/green] committed [bold]{wn['is_a_edges_added']:,}[/bold] hypernym synapses "
                f"(extracted {wn['hypernyms_extracted']:,} in {wn['elapsed_seconds']:.2f}s)"
            )
        idx = mine_entity_schemas(store, num_schemas=k_clusters)
        idx.save_to_store(store)
        console.print(
            f"[green]REM Entity Schemas:[/green] crystallized [bold]{len(idx.schemas)}[/bold] Level-2 schemas "
            f"covering [bold]{len(idx.concept_to_schema):,}[/bold] concepts "
            f"(mean coherence={idx.metadata.get('mean_coherence', 0.0):.3f}, {idx.metadata.get('elapsed_seconds', 0.0):.2f}s)"
        )
        t = Table(title="Top Unsupervised Level-2 Entity Schemas (0 LLM)")
        t.add_column("Schema")
        t.add_column("Members", justify="right")
        t.add_column("Expected Typed Slots")
        for sc in idx.schemas[:15]:
            t.add_row(
                sc.name,
                f"{sc.member_count:,}",
                ", ".join(f"{r} ({p:.0%})" for r, p in sc.expected_relations[:5]),
            )
        console.print(t)
    finally:
        store.close()


@app.command("schema-proof")
def schema_proof_cmd(
    store_dir: Annotated[
        Path,
        typer.Argument(help="CorticalStore brain directory with mined Level-2 Entity Schemas."),
    ],
    output: Annotated[
        Path,
        typer.Option(help="JSON output path for the falsifiable Level-2 Schema Proof report."),
    ] = Path("runs/schema_proof_report.json"),
) -> None:
    """Run the falsifiable 0-LLM Level-2 Entity Schema & Category-Mismatch Proof."""
    from monty_lang.eval.schema_proof import run_schema_proof
    from monty_lang.storage import CorticalStore

    store = CorticalStore(store_dir)
    try:
        rep = run_schema_proof(store)
    finally:
        store.close()

    console.rule("[bold cyan]Falsifiable Proof: Unsupervised REM Level-2 Entity Schemas (0 LLM)")
    console.print(
        f"Schemas: [bold]{rep.num_schemas}[/bold] | Covered: [bold]{rep.concepts_covered:,}[/bold] | "
        f"Mean Coherence: [bold]{rep.mean_coherence:.4f}[/bold]"
    )
    for p in rep.zero_shot_probes:
        badge = "[green]PASS[/green]" if p["passed"] else "[red]FAIL[/red]"
        console.print(
            f"  {badge} Zero-shot '{p['novel_concept']}' -> {p['inferred_schema']} "
            f"(missing: {p['predicted_missing_slots'][:5]})"
        )
    for c in rep.sanity_checks:
        badge = "[green]PASS[/green]" if c["passed"] else "[red]FAIL[/red]"
        res = c.get("result") or {}
        console.print(
            f"  {badge} Sanity '{c['concept']}.{c['attribute']}' -> {res.get('status')} "
            f"(schema={res.get('schema_name')})"
        )
    console.print(
        f"\n[bold]OVERALL LEVEL-2 SCHEMA PROOF:[/bold] "
        f"{'[bold green]PASS[/bold green]' if rep.passed else '[bold red]FAIL[/bold red]'}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")


@app.command("grid-proof")
def grid_proof_cmd(
    output: Annotated[
        Path,
        typer.Option(help="JSON output path for the Multi-Domain Grid-Cell Abstraction Proof."),
    ] = Path("runs/grid_abstraction_proof_report.json"),
) -> None:
    """Run the 0-LLM, 0-SymPy Multi-Domain Cortical Grid-Cell Abstraction Proof."""
    from monty_lang.eval.grid_abstraction_proof import run_grid_abstraction_proof

    rep = run_grid_abstraction_proof()
    console.rule("[bold cyan]Falsifiable Proof: Cortical Grid-Cell Reference Frames (0 LLM, 0 SymPy)")
    t = Table(title="Multi-Domain Abstraction Results (Exact Same CorticalGridFrame)")
    t.add_column("Proof Section")
    t.add_column("Result")
    t.add_column("Key Evidence")
    rows = [
        (
            "0. Zero-SymPy Invariant",
            rep.zero_sympy_in_brain,
            "cortical_grid.py has 0 sympy imports, 0 LLM calls",
        ),
        (
            "1-L1. Unseen Sums (trained <=5)",
            rep.arithmetic_l1_unseen_sums["passed"],
            (
                f"{rep.arithmetic_l1_unseen_sums['passed_count']}/{rep.arithmetic_l1_unseen_sums['total']} "
                f"(grid roll + motor loop agree; Wernicke={rep.arithmetic_l1_unseen_sums['wernicke_events_parsed']} evs)"
            ),
        ),
        (
            "1-L2. Emergent Axioms (untaught)",
            rep.arithmetic_l2_emergent_axioms["passed"],
            (
                f"comm={rep.arithmetic_l2_emergent_axioms['commutativity_passed']}, "
                f"id={rep.arithmetic_l2_emergent_axioms['identity_passed']}, "
                f"assoc={rep.arithmetic_l2_emergent_axioms['associativity_passed']}"
            ),
        ),
        (
            "1-L3. Zero-Shot Subtraction",
            rep.arithmetic_l3_zero_shot_inverse["passed"],
            (
                f"{rep.arithmetic_l3_zero_shot_inverse['passed_count']}/{rep.arithmetic_l3_zero_shot_inverse['total']} "
                "(0 subtraction training examples)"
            ),
        ),
        (
            "1-L4. Hierarchical Multiply",
            rep.arithmetic_l4_hierarchical_multiply["passed"],
            (
                f"{rep.arithmetic_l4_hierarchical_multiply['passed_count']}/{rep.arithmetic_l4_hierarchical_multiply['total']} "
                "(English-grounded + blind 'blix' calling Level-1 'add')"
            ),
        ),
        (
            "2A. Cyclic Calendar (English)",
            rep.calendar_cyclic_frame["passed"],
            (
                f"auto period={rep.calendar_cyclic_frame['auto_detected_cycle_period']}, "
                f"Fri+3={rep.calendar_cyclic_frame['friday_plus_3']}, "
                f"Mon-2={rep.calendar_cyclic_frame['monday_minus_2']}"
            ),
        ),
        (
            "2B. Musical Scale (English)",
            rep.musical_scale_frame["passed"],
            (
                f"C+4={rep.musical_scale_frame['c_plus_4_steps']}, "
                f"B-3={rep.musical_scale_frame['b_minus_3_steps']}, "
                f"dist(D->A)={rep.musical_scale_frame['interval_d_to_a']}"
            ),
        ),
        (
            "2C. 2D Spatial Navigation",
            rep.spatial_2d_navigation["passed"],
            (
                f"{rep.spatial_2d_navigation['start']} -> {rep.spatial_2d_navigation['walked_to']} "
                f"-> homing {rep.spatial_2d_navigation['homing_returned_to']}"
            ),
        ),
    ]
    for name, ok, ev in rows:
        badge = "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]"
        t.add_row(name, badge, ev)
    console.print(t)
    console.print(
        f"\n[bold]OVERALL GRID-CELL ABSTRACTION PROOF:[/bold] "
        f"{'[bold green]PASS[/bold green]' if rep.passed else '[bold red]FAIL[/bold red]'} "
        f"({rep.elapsed_seconds:.2f}s, 0 LLM calls)"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")


@app.command("mine-grid-frames")
def mine_grid_frames_cmd(
    store_dir: Annotated[
        Path,
        typer.Argument(help="CorticalStore brain directory (e.g. runs/brains/simplewiki-prose-full)."),
    ],
    min_chain_len: Annotated[int, typer.Option(help="Minimum ordered chain length to crystallize.")] = 4,
    max_frames: Annotated[int, typer.Option(help="Maximum REM Grid-Cell Frames to persist.")] = 250,
) -> None:
    """REM consolidation: auto-mine ordered & cyclic Grid-Cell Frames from typed synapses (0 LLM, 0 SymPy)."""
    from monty_lang.learning.cortical_grid import mine_grid_frames_from_store
    from monty_lang.storage import CorticalStore

    store = CorticalStore(store_dir)
    try:
        _, stats = mine_grid_frames_from_store(
            store,
            min_chain_len=min_chain_len,
            max_frames=max_frames,
        )
    finally:
        store.close()

    console.rule("[bold cyan]REM Auto-Mining of Cortical Grid-Cell Reference Frames (0 LLM, 0 SymPy)")
    console.print(
        f"Scanned [bold]{stats.relation_pairs_scanned}[/bold] directional relation pairs "
        f"([bold]{stats.candidate_edges_scanned:,}[/bold] edges) -> "
        f"discovered [bold]{stats.chains_discovered:,}[/bold] clean 1D chains/cycles -> "
        f"persisted [bold green]{stats.frames_mined}[/bold green] REM frames "
        f"(+{stats.manual_frames_preserved} manual preserved, {stats.cyclic_frames_mined} cyclic) "
        f"anchoring [bold green]{stats.concepts_anchored:,}[/bold green] concepts in {stats.elapsed_seconds:.2f}s!"
    )
    t = Table(title="Sample REM-Mined Cortical Grid-Cell Reference Frames")
    t.add_column("Frame Name")
    t.add_column("Relation")
    t.add_column("Len", justify="right")
    t.add_column("Recip%", justify="right")
    t.add_column("Head -> Tail")
    for s in stats.sample_frames:
        t.add_row(
            s["frame_name"],
            s["relation"],
            str(s["length"]),
            f"{s['reciprocated_ratio']*100:.0f}%",
            f"{' -> '.join(s['head'])} ... {' -> '.join(s['tail'])}",
        )
    console.print(t)


@app.command("abstraction-proof")
def abstraction_proof_cmd(
    store_dir: Annotated[
        Path,
        typer.Argument(help="CorticalStore brain directory (e.g. runs/brains/simplewiki-prose-full)."),
    ],
    output: Annotated[
        Path,
        typer.Option(help="JSON output path for the 3-Unlock Deeper Abstraction Proof report."),
    ] = Path("runs/abstraction_unlocks_proof_report.json"),
) -> None:
    """Run all 3 falsifiable Abstraction Unlock Proofs on a brain (0 LLM, 0 SymPy)."""
    from monty_lang.eval.abstraction_unlocks_proof import run_abstraction_unlocks_proof
    from monty_lang.storage import CorticalStore

    store = CorticalStore(store_dir)
    try:
        rep = run_abstraction_unlocks_proof(store, persist_to_store=True)
    finally:
        store.close()

    u1 = rep.unlock1_nested_frames
    u2 = rep.unlock2_recursive_hierarchy
    u3 = rep.unlock3_predictive_sleep
    console.rule("[bold cyan]Falsifiable Proof: 3 Deeper Abstraction Unlocks (0 LLM, 0 SymPy)")
    t = Table(title=f"Abstraction Unlocks on {store_dir}")
    t.add_column("Unlock")
    t.add_column("Result")
    t.add_column("Measured Evidence")
    for title, ok, ev in (
        (
            "1. Nested EventFrames (65k SDR)",
            u1["passed"],
            (
                f"{u1['propositions_bound']} bound, min_SDR={u1['min_65k_sdr_unbinding_containment']}, "
                f"2-hop='{u1['two_hop_chain_effect']}', UNLESS_blocked={u1['unless_guard_suppressed']}"
            ),
        ),
        (
            "2. Recursive Level-N & Depth-3 Grid",
            u2["passed"],
            (
                f"{u2['level2_schemas']} L2 -> {u2['level3_super_schemas']} L3 Super-Schemas; "
                f"Depth-3 power={u2['power_unseen_passed']}; coupled velocity={u2['coupled_velocity_rate']['quotient_steps']}"
            ),
        ),
        (
            "3. Predictive Sleep (Tactile Walls)",
            u3["passed"],
            (
                f"Held-out ({u3['heldout_test_facts']} unseen facts): "
                f"Top-1 {u3['before_sleep']['top1_acc']*100:.1f}% -> {u3['after_sleep']['top1_acc']*100:.1f}% "
                f"({u3['top1_gain_pts']:+.1f} pts), MRR {u3['before_sleep']['mrr']:.3f} -> {u3['after_sleep']['mrr']:.3f}"
            ),
        ),
    ):
        badge = "[bold green]PASS[/bold green]" if ok else "[bold red]FAIL[/bold red]"
        t.add_row(title, badge, ev)
    console.print(t)

    if u2.get("top_super_schemas"):
        console.print("\n[bold]Level-3 Super-Schemas Crystallized (0 LLM):[/bold]")
        for s in u2["top_super_schemas"][:8]:
            console.print(f"  - {s['name']} ({s['children']} L2 schemas, {s['members']:,} members, coh={s['coherence']})")

    if u3.get("sample_predictions"):
        console.print("\n[bold]Held-Out Unseen Entities Fixed by Predictive Sleep (Before -> After):[/bold]")
        for sp in u3["sample_predictions"][:5]:
            console.print(
                f"  - {sp['entity']}.{sp['masked_relation']}: "
                f"[red]{sp['before_sleep']}[/red] -> [green]{sp['after_sleep']}[/green] (gold={sp['gold']})"
            )

    console.print(
        f"\n[bold]OVERALL 3-UNLOCK ABSTRACTION PROOF:[/bold] "
        f"{'[bold green]PASS[/bold green]' if rep.passed else '[bold red]FAIL[/bold red]'} "
        f"({rep.elapsed_seconds:.2f}s, 0 LLM calls)"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")


@app.command("reflect")
def reflect_brain(
    store_dir: Annotated[
        Path,
        typer.Argument(help="CorticalStore brain directory to self-reflect on."),
    ],
    focus: Annotated[str, typer.Option(help="Optional concept/topic focus (blank = global LTM).")] = "",
    ask_tutor: Annotated[
        bool,
        typer.Option("--ask-tutor/--reflect-only", help="Whether to query the Tutor on top uncertain gaps."),
    ] = False,
    max_gaps: Annotated[int, typer.Option(help="Max gaps to address this cycle.")] = 2,
    max_turns: Annotated[int, typer.Option(help="Max tutor turns per gap.")] = 4,
    teacher_backend: Annotated[str, typer.Option(help="Teacher LLM backend when --ask-tutor is set.")] = "vertex",
    teacher_model: Annotated[str, typer.Option(help="Teacher LLM model when --ask-tutor is set.")] = DEFAULT_CHAT_MODEL,
) -> None:
    """Run Monty's 4-organ Self-Reflection cycle (0-LLM introspection or budgeted Tutor asking)."""
    from monty_lang.learning.cortical_brain import CorticalBrain
    from monty_lang.learning.cortical_reader import CorticalGrammarModel
    from monty_lang.learning.self_reflection import SelfReflectionEngine

    local_bridge = LLMBridge(LLMBridgeConfig(backend="local"))
    tutor_bridge = (
        LLMBridge(LLMBridgeConfig(backend=teacher_backend, chat_model=teacher_model))
        if ask_tutor
        else None
    )
    gram_path = CorticalGrammarModel.discover_default()
    grammar = CorticalGrammarModel.load(str(gram_path)) if gram_path is not None else None
    brain = CorticalBrain(local_bridge, path=store_dir)
    try:
        engine = SelfReflectionEngine(brain, grammar=grammar)
        rep = engine.run_cycle(
            focus_topic=focus,
            tutor_bridge=tutor_bridge,
            max_gaps_to_address=max_gaps,
            max_turns_per_gap=max_turns,
            allow_sleep=ask_tutor,
        )
    finally:
        brain.close()

    console.rule("[bold cyan]Monty 4-Organ Autonomous Self-Reflection Report")
    console.print(
        f"Organs: {rep.gaps_proposed_by_organ} | Self-Answered: {rep.self_answered_count} | "
        f"Tutor Asked: {rep.tutor_asked_count} ({rep.tutor_calls_used} calls) | "
        f"Canary: {rep.canary_passed}/{rep.canary_checked} ({'PASS' if rep.canary_ok else 'WARN'})"
    )
    for g in rep.top_gaps[:6]:
        console.print(
            f"  [{g['source_organ']}] {g['kind']} -> {g['subject']}{('.' + g['relation']) if g['relation'] else ''} "
            f"(prio={g['priority']}, unc={g['uncertainty']}): {g['rationale']}"
        )


@app.command("physics-proof")
def physics_proof_cmd(
    store_dir: Annotated[
        Path | None,
        typer.Argument(help="Optional CorticalStore brain directory to persist discovered continuous manifolds into."),
    ] = None,
    persist: Annotated[
        bool,
        typer.Option("--persist/--no-persist", help="Persist discovered manifolds into store_dir."),
    ] = True,
    output: Annotated[
        Path,
        typer.Option(help="JSON report output path."),
    ] = Path("runs/continuous_physics_proof.json"),
) -> None:
    """Prove blind continuous/log-scale phase-frame physics discovery via Virtual Touch (0 LLM, 0 SymPy)."""
    from monty_lang.eval.continuous_physics_proof import run_continuous_physics_proof

    store = CorticalStore(store_dir) if store_dir is not None else None
    try:
        rep = run_continuous_physics_proof(store, persist_to_store=(persist and store is not None))
    finally:
        if store is not None:
            store.close()

    console.rule("[bold cyan]Falsifiable Proof: Continuous & Log-Scale Cortical Phase Frames (0 LLM, 0 SymPy)")
    t = Table(title="Blind Virtual-Touch Discovery (7 External Systems)")
    t.add_column("System")
    t.add_column("Probes")
    t.add_column("Discovered Manifold")
    t.add_column("Fwd Err")
    t.add_column("Inv Err")
    t.add_column("Result")
    for s in rep.systems_discovered:
        badge = "[bold green]PASS[/bold green]" if s["passed"] else "[bold red]FAIL[/bold red]"
        t.add_row(
            s["name"],
            str(s["probes_used"]),
            s["discovered_law"],
            f"{s['max_heldout_forward_rel_err']:.2e}",
            f"{s['max_heldout_inverse_rel_err']:.2e}",
            badge,
        )
    console.print(t)

    bc = rep.blind_anonymized_check
    osc = rep.oscillator_rollout
    console.print(
        f"[bold]Blind Anonymized Channels:[/bold] {bc['discovered_law']} | "
        f"triple ch_3 -> {bc['triple_ch3_predicted_ratio']:.6f} (expected {bc['expected_ratio']:.6f}, "
        f"{'[green]PASS[/green]' if bc['passed'] else '[red]FAIL[/red]'})"
    )
    console.print(
        f"[bold]Cross-Domain Isomorphisms Discovered (0 Domain Labels):[/bold] {len(rep.isomorphic_pairs)} pair(s)"
    )
    for p in rep.isomorphic_pairs:
        console.print(f"  - {p['manifold_a']} ↔ {p['manifold_b']} (signature={p['signature']})")
    console.print(
        f"[bold]Continuous Oscillator Rollout ({osc['steps_simulated']} steps):[/bold] "
        f"corr={osc['trajectory_correlation']:.6f}, rmse={osc['position_rmse']:.5f} "
        f"({'[green]PASS[/green]' if osc['passed'] else '[red]FAIL[/red]'})"
    )
    console.print(
        f"\n[bold]OVERALL CONTINUOUS PHYSICS PROOF:[/bold] "
        f"{'[bold green]PASS[/bold green]' if rep.passed else '[bold red]FAIL[/bold red]'} "
        f"({rep.elapsed_seconds:.3f}s, 0 LLM, 0 SymPy)"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rep.to_dict(), indent=2) + "\n", encoding="utf-8")


@app.command("life-loop")
def life_loop_cmd(
    store_dir: Annotated[
        Path,
        typer.Argument(help="CorticalStore brain directory for autonomous Life Loop."),
    ],
    cycles: Annotated[int, typer.Option(help="Max autonomous reflection cycles.")] = 3,
    tutor_budget: Annotated[
        int,
        typer.Option(help="Max total Tutor calls (0 = pure 0-LLM self-reflection & virtual touch)."),
    ] = 0,
    focus: Annotated[str, typer.Option(help="Optional focus concept/topic.")] = "",
    teacher_backend: Annotated[str, typer.Option(help="Teacher backend when tutor_budget > 0.")] = "vertex",
    teacher_model: Annotated[str, typer.Option(help="Teacher model when tutor_budget > 0.")] = DEFAULT_CHAT_MODEL,
) -> None:
    """Run Monty's self-governing 4-action Autonomous Life Loop with Canary Rollback Guard."""
    from monty_lang.envs.virtual_physics_world import build_virtual_physics_suite
    from monty_lang.learning.cortical_brain import CorticalBrain
    from monty_lang.learning.cortical_reader import CorticalGrammarModel
    from monty_lang.learning.self_reflection import AutonomousLifeLoop, LifeLoopConfig

    local_bridge = LLMBridge(LLMBridgeConfig(backend="local"))
    tutor = (
        LLMBridge(LLMBridgeConfig(backend=teacher_backend, chat_model=teacher_model))
        if tutor_budget > 0
        else None
    )
    gram_path = CorticalGrammarModel.discover_default()
    grammar = CorticalGrammarModel.load(str(gram_path)) if gram_path is not None else None
    brain = CorticalBrain(local_bridge, path=store_dir)
    try:
        loop = AutonomousLifeLoop(
            brain,
            tutor_bridge=tutor,
            grammar=grammar,
            virtual_systems=build_virtual_physics_suite(),
        )
        st = loop.run_sync(
            LifeLoopConfig(
                max_cycles=cycles,
                max_total_tutor_calls=tutor_budget,
                interval_seconds=0.0,
                focus_topic=focus,
                allow_tutor=tutor_budget > 0,
                allow_virtual_experiments=True,
                allow_sleep=True,
            )
        )
    finally:
        brain.close()

    console.rule("[bold cyan]Monty Autonomous Life Loop Summary")
    console.print(
        f"Cycles: {st.cycles_completed}/{st.max_cycles} | Self-Answered: {st.total_self_answered} | "
        f"Virtual Experiments: {st.total_virtual_experiments} | Tutor Calls: {st.total_tutor_calls}/{st.max_total_tutor_calls} | "
        f"Facts Gained: +{st.total_facts_gained} ({st.avg_gain_per_tutor_call} facts/call) | "
        f"Rollbacks: {st.total_rollbacks} | Canary: {st.canary_pass_rate * 100:.1f}%"
    )
    console.print(st.last_message)


if __name__ == "__main__":
    app()
