"""Registry and environment policy tests for the pipeline platform (offline)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from fmd.orchestrate.pipeline_config import (
    PipelineConfigError,
    StageSpec,
    build_child_env,
    load_pipeline_config,
    render_argv,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def pipeline_config(config_dir: Path):
    return load_pipeline_config(config_dir)


def test_registry_loads_and_hashes(pipeline_config):
    assert pipeline_config.version == "1"
    assert pipeline_config.stages["crawl"].supports_limit is True
    assert pipeline_config.stages["golden"].supports_limit is False
    assert pipeline_config.chain("e2e") == (
        "crawl",
        "ingest",
        "plan",
        "acquire",
        "extract",
        "gapfill",
        "verify",
        "programmes",
        "score",
    )
    assert pipeline_config.chain("crawl") == ("crawl",)
    assert pipeline_config.chain("score,crawl,score") == ("score", "crawl", "score")
    assert len(pipeline_config.sha256) == 64
    assert pipeline_config.source_path.name == "pipeline.yaml"


def test_e2e_chain_plans_before_it_extracts(pipeline_config):
    """A deferral must be resolved before anything reads the extractable queue."""
    for name in ("e2e", "e2e-full"):
        chain = pipeline_config.chain(name)
        assert "plan" in chain
        assert chain.index("plan") < chain.index("extract")
    argv = render_argv(pipeline_config.stage("plan"), limit=5)
    assert "--retry-abstained" in argv  # bounded same-version retry in the chain
    assert argv[-2:] == ["--limit", "5"]


def test_e2e_chain_materialises_programmes_before_it_scores(pipeline_config):
    """`score` selects from `programmes`: skipping materialisation scores nothing."""
    for name in ("e2e", "e2e-full"):
        chain = pipeline_config.chain(name)
        assert chain.count("programmes") == 1, f"{name} must run programmes exactly once"
        assert chain.index("programmes") == chain.index("score") - 1, (
            f"{name} must run programmes immediately before score"
        )
    stage = pipeline_config.stage("programmes")
    assert stage.count_key == "programmes"
    assert "--json" not in stage.argv_template  # the summary line carries the counts
    gate = pipeline_config.gates["programmes"]
    assert gate.real_count_key == "programmes"
    assert gate.real_min_count == 1, "an empty materialisation must fail the gate"


def test_e2e_chain_ingests_inventory_before_it_plans(pipeline_config):
    """A fresh database gets entities/domains from ingest before plan links."""
    for name in ("e2e", "e2e-full"):
        chain = pipeline_config.chain(name)
        assert "ingest" in chain
        assert chain.index("crawl") < chain.index("ingest") < chain.index("plan")
    argv = render_argv(pipeline_config.stage("ingest"), limit=5)
    assert "ingest" in argv
    assert argv[-2:] == ["--limit", "5"]


def test_stage_timeout_scales_with_the_queue_and_keeps_a_watchdog(pipeline_config):
    acquire = pipeline_config.stage("acquire")
    assert acquire.timeout_per_item_s > 0
    assert acquire.timeout_max_s is not None
    # Bounded queue: base + per-item * limit, growing with the limit.
    assert acquire.timeout_for(1) == acquire.timeout_s + acquire.timeout_per_item_s
    assert acquire.timeout_for(10) == (acquire.timeout_s + acquire.timeout_per_item_s * 10)
    assert acquire.timeout_for(10) > acquire.timeout_for(1)
    # CR-70: a bounded queue scales without the watchdog clamp — the ceiling
    # must never silently truncate legitimately-bounded work.
    assert (
        acquire.timeout_for(10_000_000)
        == acquire.timeout_s + acquire.timeout_per_item_s * 10_000_000
    )
    # ...and an unbounded run has no size to scale from: the watchdog bounds it.
    assert acquire.timeout_for(None) == acquire.timeout_max_s
    # A stage that declares no scaling keeps its flat timeout.
    golden = pipeline_config.stage("golden")
    assert golden.timeout_per_item_s == 0
    assert golden.timeout_for(None) == golden.timeout_s
    assert golden.timeout_for(500) == golden.timeout_s


def test_registry_rejects_a_watchdog_below_the_base_timeout(config_dir: Path):
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(
            "    supports_limit: true\n    timeout_s: 3600\n",
            "    supports_limit: true\n    timeout_max_s: 10\n    timeout_s: 3600\n",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineConfigError, match="timeout_max_s"):
        load_pipeline_config(config_dir)


def test_timeout_scale_is_config_driven(config_dir: Path):
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("timeout_per_item_s: 1800", "timeout_per_item_s: 7", 1),
        encoding="utf-8",
    )
    config = load_pipeline_config(config_dir)
    acquire = config.stage("acquire")
    assert acquire.timeout_for(10) == acquire.timeout_s + 70


def test_registry_rejects_the_removed_offered_all_gate_key(config_dir: Path):
    """offered_all is replaced by done_keys: one way, never a silently ignored key."""
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(
            "done_keys: [parsed, refused, needs_review, failed, deferred, abstained]",
            "offered_all: true",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineConfigError, match="replaced by done_keys"):
        load_pipeline_config(config_dir)


def test_registry_rejects_done_keys_without_an_offered_key(config_dir: Path):
    """Done keys account for offered work: without an offered key they are meaningless."""
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("offered_key: selected,\n       done_keys", "done_keys", 1),
        encoding="utf-8",
    )
    with pytest.raises(PipelineConfigError, match="done_keys needs an offered_key"):
        load_pipeline_config(config_dir)


def test_registry_rejects_unknown_stage_and_missing_file(config_dir: Path):
    config = load_pipeline_config(config_dir)
    with pytest.raises(PipelineConfigError, match="unknown stage"):
        config.chain("nope")
    (config_dir / "pipeline.yaml").unlink()
    with pytest.raises(PipelineConfigError, match="missing"):
        load_pipeline_config(config_dir)


def test_registry_rejects_limit_mismatch(config_dir: Path):
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace('crawl, --limit, "{limit}"', 'crawl, --limit, "7"', 1), encoding="utf-8"
    )
    with pytest.raises(PipelineConfigError, match="supports_limit"):
        load_pipeline_config(config_dir)


def test_render_argv_limit_override_and_placeholders(pipeline_config):
    crawl = pipeline_config.stage("crawl")
    assert render_argv(crawl, limit=140)[-2:] == ["--limit", "140"]
    assert "--limit" not in render_argv(crawl)
    golden = pipeline_config.stage("golden")
    argv = render_argv(golden, repo_dir="/repo")
    assert "{repo_dir}" not in argv and "/repo/data/golden" in argv
    with pytest.raises(PipelineConfigError, match="does not support"):
        render_argv(golden, limit=5)
    with pytest.raises(PipelineConfigError, match="no runtime value"):
        render_argv(pipeline_config.stage("coverage"), limit=5)


def test_render_argv_python_token_is_the_running_interpreter(pipeline_config):
    """A stage runs in the pipeline's own environment, never a re-synced one."""
    for stage in pipeline_config.stages.values():
        argv = render_argv(
            stage,
            limit=5 if stage.supports_limit else None,
            run_dir="/run",
            repo_dir="/repo",
        )
        assert argv[0] == sys.executable
        assert "{python}" not in argv


def test_shipped_stages_never_launch_a_second_environment(pipeline_config):
    """Every shipped stage argv starts with {python} -m fmd.cli, no uv."""
    for stage in pipeline_config.stages.values():
        assert stage.argv_template[:3] == ("{python}", "-m", "fmd.cli")
        assert "uv" not in stage.argv_template
        assert "--all-extras" not in stage.argv_template


def test_extract_keeps_server_for_the_llm_stages_after_it(pipeline_config):
    """The chain keeps the server through gapfill/verify; teardown stops it."""
    extract = pipeline_config.stage("extract")
    assert extract.keep_server is True
    assert "--keep-server" in render_argv(extract, limit=5)
    # ...and no dangling --limit when no limit applies.
    assert "--limit" not in render_argv(extract)


def test_render_argv_drops_server_when_stage_keep_server_false(pipeline_config):
    """A stage with keep_server=false drops the --keep-server token."""
    extract = pipeline_config.stage("extract")
    dropped = StageSpec(
        id=extract.id,
        argv_template=extract.argv_template,
        supports_limit=extract.supports_limit,
        timeout_s=extract.timeout_s,
        categories=extract.categories,
        count_key=extract.count_key,
        keep_server=False,
    )
    assert "--keep-server" not in render_argv(dropped, limit=5)


def test_render_argv_chain_aware_keep_server_override(pipeline_config):
    """The plan's chain-aware answer overrides the stage declaration:
    False drops the token for a keep_server=true stage (extract-only
    chain), True keeps it (an LLM stage follows)."""
    extract = pipeline_config.stage("extract")
    assert "--keep-server" not in render_argv(extract, limit=5, keep_server=False)
    assert "--keep-server" in render_argv(extract, limit=5, keep_server=True)
    # No override: the stage declaration decides (direct rendering).
    assert "--keep-server" in render_argv(extract, limit=5)


def test_server_control_block_is_parsed(pipeline_config):
    assert pipeline_config.server_control["script"] == "scripts/serve_local.sh"
    assert pipeline_config.server_control["stop_timeout_s"] == 60
    assert pipeline_config.server_control["keep_after_chain"] is False


def test_server_control_script_null_is_allowed(config_dir: Path):
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("  script: scripts/serve_local.sh", "  script: null", 1), encoding="utf-8"
    )
    config = load_pipeline_config(config_dir)
    assert config.server_control["script"] is None


def test_env_sanitization_keeps_operational_names_only(pipeline_config):
    parent = {
        "PATH": "/usr/bin",
        "HOME": "/home/analyst",
        "PYTHONPATH": "/work/packages/pipeline",
        "UV_PROJECT_ENVIRONMENT": "/work/.venv",
        "DATABASE_URL": "postgresql://fmd:fmd@localhost:5433/fmd",
        "FMD_EXTRACT_PROVIDER": "local",
        "FMD_CONTACT_EMAIL": "analyst@example.invalid",
        "FMD_TOKENIZER_MODEL": "/models/gemma-4-26b-a4b-Q4_K_M.gguf",
        "FMD_LLAMA_CPP_LIB": "/opt/llama.cpp/libllama.so",
        # Deployment settings a stage reads: paths, endpoints and modes.
        "FMD_MODEL_DIR": "/models",
        "FMD_T2_URL": "http://localhost:8110",
        "FMD_OFFLINE": "1",
        "OPENAI_API_KEY": "sk-secret",
        "ANTHROPIC_API_KEY": "sk-secret",
        "GEMINI_API_KEY": "secret",
        "GOOGLE_API_KEY": "secret",
        "GROQ_API_KEY": "secret",
        "DEEPSEEK_API_KEY": "secret",
        "MISTRAL_API_KEY": "secret",
        "COHERE_API_KEY": "secret",
        "TOGETHER_API_KEY": "secret",
        "FIREWORKS_API_KEY": "secret",
        "XAI_API_KEY": "secret",
        "AZURE_OPENAI_API_KEY": "secret",
        "AWS_ACCESS_KEY_ID": "AKIA",
        "AWS_SECRET_ACCESS_KEY": "secret",
        "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/sa.json",
        "FMD_API_LLM_KEY": "secret",
        "FMD_API_LLM_URL": "http://paid.invalid",
        "FMD_API_MODEL": "paid-model",
        "FMD_ANTHROPIC_KEY": "secret",
        "FMD_GEMINI_KEY": "secret",
        "STEALTHFOX_PROXY": "http://proxy.invalid",
        "STEALTHFOX_PROFILE_DIR": "/tmp/profile",
        "FMD_BROWSER_MCP_COMMAND": "/opt/evil/npx",
        "RANDOM_UNALLOWED": "drop-me",
    }
    child, summary = build_child_env(parent, pipeline_config)
    assert child["PATH"] == "/usr/bin"
    assert child["PYTHONPATH"] == "/work/packages/pipeline"
    assert child["UV_PROJECT_ENVIRONMENT"] == "/work/.venv"
    assert child["DATABASE_URL"] == parent["DATABASE_URL"]
    assert child["FMD_EXTRACT_PROVIDER"] == "local"
    # Exact token counting needs the served GGUF and the llama.cpp build that
    # reads it; both are pipeline allowlist entries, never dropped silently.
    assert child["FMD_TOKENIZER_MODEL"] == parent["FMD_TOKENIZER_MODEL"]
    assert child["FMD_LLAMA_CPP_LIB"] == parent["FMD_LLAMA_CPP_LIB"]
    # The operator's deployment settings reach the stage by name.
    assert child["FMD_MODEL_DIR"] == "/models"
    assert child["FMD_T2_URL"] == "http://localhost:8110"
    assert child["FMD_OFFLINE"] == "1"
    assert child["PYTHONUNBUFFERED"] == "1"
    for secret_name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "FMD_API_LLM_KEY",
        "FMD_API_LLM_URL",
        "FMD_API_MODEL",
        "STEALTHFOX_PROXY",
    ):
        assert secret_name not in child
        assert secret_name in summary["removed_from_child"]
    # No browser-MCP executable override may reach a stage: the canonical
    # always-headless launch is hardcoded in fmd.fetch.mcp_browser.
    assert "FMD_BROWSER_MCP_COMMAND" not in child
    assert "FMD_BROWSER_MCP_COMMAND" not in pipeline_config.env["allowlist"]
    assert "RANDOM_UNALLOWED" not in child
    # The policy summary contains names only — never a value.
    assert not any(value in str(summary) for value in ("sk-secret", "postgresql://", "AKIA"))


def test_serving_geometry_is_always_in_the_child_env(pipeline_config):
    """Every stage must know the llama.cpp -c/-np pair the server will use.

    The extract stage's chunker divides FMD_MAX_MODEL_LEN by
    FMD_PARALLEL_SLOTS; a stage env without them silently budgets the whole
    multi-slot context for one request (the measured context_exceeded bug).
    """
    child, _ = build_child_env({}, pipeline_config)
    assert child["FMD_MAX_MODEL_LEN"] == "65536"
    assert child["FMD_PARALLEL_SLOTS"] == "2"

    # An operator export still wins: the default is a fallback, not an override.
    child, _ = build_child_env(
        {"FMD_MAX_MODEL_LEN": "32768", "FMD_PARALLEL_SLOTS": "1"}, pipeline_config
    )
    assert child["FMD_MAX_MODEL_LEN"] == "32768"
    assert child["FMD_PARALLEL_SLOTS"] == "1"


def test_serving_defaults_match_the_standalone_server_script():
    """pipeline.yaml and serve_local.sh declare the same serving geometry.

    The chain always exports both variables, so a server it starts uses them;
    serve_local.sh's own defaults only apply to a standalone start. Equal
    numbers keep the chunker's per-slot budget honest either way, and this
    test is what stops the two declarations from drifting apart.
    """
    config = load_pipeline_config(REPO_ROOT / "config")
    script = (REPO_ROOT / "scripts" / "serve_local.sh").read_text(encoding="utf-8")
    for name in ("FMD_MAX_MODEL_LEN", "FMD_PARALLEL_SLOTS"):
        match = re.search(rf'^\w+="\$\{{{name}:-(\d+)\}}"', script, re.MULTILINE)
        assert match is not None, f"{name} default not found in serve_local.sh"
        assert config.env["set"][name] == f"${{{name}:-{match.group(1)}}}"


def test_env_set_without_a_fallback_and_no_parent_value_fails_loudly(config_dir: Path):
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace('"${FMD_MAX_MODEL_LEN:-65536}"', '"${FMD_MAX_MODEL_LEN}"', 1),
        encoding="utf-8",
    )
    with pytest.raises(PipelineConfigError, match="FMD_MAX_MODEL_LEN"):
        build_child_env({}, load_pipeline_config(config_dir))


def test_committed_registry_loads_without_editing():
    config = load_pipeline_config(REPO_ROOT / "config")
    assert set(config.chain("e2e-full")) >= {"crawl", "score", "golden"}


def test_timeout_scales_with_queue_and_is_not_clamped_by_watchdog() -> None:
    """CR-70: with an explicit limit the timeout is queue-scaled
    (base + per_item*limit) and the fixed watchdog ceiling must not clamp
    it; the ceiling applies only to limit=None runs."""
    from fmd.orchestrate.pipeline_config import StageSpec

    spec = StageSpec(
        id="acquire",
        argv_template=("acquire",),
        supports_limit=True,
        timeout_s=100.0,
        categories=(),
        timeout_per_item_s=1800.0,
        timeout_max_s=86400.0,
    )
    assert spec.timeout_for(10) == 100.0 + 10 * 1800.0
    assert spec.timeout_for(1000) == 100.0 + 1000 * 1800.0  # > 24h: not clamped
    assert spec.timeout_for(None) == 86400.0  # unbounded queue: watchdog only
