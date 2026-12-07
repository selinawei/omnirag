import pytest
import yaml

from omnirag.config import ConfigError, load_config


def test_fixture_config_loads(load):
    cfg = load()
    assert cfg.mode == "local"
    assert cfg.enabled("verification") is True
    assert cfg.enabled("thorough") is False
    assert cfg.limits["sql_timeout_s"] == 10
    assert cfg.retrieval["result_style"] == "table"
    assert cfg.budget.run_usd_cap == 30.0


def test_overrides_change_values_and_types():
    cfg = load_config(
        overrides=[
            "components.verification=false",
            "limits.main_turns=6",
            "mode=api",
            "endpoints.local_answer.model=foo",
        ]
    )
    assert cfg.components["verification"] is False
    assert cfg.limits["main_turns"] == 6
    assert cfg.mode == "api"
    assert cfg.endpoints["local_answer"].model == "foo"


def test_unknown_override_key_raises(load):
    with pytest.raises(ConfigError):
        load(overrides=["bogus.x=1"])


def test_role_resolution_differs_by_mode(load):
    local = load()
    api = load(overrides=["mode=api"])
    assert local.endpoint_for("answer")[0] == "local_answer"
    assert api.endpoint_for("answer")[0] == "course_api"
    assert local.endpoint_for("embed")[0] == "local_embed"
    assert api.endpoint_for("embed")[1].model == "text-embedding-3-small"
    with pytest.raises(KeyError, match="nope.*local"):
        local.endpoint_for("nope")


def test_missing_endpoint_referenced_by_role_raises(load):
    with pytest.raises(ConfigError):
        load(overrides=["roles.local.answer=ghost"])


def test_enabled_unknown_component_raises(load):
    with pytest.raises(KeyError):
        load().enabled("nope")


def test_api_key_from_env_and_safe_error(monkeypatch, load):
    cfg = load()
    monkeypatch.setenv("CS2680_API_KEY", "sk-secret-value")
    assert cfg.api_key("course_api") == "sk-secret-value"
    monkeypatch.delenv("OMNIRAG_LOCAL_KEY", raising=False)
    with pytest.raises(ConfigError) as err:
        cfg.api_key("local_answer")
    assert "OMNIRAG_LOCAL_KEY" in str(err.value)
    assert "sk-secret-value" not in str(err.value)


def test_api_key_empty_when_no_env_name(load):
    cfg = load(overrides=["endpoints.local_answer.api_key_env=null"])
    assert cfg.api_key("local_answer") == "EMPTY"


def test_fingerprint_stable_and_sensitive(load):
    a, b = load(), load()
    assert a.fingerprint() == b.fingerprint()
    assert len(a.fingerprint()) == 12
    assert load(overrides=["limits.main_turns=6"]).fingerprint() != a.fingerprint()


def _write(tmp_path, text, name="c.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_roles_missing_mode_raises(tmp_path, load):
    base = load().model_dump(mode="json")
    del base["roles"]["api"]
    with pytest.raises(ConfigError):
        load(_write(tmp_path, yaml.safe_dump(base)))
    base = load().model_dump(mode="json")
    del base["roles"]["local"]
    with pytest.raises(ConfigError):
        load(_write(tmp_path, yaml.safe_dump(base)))


def test_mistyped_nested_override_raises(load):
    with pytest.raises(ConfigError, match="verifcation"):
        load(overrides=["components.verifcation=false"])
    with pytest.raises(ConfigError):
        load(overrides=["endpoints.nope.model=x"])
    with pytest.raises(ConfigError):
        load(overrides=["endpoints.course_api.max_concurency=2"])


def test_valid_model_field_overrides_work(load):
    cfg = load(overrides=["endpoints.course_api.timeout_s=5", "paths.runs_dir=out", "budget.run_usd_cap=1.5"])
    assert cfg.endpoints["course_api"].timeout_s == 5
    assert cfg.paths.runs_dir == "out"
    assert cfg.budget.run_usd_cap == 1.5


def test_override_through_non_dict_raises(load):
    with pytest.raises(ConfigError):
        load(overrides=["limits.main_turns.x=1"])


def test_unknown_endpoint_field_in_yaml_raises(tmp_path, load):
    base = load().model_dump(mode="json")
    base["endpoints"]["course_api"]["max_concurency"] = 2
    with pytest.raises(ConfigError):
        load(_write(tmp_path, yaml.safe_dump(base)))


def test_malformed_override_value_and_empty_file_raise(tmp_path, load):
    with pytest.raises(ConfigError):
        load(overrides=["mode=[unclosed"])
    with pytest.raises(ConfigError):
        load(_write(tmp_path, ""))


def test_fingerprint_independent_of_key_order(tmp_path, load):
    base = load().model_dump(mode="json")
    a = _write(tmp_path, yaml.safe_dump(base, sort_keys=True), "a.yaml")
    b = _write(tmp_path, yaml.safe_dump(dict(reversed(list(base.items()))), sort_keys=False), "b.yaml")
    assert load(a).fingerprint() == load(b).fingerprint()


def test_production_config_structure():
    cfg = load_config()  # the real configs/default.yaml: structural invariants only
    wanted = {"answer", "router", "planner", "reflect", "verifier_num", "verifier_text", "vision", "embed",
              "judge", "fullread"}
    for mode in ("local", "api"):
        roles = cfg.roles[mode]
        assert wanted <= set(roles)
        for role in wanted:
            assert roles[role] in cfg.endpoints
    fam = lambda role: cfg.endpoints[cfg.roles["local"][role]].family
    assert fam("judge") != fam("answer")
    assert fam("verifier_text") != fam("answer")


def test_agent_settings_defaults_and_override(load):
    cfg = load()
    assert cfg.agent.read_source_max_chars == 6000 and cfg.agent.search_max_k == 10
    assert load(overrides=["agent.read_source_max_chars=500"]).agent.read_source_max_chars == 500
    with pytest.raises(ConfigError):
        load(overrides=["agent.read_source_max_chars=0"])
    assert load_config().agent.calc_max_expressions == 20  # production default.yaml carries the section


def test_fullread_settings_default_override_and_unknown_key(load):
    assert load().fullread.max_output_tokens == 16000
    assert load().fullread.retry_effort == "low" and load_config().fullread.retry_effort == "low"
    assert load_config(overrides=["fullread.retry_effort=null"]).fullread.retry_effort is None
    assert load_config(overrides=["fullread.max_output_tokens=8000"]).fullread.max_output_tokens == 8000
    with pytest.raises(ConfigError):
        load_config(overrides=["fullread.bogus=1"])


def test_baseline_settings_in_yaml_match_defaults_and_validate(load):
    from omnirag.config import BM25_PROMPT, FULLREAD_PROMPT, BaselineSettings

    for cfg in (load(), load_config()):
        assert cfg.baselines == BaselineSettings()
        assert cfg.baselines.fullread_prompt == FULLREAD_PROMPT and cfg.baselines.bm25_prompt == BM25_PROMPT
        assert cfg.baselines.bm25_top_k == 5 and cfg.fullread.max_input_tokens == 1_000_000
    assert load(overrides=["baselines.bm25_top_k=3"]).baselines.bm25_top_k == 3
    with pytest.raises(ConfigError):
        load(overrides=["baselines.bogus=1"])


def test_freeze8_defaults_and_the_freeze7_controls_profile():
    """configs/default.yaml carries the freeze-8 fixes on; the freeze7_controls profile turns every one off."""
    new, old = load_config(), load_config(profiles=["freeze7_controls"])
    on = (new.reflect.full_sql_evidence, new.verify.text_guard, new.verify.flag_style, new.verify.max_recomputes,
          new.verify.tie_aware_lists, new.verify.retry_hint, new.agent.direct_read, new.ingest.table_headers)
    assert on == (True, True, "footer", 3, True, "guided", True, "multirow")
    off = (old.reflect.full_sql_evidence, old.verify.text_guard, old.verify.flag_style, old.verify.max_recomputes,
           old.verify.tie_aware_lists, old.verify.retry_hint, old.agent.direct_read, old.ingest.table_headers)
    assert off == (False, False, "inline", 2, False, "off", False, "legacy")
    assert load_config(profiles=["retry_unguided"]).verify.retry_hint == "unguided"
    assert load_config(overrides=["verify.retry_hint=off"]).verify.retry_hint == "off"  # YAML's bare off
