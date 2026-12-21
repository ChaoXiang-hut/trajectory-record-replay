"""Agent-facing endpoint resolution and docker host-gateway injection."""

from __future__ import annotations

import pytest

from uni_agent_replay.runner import inject_docker_host_gateway, resolve_agent_endpoint


def test_endpoint_defaults_to_boundary_address() -> None:
    assert resolve_agent_endpoint("http://127.0.0.1:45678") == "http://127.0.0.1:45678"


def test_agent_host_rewrites_host_only() -> None:
    url = resolve_agent_endpoint("http://127.0.0.1:45678", agent_host="host.docker.internal")
    assert url == "http://host.docker.internal:45678"


def test_agent_port_rewrites_port() -> None:
    url = resolve_agent_endpoint("http://127.0.0.1:45678", agent_port=38197)
    assert url == "http://127.0.0.1:38197"


def test_agentenv_proxy_port_is_auto_detected() -> None:
    task = {"sandbox": {"provider": "agentenv", "sandbox_kwargs": {"template": "t", "proxy_port": 38197}}}
    assert resolve_agent_endpoint("http://127.0.0.1:45678", task) == "http://127.0.0.1:38197"
    # combined with an explicit host (routable from the AgentEnv deployment)
    url = resolve_agent_endpoint("http://127.0.0.1:45678", task, agent_host="10.0.0.5")
    assert url == "http://10.0.0.5:38197"


def test_other_providers_ignore_proxy_port() -> None:
    task = {"sandbox": {"provider": "docker", "sandbox_kwargs": {"proxy_port": 38197}}}
    assert resolve_agent_endpoint("http://127.0.0.1:45678", task) == "http://127.0.0.1:45678"


def test_explicit_agent_port_wins_over_agentenv_proxy_port() -> None:
    task = {"sandbox": {"provider": "agentenv", "sandbox_kwargs": {"proxy_port": 38197}}}
    assert resolve_agent_endpoint("http://127.0.0.1:45678", task, agent_port=40000) == "http://127.0.0.1:40000"


def test_missing_port_is_rejected() -> None:
    with pytest.raises(ValueError, match="no port"):
        resolve_agent_endpoint("http://127.0.0.1")


def test_host_gateway_flag_injected_for_docker_only_and_idempotently() -> None:
    config = {"name": "t", "sandbox": {"provider": "docker", "image": "x"}}
    injected = inject_docker_host_gateway(config, "host.docker.internal")
    assert injected["sandbox"]["sandbox_kwargs"]["run_args"] == ["--add-host=host.docker.internal:host-gateway"]
    assert config == {"name": "t", "sandbox": {"provider": "docker", "image": "x"}}  # input untouched
    again = inject_docker_host_gateway(injected, "host.docker.internal")
    assert again == injected  # no duplicate flag


def test_other_providers_and_hosts_are_untouched() -> None:
    local = {"name": "t", "sandbox": {"provider": "local"}}
    assert inject_docker_host_gateway(local, "host.docker.internal") is local
    docker = {"name": "t", "sandbox": {"provider": "docker"}}
    assert inject_docker_host_gateway(docker, None) is docker
