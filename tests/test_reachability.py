"""Agent-facing URL and docker host-gateway injection."""

from __future__ import annotations

from uni_agent_replay.runner import _agent_base_url, inject_docker_host_gateway


def test_agent_base_url_defaults_to_boundary_host() -> None:
    assert _agent_base_url("http://127.0.0.1:45678", None) == "http://127.0.0.1:45678"


def test_agent_base_url_rewrites_host_only() -> None:
    assert (
        _agent_base_url("http://127.0.0.1:45678", "host.docker.internal")
        == "http://host.docker.internal:45678"
    )


def test_host_gateway_flag_injected_for_docker_only_and_idempotently() -> None:
    config = {"name": "t", "sandbox": {"provider": "docker", "image": "x"}}
    injected = inject_docker_host_gateway(config, "host.docker.internal")
    assert injected["sandbox"]["sandbox_kwargs"]["run_args"] == [
        "--add-host=host.docker.internal:host-gateway"
    ]
    assert config == {"name": "t", "sandbox": {"provider": "docker", "image": "x"}}  # input untouched
    again = inject_docker_host_gateway(injected, "host.docker.internal")
    assert again == injected  # no duplicate flag


def test_other_providers_and_hosts_are_untouched() -> None:
    local = {"name": "t", "sandbox": {"provider": "local"}}
    assert inject_docker_host_gateway(local, "host.docker.internal") is local
    docker = {"name": "t", "sandbox": {"provider": "docker"}}
    assert inject_docker_host_gateway(docker, None) is docker
