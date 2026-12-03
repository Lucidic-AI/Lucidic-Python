"""client.rollout_jobs.claim / aclaim and the Job model, against a respx backend."""
import json

import httpx
import pytest
import respx

import lucidicai
from lucidicai.api.models.rollout_job import Job
from lucidicai.api.resources.rollout_jobs import CLAIM_PATH, RolloutJobsResource
from lucidicai.core.errors import NotFoundError, ValidationError
from lucidicai.runner import CLAIM_PATH as RUNNER_CLAIM_PATH

_CLAIM = f"https://stub.lucidic.test/{CLAIM_PATH}"
CLIENT_AGENT = "00000000-0000-0000-0000-000000000000"   # the http fixture's agent
AGENT = "aaaa1111-0000-0000-0000-000000000000"
SESSION = "6f1c2b9e-3d4a-4e5f-8a7b-0c1d2e3f4a5b"


def _job(**over):
    d = {
        "v": 1, "job_id": "j1", "session_id": SESSION, "agent_id": AGENT,
        "evosim_id": "e1", "tmi_id": "t1", "module_key": "eval_run", "rollout": 2,
        "claim_expires_at": "2026-11-11T00:10:00+00:00",
        "payload": {"session_id": SESSION, "input": {"q": 1}, "temperature": 0.2},
    }
    d.update(over)
    return d


def _reply(*jobs):
    return httpx.Response(200, json={"jobs": list(jobs), "poll_after_seconds": 0, "agent_ids": [AGENT]})


@pytest.fixture
def jobs(http):
    return RolloutJobsResource(http, CLIENT_AGENT)


def _sent(route):
    return json.loads(route.calls.last.request.content)


@respx.mock
def test_claim_parses_jobs_and_keeps_unknown_keys_on_extra(jobs):
    route = respx.post(_CLAIM).mock(return_value=_reply(_job()))
    [job] = jobs.claim([AGENT], max_jobs=3, claim_timeout_seconds=900)

    assert isinstance(job, Job)
    assert (job.job_id, job.session_id, job.agent_id, job.module_key, job.rollout, job.claim_expires_at) == (
        "j1", SESSION, AGENT, "eval_run", 2, "2026-11-11T00:10:00+00:00")
    assert job.extra == {"v": 1, "evosim_id": "e1", "tmi_id": "t1"}
    sent = _sent(route)
    assert (sent["agent_ids"], sent["max_jobs"], sent["claim_timeout_seconds"]) == ([AGENT], 3, 900)
    assert RUNNER_CLAIM_PATH == CLAIM_PATH


@respx.mock
def test_agent_ids_default_to_the_clients_agent_and_a_str_is_one_id(http, jobs):
    route = respx.post(_CLAIM).mock(return_value=_reply())
    assert jobs.claim() == []
    assert _sent(route)["agent_ids"] == [CLIENT_AGENT] and "claim_timeout_seconds" not in _sent(route)

    jobs.claim(AGENT)
    assert _sent(route)["agent_ids"] == [AGENT]

    RolloutJobsResource(http).claim()   # no agent: the field is left to the key's binding
    assert "agent_ids" not in _sent(route)


@pytest.mark.asyncio
@respx.mock
async def test_aclaim(jobs):
    route = respx.post(_CLAIM).mock(return_value=_reply(_job()))
    [job] = await jobs.aclaim(claim_timeout_seconds=60)
    assert job.job_id == "j1"
    assert _sent(route)["claim_timeout_seconds"] == 60 and _sent(route)["agent_ids"] == [CLIENT_AGENT]


@pytest.mark.parametrize("status,exc", [(404, NotFoundError), (400, ValidationError)])
@respx.mock
def test_errors_raise_typed(jobs, status, exc):
    respx.post(_CLAIM).mock(return_value=httpx.Response(status, json={"error": "nope"}))
    with pytest.raises(exc):
        jobs.claim(claim_timeout_seconds=59)


def test_job_to_run_and_to_json_carry_the_agent():
    job = Job.from_dict(_job())
    payload = json.loads(job.to_json())
    assert payload["_lucidic"] == {"agent_id": AGENT}
    assert payload["input"] == {"q": 1} and payload["temperature"] == 0.2
    assert "_lucidic" not in job.payload   # not mutated

    client = lucidicai.LucidicAI(api_key="k", agent_id=AGENT, base_url="https://stub.lucidic.test",
                                 production=False)
    try:
        run = job.to_run(client)
        assert run.client is client
        assert run.ids.session_id == SESSION and run.input == {"q": 1}
        assert dict(run.params) == {"temperature": 0.2}
    finally:
        client.close(eval_flush_timeout=0)


def test_load_payload_round_trips_a_job():
    job = Job.from_dict(_job())
    run = lucidicai.load(payload=job.to_json())
    assert run.ids.session_id == SESSION and run.input == {"q": 1}
    assert dict(run.params) == {"temperature": 0.2}
    assert run._agent_id == AGENT


def test_client_wires_the_resource_and_job_is_exported():
    client = lucidicai.LucidicAI(api_key="k", agent_id=AGENT, base_url="https://stub.lucidic.test",
                                 production=False)
    try:
        assert isinstance(client.rollout_jobs, RolloutJobsResource)
        assert client.rollout_jobs._agent_id == AGENT
    finally:
        client.close(eval_flush_timeout=0)
    assert lucidicai.Job is Job
