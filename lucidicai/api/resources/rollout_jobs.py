"""client.rollout_jobs — claim pull-mode eval-run cases (``rollout-job:claim`` scope).

A claimed case must get an InitSession with ``job.session_id``, under
``job.agent_id``, before ``job.claim_expires_at``; any process may send it.
Otherwise the case returns to the queue, and after 3 claims it ends FAILED
("never delivered"). Once its session starts, the case runs until the session
ends or the run's repeat deadline. ``lucidicai.poll`` does this for you.

Data-bearing, so errors raise: a 400 is ``ValidationError``, a backend without
the pull queue answers 404 (``NotFoundError``).
"""
from typing import Any, Dict, Iterable, List, Optional, Union

from ..client import HttpClient
from ..models.rollout_job import Job

CLAIM_PATH = "sdk/v2/rollout-jobs/claim"
MAX_CLAIM = 10                    # the backend's max_jobs cap
MIN_CLAIM_TIMEOUT_SECONDS = 60    # the backend's claim_timeout_seconds bounds; it defaults to 600
MAX_CLAIM_TIMEOUT_SECONDS = 43_200

AgentIds = Optional[Union[str, Iterable[str]]]


class RolloutJobsResource:
    """Handle for ``POST /sdk/v2/rollout-jobs/claim``."""

    def __init__(self, http: HttpClient, agent_id: Optional[str] = None):
        self.http = http
        self._agent_id = agent_id

    def claim(self, agent_ids: AgentIds = None, max_jobs: int = 1,
              claim_timeout_seconds: Optional[int] = None) -> List[Job]:
        """Claim up to ``max_jobs`` (at most 10) queued cases of ``agent_ids``
        (default: this client's agent). ``claim_timeout_seconds`` (60-43200, the
        backend defaults to 600) is how long each claim waits for its InitSession."""
        return Job.from_list(self._claim_body(agent_ids, max_jobs, claim_timeout_seconds)["jobs"])

    async def aclaim(self, agent_ids: AgentIds = None, max_jobs: int = 1,
                     claim_timeout_seconds: Optional[int] = None) -> List[Job]:
        """Async sibling of ``claim``."""
        body = await self.http.apost(CLAIM_PATH, self._body(agent_ids, max_jobs, claim_timeout_seconds))
        return Job.from_list(body["jobs"])

    def _claim_body(self, agent_ids: AgentIds, max_jobs: int,
                    claim_timeout_seconds: Optional[int]) -> Dict[str, Any]:
        """The raw reply: ``jobs``, ``poll_after_seconds`` and the ``agent_ids`` served."""
        return self.http.post(CLAIM_PATH, self._body(agent_ids, max_jobs, claim_timeout_seconds))

    def _body(self, agent_ids: AgentIds, max_jobs: int, claim_timeout_seconds: Optional[int]) -> Dict[str, Any]:
        if isinstance(agent_ids, str):
            agent_ids = [agent_ids]
        elif agent_ids is None and self._agent_id:
            agent_ids = [self._agent_id]
        body: Dict[str, Any] = {"max_jobs": max_jobs}
        if agent_ids is not None:
            body["agent_ids"] = list(agent_ids)
        if claim_timeout_seconds is not None:
            body["claim_timeout_seconds"] = claim_timeout_seconds
        return body
