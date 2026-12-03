"""``Job``: one pull-mode case claimed with ``client.rollout_jobs.claim``."""
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

from .base import APIModel

if TYPE_CHECKING:
    from ...client import LucidicAI
    from ...run import Run


@dataclass(frozen=True)
class Job(APIModel):
    """A claimed case. Call InitSession with ``session_id`` before ``claim_expires_at``
    (ISO-8601), or the case returns to the queue. Other backend keys
    (``evosim_id``, ``tmi_id``, ``v``) are on ``.extra``."""

    job_id: str
    session_id: str
    agent_id: str
    payload: Dict[str, Any]
    module_key: Optional[str] = None
    rollout: Optional[int] = None
    claim_expires_at: Optional[str] = None

    def to_run(self, client: Optional["LucidicAI"] = None) -> "Run":
        """The Run for this job, in this process. No I/O."""
        from ...run.load import _run_from_payload

        return _run_from_payload(json.loads(self.to_json()), {}, client)

    def to_json(self) -> str:
        """A ``LUCIDIC_RUN`` value: the payload, with ``agent_id`` in its ``_lucidic`` snapshot."""
        from ...run.run import SNAPSHOT_KEY

        snapshot = {**(self.payload.get(SNAPSHOT_KEY) or {}), "agent_id": self.agent_id}
        return json.dumps({**self.payload, SNAPSHOT_KEY: snapshot})
