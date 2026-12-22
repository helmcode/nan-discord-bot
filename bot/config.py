import logging
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_channel_ids(raw: str) -> set[int]:
    """Parse a comma-separated list of Discord snowflake IDs, ignoring junk."""
    if not raw:
        return set()
    ids = set()
    for x in raw.split(","):
        x = x.strip()
        if x and x.isdigit() and len(x) < 22:
            ids.add(int(x))
    return ids


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)

    discord_token: str
    discord_guild_id: int

    litellm_base_url: str = "https://api.nan.builders/v1"
    litellm_api_key: str
    litellm_proxy_url: str = "http://localhost:4000"
    litellm_admin_key: str = ""

    # Must be a model this key can call without a member behind it: the gateway
    # meters most models per member. gemma4 is not metered.
    chat_model: str = "gemma4"
    embedding_model: str = "qwen3-embedding"
    embedding_dim: int = 4096
    top_k: int = 5

    allowed_channels: str = ""
    status_channel_id: str = ""
    metrics_send_hour: int = 9

    docs_base_url: str = "https://nan.builders"
    docs_refresh_interval: int = 900
    docs_use_remote: Literal["local", "remote", "shadow"] = "local"
    docs_cache_dir: str = "vector_db/docs_cache"
    docs_http_timeout: int = 10

    slack_webhook_url: str = ""
    slack_http_timeout: int = 10
    support_channel_ids: str = ""

    # support-triage service (posts the Slack message and runs the agent).
    # Empty SUPPORT_TRIAGE_URL falls back to SLACK_WEBHOOK_URL.
    support_triage_url: str = ""
    support_triage_secret: str = ""

    @model_validator(mode="after")
    def _require_complete_triage_config(self) -> "Settings":
        """Refuse to start with half of the support-triage configuration.

        The client reports itself as disabled unless it has both the URL and
        the secret, and the bot then posts every ticket by Incoming Webhook
        with no triage and no error: that is how a missing
        SUPPORT_TRIAGE_SECRET stayed invisible for a day. Both unset is still
        valid (webhook-only, the pre-triage behaviour).
        """
        if bool(self.support_triage_url.strip()) == bool(self.support_triage_secret.strip()):
            return self
        missing = "SUPPORT_TRIAGE_SECRET" if self.support_triage_url.strip() else "SUPPORT_TRIAGE_URL"
        raise ValueError(
            f"{missing} is missing while the other support-triage setting is set: "
            "the bot would skip the triage agent and announce every ticket by Incoming "
            "Webhook without any error. Set both, or neither."
        )

    @property
    def allowed_channel_ids(self) -> set[int]:
        return _parse_channel_ids(self.allowed_channels)

    @property
    def support_channel_id_set(self) -> set[int]:
        """Channel IDs whose new threads are announced in Slack."""
        return _parse_channel_ids(self.support_channel_ids)

    @property
    def status_channel_id_value(self) -> int | None:
        if not self.status_channel_id:
            return None
        x = self.status_channel_id.strip()
        if x and x.isdigit() and len(x) < 22:
            return int(x)
        logger.warning("Invalid STATUS_CHANNEL_ID: %r", self.status_channel_id)
        return None


BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "vector_db"
DEFAULT_DOCS_DIR = DOCS_DIR / "knowledge"

settings = Settings()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# httpx logs every request at INFO with the full URL. SLACK_WEBHOOK_URL carries
# its secret in the path, so inheriting INFO from the root would write that
# secret to the container logs on every notification.
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger("nan-bot")
